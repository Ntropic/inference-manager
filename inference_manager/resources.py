"""Event-time measurements for the pure scheduler; no background sampling."""

from __future__ import annotations

import math
import platform
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from .contracts import (
    GPUState,
    ResidentSnapshot,
    Resources,
    ResourceSnapshot,
    mutable_copy,
)
from .gpu import gpu_memory_snapshot, telemetry


# audit: purpose=data.transform; effects=pure; role=internal
def _number(value):
    return (
        float(value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        else None
    )


# audit: purpose=memory.measure; effects=process; role=internal
def _windows_available_ram():
    import ctypes
    from ctypes import wintypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            *(
                (name, ctypes.c_ulonglong)
                for name in (
                    "ullTotalPhys",
                    "ullAvailPhys",
                    "ullTotalPageFile",
                    "ullAvailPageFile",
                    "ullTotalVirtual",
                    "ullAvailVirtual",
                    "ullAvailExtendedVirtual",
                )
            ),
        ]

    try:
        query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
        query.argtypes = [ctypes.POINTER(MemoryStatus)]
        query.restype = wintypes.BOOL
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        return status.ullAvailPhys / 1024**3 if query(ctypes.byref(status)) else None
    except (AttributeError, OSError):
        return None


# audit: purpose=memory.measure; effects=filesystem,process; role=shared-helper
def host_available_gib():
    """Available physical memory using native OS counters, without GPU imports."""
    system = platform.system()
    if system == "Windows":
        return _windows_available_ram()
    try:
        if system == "Darwin":
            output = subprocess.check_output(
                ["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=5
            )
            size = int(re.search(r"page size of (\d+) bytes", output)[1])
            pages = {
                name: int(value)
                for name, value in re.findall(
                    r"^Pages (free|inactive):\s+(\d+)\.", output, re.MULTILINE
                )
            }
            # vm_stat free already includes speculative pages; do not add twice.
            return (pages["free"] + pages["inactive"]) * size / 1024**3
        if system == "Linux":
            content = Path("/proc/meminfo").read_text(encoding="utf-8")
            match = re.search(r"^MemAvailable:\s+(\d+)\s+kB$", content, re.MULTILINE)
            return int(match[1]) / 1024**2 if match else None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        pass
    return None


@dataclass(frozen=True)
class ReservationTarget:
    """Absolute GPU target, including margin, for one resident/pending load.

    Host memory is an additional transition requirement; its partially allocated
    share cannot be subtracted without a native measurement. Keep it conservative.
    """

    reservation_id: str
    instance_id: str | None
    resources: Resources


class ResourceReader:
    # audit: purpose=memory.measure; effects=state; role=internal
    def __init__(
        self,
        backend,
        *,
        inventory=gpu_memory_snapshot,
        measure=telemetry,
        host=host_available_gib,
    ):
        self.backend, self.inventory, self.measure, self.host = (
            backend,
            inventory,
            measure,
            host,
        )

    # audit: purpose=memory.budget; effects=pure; role=internal
    def _configuration(self, configuration, identity):
        copied = mutable_copy(configuration)
        states = {
            "startup",
            "idle",
            "active",
            *copied.get("memory", {}).get("estimates", {}),
        }
        states.update(
            f"{phase}:{mode}"
            for mode in copied.get("offload_modes", ())
            for phase in ("offloaded", "resume")
        )
        estimates = {
            state: self.backend.memory.sharing_budget(configuration, identity, state)
            for state in sorted(states)
        }
        copied.setdefault("memory", {})["estimates"] = estimates
        return copied

    # audit: purpose=gpu.assign; effects=pure; role=internal
    @staticmethod
    def _gpu_ids(entry):
        # A legacy selection can guide measurements, but does not rewrite its
        # immutable configuration/identity or claim that its scope is known.
        return tuple(
            entry.configuration.get("gpu_ids")
            or (entry.status.get("gpu_memory") or {}).get("selected_uuids")
            or ()
        )

    # audit: purpose=memory.measure,state.observe; effects=filesystem,process,unknown; role=shared-helper
    def snapshot(
        self, waiting=(), reservation_targets=(), policy="fair"
    ) -> ResourceSnapshot:
        backend = self.backend
        with backend._child_lock:
            captured = {
                key: (
                    entry,
                    entry.child,
                    entry.state,
                    entry.identity,
                    self._gpu_ids(entry),
                )
                for key, entry in backend.residents.items()
            }
        measured = {}
        for key, (_, child, _, _, gpu_ids) in captured.items():
            try:
                measured[key] = (
                    self.measure(child.pid, gpu_ids)
                    if child is not None and gpu_ids
                    else {}
                )
            except Exception:  # noqa: BLE001 - unavailable telemetry is never zero.
                measured[key] = {}
        try:
            inventory = self.inventory().get("devices", [])
        except Exception:  # noqa: BLE001 - unknown hardware permits only isolated admission.
            inventory = []
        try:
            available_ram = _number(self.host())
        except Exception:  # noqa: BLE001 - failed host telemetry gives no capacity credit.
            available_ram = None
        residents, native_reservations = [], {}
        with backend._child_lock:
            changed = set(captured) != set(backend.residents)
            for key, entry in backend.residents.items():
                old = captured.get(key)
                matches = old is not None and (
                    entry is old[0]
                    and entry.child is old[1]
                    and entry.state == old[2]
                    and entry.identity == old[3]
                    and self._gpu_ids(entry) == old[4]
                )
                changed |= not matches
                sample = measured.get(key, {}) if matches else {}
                gpu_ids = self._gpu_ids(entry)
                current = Resources(
                    tuple((gpu, _number(sample.get(gpu))) for gpu in gpu_ids)
                )
                residents.append(
                    ResidentSnapshot(
                        key,
                        self._configuration(entry.configuration, entry.identity),
                        entry.identity,
                        entry.state,
                        current,
                        backend.offload_modes(key),
                        sum(
                            binding.kind in {"inference", "job"}
                            for binding in entry.requests.values()
                        ),
                        entry.offload_mode,
                    )
                )
                host = entry.reservation.host_gib
                if host is None or host > 0:
                    native_reservations[key] = Resources(host_gib=_number(host))
            if changed:
                available_ram = None
        gpus = []
        for device in inventory:
            gpu_id, total = device.get("uuid"), _number(device.get("total_gib"))
            if not isinstance(gpu_id, str) or total is None or total <= 0:
                continue
            used = _number(device.get("used_gib"))
            owned = []
            for resident in residents:
                scope = resident.configuration.get("gpu_ids", ())
                if not scope or gpu_id in scope:
                    owned.append(dict(resident.current.gpu_gib).get(gpu_id))
            external = None
            if (
                used is not None
                and device.get("mig_mode") != "Enabled"
                and all(value is not None for value in owned)
            ):
                managed = sum(owned)
                if managed <= used <= total:
                    external = used - managed
            gpus.append(GPUState(gpu_id, total, external))
        prepared = tuple(
            replace(
                binding,
                configuration=self._configuration(
                    binding.configuration, binding.identity
                ),
            )
            for binding in waiting
        )
        return ResourceSnapshot(
            tuple(gpus),
            available_ram,
            tuple(residents),
            prepared,
            self._reservations(reservation_targets, residents, native_reservations),
            policy,
        )

    # audit: purpose=memory.budget; effects=pure; role=internal
    @staticmethod
    def _reservations(targets, residents, native):
        grouped = dict(native)
        current = {
            resident.instance_id: dict(resident.current.gpu_gib)
            for resident in residents
        }
        for target in targets:
            owner = target.instance_id or target.reservation_id
            previous = grouped.get(owner)
            values = dict(previous.gpu_gib) if previous else {}
            for gpu, amount in target.resources.gpu_gib:
                amount = _number(amount)
                values[gpu] = (
                    amount
                    if gpu not in values
                    else None
                    if amount is None or values[gpu] is None
                    else max(values[gpu], amount)
                )
            host = _number(target.resources.host_gib)
            if previous:
                host = (
                    None
                    if host is None or previous.host_gib is None
                    else max(previous.host_gib, host)
                )
            grouped[owner] = Resources(tuple(values.items()), host)
        output = []
        for owner, target in grouped.items():
            additional = []
            for gpu, amount in target.gpu_gib:
                actual = current[owner].get(gpu) if owner in current else 0.0
                additional.append(
                    (
                        gpu,
                        None
                        if amount is None or actual is None
                        else max(0.0, amount - actual),
                    )
                )
            output.append((owner, Resources(tuple(additional), target.host_gib)))
        return tuple(output)
