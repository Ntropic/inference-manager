"""NVIDIA/AMD inventory and observed, per-process VRAM budgets."""

from __future__ import annotations

import csv
import math
import os
import platform
import re
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any


DEVICE_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


# audit: purpose=gpu.assign,environment.resolve; effects=pure; role=shared-helper
def device_environment(env, gpu_ids=()):
    """Select native visibility settings at the common device-assignment boundary."""
    selected = {key: env[key] for key in DEVICE_ENV_KEYS if key in env}
    if gpu_ids:
        amd = [value.startswith("AMD-") for value in gpu_ids]
        if any(amd):
            if not all(amd) or not all(re.fullmatch(r"AMD-[0-9a-f]{16}", value) for value in gpu_ids):
                raise ValueError("AMD assignments require stable AMD unique IDs; use separate entries for different GPU vendors")
            selected = {"ROCR_VISIBLE_DEVICES": ",".join("GPU-" + value[4:] for value in gpu_ids)}
        else:
            selected = {"CUDA_VISIBLE_DEVICES": ",".join(gpu_ids), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    return selected


# audit: purpose=gpu.discover,memory.measure; effects=process; role=internal
def _query(kind: str, fields: str) -> list[list[str]] | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return list(csv.reader(output.splitlines(), skipinitialspace=True))
    except (subprocess.SubprocessError, OSError):
        return None


# audit: purpose=config.read; effects=filesystem; role=internal
def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


# audit: purpose=gpu.discover,memory.measure; effects=filesystem; role=internal
def _amd_devices(root: Path = Path("/sys/class/drm")) -> list[dict[str, Any]]:
    devices = []
    for card in sorted(root.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = card / "device"
        if _read(device / "vendor") != "0x1002":
            continue
        pci = device.resolve().name
        unique = _read(device / "unique_id").removeprefix("0x").lower()
        valid_id = bool(re.fullmatch(r"[0-9a-f]{1,16}", unique)) and int(unique, 16) != 0
        try:
            total = int(_read(device / "mem_info_vram_total")) / 2**30
            used = int(_read(device / "mem_info_vram_used")) / 2**30
            if not 0 <= used <= total or total <= 0:
                continue
        except ValueError:
            continue
        devices.append({
            "vendor": "amd", "index": int(card.name[4:]), "assignable": valid_id,
            "uuid": "AMD-" + unique.zfill(16) if valid_id else "AMD-PCI-" + pci,
            "name": _read(device / "product_name") or "AMD " + _read(device / "device"),
            "pci_bus_id": pci, "driver_version": _read(device / "driver/module/version") or platform.release(),
            "used_gib": used, "total_gib": total, "free_gib": total - used,
        })
    # A non-unique ID (including partitioned hardware) cannot identify one GPU.
    counts = [gpu["uuid"] for gpu in devices]
    return [gpu for gpu in devices if counts.count(gpu["uuid"]) == 1]


# audit: purpose=memory.measure; effects=filesystem,process; role=internal
def _amd_process_usage(pid: int, devices, proc: Path = Path("/proc")) -> dict[str, float | None]:
    unknown = dict.fromkeys(gpu["uuid"] for gpu in devices)
    table = _process_table()
    if table is None or pid not in table:
        return unknown
    by_pci = {gpu["pci_bus_id"].lower(): gpu["uuid"] for gpu in devices}
    clients = {}
    try:
        for owner in _owned_processes(pid, table):
            has_kfd, has_drm = False, False
            directory = proc / str(owner)
            for info in (directory / "fdinfo").iterdir():
                fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
                fields = {key: value.strip() for key, value in fields.items()}
                target = os.readlink(directory / "fd" / info.name)
                has_kfd |= target == "/dev/kfd"
                if fields.get("drm-driver") != "amdgpu":
                    if target.startswith("/dev/dri/") and "drm-driver" not in fields:
                        return unknown
                    continue
                has_drm = True
                uuid = by_pci.get(fields.get("drm-pdev", "").lower())
                if uuid is None or not fields.get("drm-client-id", "").isdigit():
                    return unknown
                raw = fields.get("drm-resident-vram", fields.get("drm-memory-vram", ""))
                amount, *unit = raw.split()
                value = int(amount) * {(): 1, ("KiB",): 1024, ("MiB",): 1024**2}[tuple(unit)] / 2**30
                if value < 0:
                    return unknown
                # Imported buffers can appear in several clients. Their ownership
                # is ambiguous, so they cannot authorize sharing.
                if int(fields.get("drm-shared-vram", "0").split()[0]):
                    return unknown
                key = uuid, fields["drm-client-id"]
                clients[key] = max(clients.get(key, 0.0), value)
            if has_kfd and not has_drm:
                return unknown  # No visible DRM VM accounting for the compute client.
        return {uuid: sum(value for (device, _), value in clients.items() if device == uuid) for uuid in unknown}
    except (OSError, ValueError, KeyError, IndexError):
        return unknown


# audit: purpose=gpu.discover,memory.measure; effects=process; role=shared-helper
def gpu_memory_snapshot() -> dict[str, Any]:
    devices = []
    for row in (
        _query(
            "gpu",
            "index,uuid,name,memory.used,memory.total,driver_version,mig.mode.current,pci.bus_id",
        )
        or []
    ):
        try:
            index, uuid, name, used, total, driver, mig, pci = row
            used_gib, total_gib = float(used) / 1024, float(total) / 1024
            if not all(
                math.isfinite(value) and value >= 0 for value in (used_gib, total_gib)
            ):
                continue
            devices.append(
                {
                    "vendor": "nvidia",
                    "index": int(index),
                    "uuid": uuid,
                    "name": name,
                    "driver_version": driver,
                    "mig_mode": mig,
                    "pci_bus_id": pci,
                    "used_gib": used_gib,
                    "total_gib": total_gib,
                    "free_gib": max(0.0, total_gib - used_gib),
                }
            )
        except (ValueError, TypeError):
            continue
    devices.extend(_amd_devices())
    if not devices:
        return {}
    return selected_gpu_snapshot({"devices": devices}, os.environ)


# audit: purpose=gpu.assign; effects=pure; role=shared-helper
def selected_gpu_snapshot(
    snapshot: dict[str, Any], env: Mapping[str, str]
) -> dict[str, Any]:
    """Keep scalar memory fields single-device; never add independent GPU capacities."""
    if "devices" not in snapshot:
        return snapshot
    devices = snapshot["devices"]
    selected = []
    explicit = any(key in env for key in DEVICE_ENV_KEYS if key != "CUDA_DEVICE_ORDER")
    for vendor, key in (("nvidia", "CUDA_VISIBLE_DEVICES"), ("amd", "ROCR_VISIBLE_DEVICES")):
        candidates = [gpu for gpu in devices if gpu.get("vendor", "nvidia") == vendor]
        if not candidates:
            continue
        visible = env.get(key)
        if vendor == "amd":
            if explicit and visible is None and selected and all(gpu.get("vendor", "nvidia") == "nvidia" for gpu in selected):
                continue
            # Stacked HIP/CUDA/ordinal filters index the already filtered ROCr list.
            # Do not guess how those native runtimes re-enumerate devices.
            if any(k in env for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")):
                selected = None
                break
        if visible in ("", "-1"):
            continue
        if visible is None:
            if explicit:
                continue
            selected.extend(candidates)
            continue
        for selector in visible.split(","):
            selector = selector.strip()
            stable = "AMD-" + selector[4:] if vendor == "amd" and selector.startswith("GPU-") else selector
            matches = [gpu for gpu in candidates if gpu["uuid"].startswith(stable) and stable.startswith(("GPU-", "AMD-"))]
            if vendor == "nvidia" and selector.isdigit() and (
                len(candidates) == 1 or env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
            ):
                ordered = sorted(candidates, key=lambda gpu: gpu.get("pci_bus_id", ""))
                matches = ordered[int(selector):int(selector) + 1]
            if len(matches) != 1 or matches[0].get("mig_mode") == "Enabled" or matches[0] in selected:
                selected = None
                break
            selected.extend(matches)
        if selected is None:
            break
    if not explicit and (len(selected) != 1 or selected[0].get("mig_mode") == "Enabled"):
        selected = None
    result = {
        "devices": devices,
        "selected_uuids": [gpu["uuid"] for gpu in selected]
        if selected is not None
        else None,
    }
    if selected is not None and len(selected) == 1:
        result.update(selected[0])
        result["used_fraction"] = (
            result["used_gib"] / result["total_gib"] if result["total_gib"] else None
        )
    return result


# audit: purpose=process.observe; effects=process; role=internal
def _windows_process_table() -> dict[int, tuple[int, None]] | None:
    """Toolhelp includes parents without requiring access to each process handle."""
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        for name in ("Process32FirstW", "Process32NextW"):
            function = getattr(kernel, name)
            function.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
            function.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
        if handle == ctypes.c_void_p(-1).value:
            return None
        try:
            entry = ProcessEntry()
            entry.dwSize = ctypes.sizeof(entry)
            if not kernel.Process32FirstW(handle, ctypes.byref(entry)):
                return None
            table = {}
            while True:
                table[entry.th32ProcessID] = (entry.th32ParentProcessID, None)
                if not kernel.Process32NextW(handle, ctypes.byref(entry)):
                    # ERROR_NO_MORE_FILES confirms a complete snapshot.
                    return table if ctypes.get_last_error() == 18 else None
        finally:
            kernel.CloseHandle(handle)
    except (AttributeError, OSError):
        return None


# audit: purpose=process.observe; effects=process; role=internal
def _process_table() -> dict[int, tuple[int, int | None]] | None:
    if os.name == "nt":
        return _windows_process_table()
    try:
        output = subprocess.check_output(
            ["ps", "-e", "-o", "pid=", "-o", "ppid=", "-o", "pgid="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        table = {}
        for line in output.splitlines():
            process, parent, group = map(int, line.split())
            table[process] = (parent, group)
        return table
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


# audit: purpose=process.observe; effects=pure; role=internal
def _owned_processes(pid: int, table: Mapping[int, tuple[int, int | None]]) -> set[int]:
    # A backend starts its own group; a shared shell group never proves ownership.
    owned = {pid} | {process for process, (_, group) in table.items() if group == pid}
    children: dict[int, list[int]] = {}
    for process, (parent, _) in table.items():
        children.setdefault(parent, []).append(process)
    pending = list(owned)
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in owned:
                owned.add(child)
                pending.append(child)
    return owned


# audit: purpose=memory.measure; effects=process; role=internal
def _process_query() -> dict[str, list[tuple[int, str, str]] | None] | None:
    """XML includes graphics processes; compute-apps alone misses Vulkan memory."""
    try:
        document = ET.fromstring(
            subprocess.check_output(
                ["nvidia-smi", "-q", "-x"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        )
        if document.tag != "nvidia_smi_log":
            return None
        result = {}
        for device in document.findall("gpu"):
            uuid = device.findtext("uuid")
            if not uuid or uuid in result:
                return None
            processes = device.find("processes")
            driver = device.findtext("driver_model/current_dm", "")
            if (
                processes is None
                or (processes.text or "").strip()
                or any(child.tag != "process_info" for child in processes)
                or driver == "WDDM"
            ):
                result[uuid] = None
                continue
            rows = []
            for process in processes.findall("process_info"):
                rows.append(
                    (
                        int(process.findtext("pid", "")),
                        process.findtext("used_memory", ""),
                        process.findtext("type", ""),
                    )
                )
            result[uuid] = rows
        return result
    except (subprocess.SubprocessError, OSError, ValueError, ET.ParseError):
        return None


# audit: purpose=memory.measure; effects=process; role=internal
def _process_usage(pid: int) -> dict[str, float | None] | None:
    rows = _process_query()
    table = _process_table() if rows is not None else None
    if rows is None or table is None or pid not in table:
        return None
    owned = _owned_processes(pid, table)
    usage: dict[str, float | None] = {}
    for uuid, processes in rows.items():
        total = 0.0
        if processes is None:
            usage[uuid] = None
            continue
        for process, memory, kind in processes:
            # MPS reports the server's aggregate, not individual backend clients.
            # A process disappearing between queries also prevents attribution.
            if kind.startswith("M") or process not in table:
                total = None
                break
            if process not in owned:
                continue
            try:
                amount, unit = memory.split()
                value = float(amount) / 1024
                if unit != "MiB" or not math.isfinite(value) or value < 0:
                    raise ValueError("unsupported GPU memory value")
                total += value
            except (ValueError, TypeError):
                total = None
                break
        usage[uuid] = total
    return usage


# audit: purpose=memory.measure; effects=process; role=shared-helper
def telemetry(pid: int, gpu_ids: Sequence[str]) -> dict[str, float | None]:
    """Measure assigned UUIDs only; empty assignments produce no GPU observations.

    Zero requires complete native process accounting. Missing devices, MIG, WDDM,
    unowned process data, and allocations outside this assignment remain unknown.
    """
    result = dict.fromkeys(gpu_ids)
    if not result:
        return result
    devices = {gpu["uuid"]: gpu for gpu in gpu_memory_snapshot().get("devices", [])}
    if not result.keys() & devices.keys():
        return result
    nvidia = [gpu["uuid"] for gpu in devices.values() if gpu.get("vendor", "nvidia") == "nvidia"]
    usage = (_process_usage(pid) or dict.fromkeys(nvidia)) if nvidia else {}
    amd = [gpu for gpu in devices.values() if gpu.get("vendor") == "amd"]
    if amd:
        usage.update(_amd_process_usage(pid, amd))
    if any(
        uuid not in result and (value is None or value > 0)
        for uuid, value in usage.items()
    ):
        return result
    for uuid in result:
        device = devices.get(uuid)
        if (
            device
            and (device.get("vendor") == "amd" or uuid.startswith("GPU-"))
            and device.get("mig_mode") in {None, "Disabled", "N/A", "[N/A]"}
        ):
            result[uuid] = usage.get(uuid)
    return result


# audit: purpose=gpu.discover,identity.hash; effects=pure; role=shared-helper
def hardware_identity(devices: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Stable physical identity; enumeration order and current usage are incidental."""
    fields = ("vendor", "uuid", "name", "total_gib", "driver_version", "mig_mode", "pci_bus_id")
    return sorted(
        ({key: gpu.get(key) for key in fields} for gpu in devices),
        key=lambda gpu: gpu["uuid"] or "",
    )
