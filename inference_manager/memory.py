"""Exact-configuration memory profiles sampled only during calibration windows."""

from __future__ import annotations

import json
import math
import threading
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .contracts import LifecycleEvent, RequestNotification
from .gpu import telemetry
from .runtime import _write_json


class MemoryProfiles:
    # audit: purpose=memory.profile,state.read; effects=filesystem,state; role=internal
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self.profiles = {}
        if (
            isinstance(data, dict)
            and data.get("format") == 1
            and isinstance(data.get("profiles"), dict)
        ):
            for key, profile in data["profiles"].items():
                if self._valid(profile):
                    self.profiles[key] = profile

    # audit: purpose=memory.profile,config.validate; effects=pure; role=internal
    @staticmethod
    def _valid(profile):
        if not isinstance(profile, dict):
            return False
        measurements = profile.get("measurements")
        return (
            isinstance(measurements, dict)
            and all(
                isinstance(state, str)
                and isinstance(values, dict)
                and all(
                    isinstance(gpu, str)
                    and (
                        value is None
                        or (
                            isinstance(value, (float, int))
                            and not isinstance(value, bool)
                            and math.isfinite(value)
                            and value >= 0
                        )
                    )
                    for gpu, value in values.items()
                )
                for state, values in measurements.items()
            )
            and isinstance(profile.get("confirmed_states"), list)
            and all(isinstance(state, str) for state in profile["confirmed_states"])
            and all(
                type(profile.get(key)) is int and profile[key] >= 0
                for key in ("successful_operations", "target_operations")
            )
        )

    # audit: purpose=memory.profile,state.write; effects=filesystem; role=internal
    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(self.path, {"format": 1, "profiles": self.profiles})

    # audit: purpose=memory.profile; effects=state; role=internal
    def _profile(self, identity, target=3):
        return self.profiles.setdefault(
            identity.key(),
            {
                "identity": asdict(identity),
                "measurements": {},
                "confirmed_states": [],
                "successful_operations": 0,
                "target_operations": target,
                "updated_at": time.time(),
            },
        )

    # audit: purpose=memory.profile; effects=filesystem,state; role=shared-helper
    def configure(self, identity, target):
        with self.lock:
            profile = self._profile(identity, target)
            if profile["target_operations"] != target:
                profile["target_operations"] = target
                self._save()

    # audit: purpose=memory.profile; effects=pure; role=shared-helper
    def get(self, identity):
        with self.lock:
            return deepcopy(self.profiles.get(identity.key()))

    # audit: purpose=memory.profile; effects=filesystem,state; role=shared-helper
    def reset(self, identity):
        with self.lock:
            self.profiles.pop(identity.key(), None)
            self._save()

    # audit: purpose=memory.profile; effects=filesystem,state; role=shared-helper
    def record(self, identity, state, sample):
        """Missing telemetry invalidates the observed peak; zero remains measurable."""
        with self.lock:
            profile = self._profile(identity)
            previous = profile["measurements"].get(state, {})
            values = dict(previous)
            for gpu, value in sample.items():
                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (float, int))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    value = None
                values[gpu] = (
                    value
                    if gpu not in previous
                    else None
                    if previous[gpu] is None or value is None
                    else max(previous[gpu], value)
                )
            if state in profile["measurements"] and values == previous:
                return
            profile["measurements"][state] = values
            profile["updated_at"] = time.time()
            self._save()

    # audit: purpose=memory.profile; effects=filesystem,state; role=shared-helper
    def confirm(self, identity, state):
        with self.lock:
            profile = self._profile(identity)
            if state not in profile["confirmed_states"]:
                profile["confirmed_states"].append(state)
                self._save()

    # audit: purpose=memory.profile; effects=filesystem,state; role=shared-helper
    def complete_operation(self, identity, target):
        with self.lock:
            profile = self._profile(identity, target)
            profile["target_operations"] = target
            if profile["successful_operations"] < target:
                profile["successful_operations"] += 1
                self._save()
            return profile["successful_operations"]

    # audit: purpose=memory.budget; effects=pure; role=shared-helper
    def estimates(self, configuration, identity):
        profile = self.get(identity) or {}
        memory = configuration.get("memory", {})
        states = {"startup", "idle", "active"}
        states.update(
            f"{phase}:{mode}"
            for mode in configuration.get("offload_modes", ())
            for phase in ("offloaded", "resume")
        )
        values = {
            state: {gpu: None for gpu in configuration.get("gpu_ids", ())}
            for state in states
        }
        for state in profile.get("confirmed_states", ()):
            values.setdefault(state, {}).update(
                profile.get("measurements", {}).get(state, {})
            )
        values["active"].update(memory.get("service_budget_gib", {}))
        for state, overrides in memory.get("estimates", {}).items():
            values.setdefault(state, {}).update(overrides)
        return values

    # audit: purpose=memory.budget; effects=pure; role=shared-helper
    def sharing_budget(self, configuration, identity, state="active"):
        estimates = self.estimates(configuration, identity).get(state, {})
        memory = configuration.get("memory", {})
        if not memory.get("require_explicit_budget"):
            return estimates
        budgets = memory.get("service_budget_gib", {})
        return {
            gpu: None
            if gpu not in budgets
            or (
                gpu in memory.get("estimates", {}).get(state, {})
                and memory["estimates"][state][gpu] is None
            )
            else max(budgets[gpu], estimates.get(gpu) or 0.0)
            if state in {"startup", "active"}
            else estimates.get(gpu)
            for gpu in {*estimates, *budgets, *configuration.get("gpu_ids", ())}
        }


@dataclass
class _Window:
    instance_id: str
    identity: object
    gpu_ids: tuple[str, ...]
    states: tuple[str, ...]
    resident_state: str
    repeat: bool
    wake: threading.Event = field(default_factory=threading.Event)
    stopped: bool = False


class MemoryCalibration:
    # audit: purpose=memory.profile; effects=state; role=internal
    def __init__(self, manager, profiles, *, sample_interval=0.1, telemetry=telemetry):
        if sample_interval <= 0:
            raise ValueError("sample_interval must be positive")
        self.manager, self.profiles = manager, profiles
        self.sample_interval, self.telemetry = sample_interval, telemetry
        self.lock = threading.RLock()
        self.windows = {}
        self.work = {}
        self.idle_pending = set()
        self.threads = set()
        self.errors = {}
        self.closed = False
        self._unsubscribe = manager.subscribe(self._event)

    # audit: purpose=memory.profile; effects=pure; role=internal
    @staticmethod
    def _target(configuration):
        return configuration.get("memory", {}).get("calibration_operations", 3)

    # audit: purpose=memory.profile; effects=state; role=internal
    def _stop(self, instance_id):
        window = self.windows.pop(instance_id, None)
        if window:
            window.stopped = True
            window.wake.set()

    # audit: purpose=memory.profile; effects=filesystem,process,state,unknown; role=internal
    def _start(self, entry, states, *, repeat=False):
        existing = self.windows.get(entry.instance_id)
        if existing and existing.states == states and existing.repeat == repeat:
            existing.wake.set()
            return
        self._stop(entry.instance_id)
        window = _Window(
            entry.instance_id,
            entry.identity,
            tuple(entry.configuration.get("gpu_ids", ())),
            states,
            entry.state,
            repeat,
        )
        self.windows[entry.instance_id] = window
        thread = threading.Thread(target=self._run, args=(window,), daemon=True)
        self.threads.add(thread)
        thread.start()

    # audit: purpose=memory.profile,memory.measure; effects=filesystem,process,state,unknown; role=internal
    def _sample(self, window):
        with self.manager._child_lock:
            entry = self.manager.residents.get(window.instance_id)
            if (
                entry is None
                or entry.state != window.resident_state
                or entry.child is None
            ):
                return
            pid = entry.child.pid
        # ponytail: interval samples miss shorter peaks; use native peak metrics if needed.
        try:
            measured = self.telemetry(pid, window.gpu_ids)
        except Exception:  # noqa: BLE001 - telemetry failure is an unknown sample.
            measured = {}
        sample = {gpu: measured.get(gpu) for gpu in window.gpu_ids}
        with self.manager._child_lock, self.lock:
            entry = self.manager.residents.get(window.instance_id)
            if (
                self.windows.get(window.instance_id) is not window
                or window.stopped
                or entry is None
                or entry.state != window.resident_state
            ):
                return
            for state in window.states:
                self.profiles.record(window.identity, state, sample)
                if not window.repeat:
                    self.profiles.confirm(window.identity, state)

    # audit: purpose=memory.profile,memory.measure; effects=filesystem,process,state,unknown; role=callback
    def _run(self, window):
        try:
            while not window.stopped:
                self._sample(window)
                if not window.repeat:
                    break
                window.wake.wait(self.sample_interval)
                window.wake.clear()
        except Exception as exc:  # noqa: BLE001 - calibration must not abandon process ownership.
            with self.lock:
                self.errors[window.instance_id] = str(exc)
        finally:
            with self.lock:
                if self.windows.get(window.instance_id) is window:
                    self.windows.pop(window.instance_id)
                self.threads.discard(threading.current_thread())

    # audit: purpose=memory.profile; effects=filesystem,process,state,unknown; role=callback
    def _event(self, event):
        if not isinstance(event, (LifecycleEvent, RequestNotification)):
            return
        instance_id = (
            event.binding.instance_id
            if isinstance(event, RequestNotification)
            else event.instance_id
        )
        with self.manager._child_lock, self.lock:
            if self.closed:
                return
            entry = self.manager.residents.get(instance_id)
            if entry is None:
                self._stop(instance_id)
                self.work.pop(instance_id, None)
                self.idle_pending.discard(instance_id)
                return
            target = self._target(entry.configuration)
            self.profiles.configure(entry.identity, target)
            profile = self.profiles.get(entry.identity)
            completed = profile["successful_operations"]
            confirmed = profile["confirmed_states"]
            if isinstance(event, RequestNotification):
                if event.binding.kind not in {"inference", "job"}:
                    return
                active = self.work.setdefault(instance_id, set())
                if event.event == "admitted":
                    if completed < target:
                        active.add(event.binding.request_id)
                        self.idle_pending.add(instance_id)
                        self._start(entry, ("active",), repeat=True)
                    else:
                        self._stop(instance_id)
                elif event.event in {"completed", "failed", "cancelled"}:
                    tracked = event.binding.request_id in active
                    active.discard(event.binding.request_id)
                    if tracked and event.event == "completed":
                        completed = self.profiles.complete_operation(
                            entry.identity, target
                        )
                        if completed >= target:
                            self.profiles.confirm(entry.identity, "active")
                    if not active:
                        self.work.pop(instance_id, None)
                    if not active or completed >= target:
                        self._stop(instance_id)
                    if entry.state == "idle" and instance_id in self.idle_pending:
                        self.idle_pending.discard(instance_id)
                        self._start(entry, ("idle",))
                return
            if event.state in {"stopping", "failed"}:
                self._stop(instance_id)
                self.work.pop(instance_id, None)
                self.idle_pending.discard(instance_id)
                return
            mode = event.offload_mode
            if event.action == "load":
                if event.outcome == "started" and "startup" not in confirmed:
                    self._start(entry, ("startup",), repeat=True)
                elif event.outcome == "confirmed":
                    self._stop(instance_id)
                    states = tuple(
                        state for state in ("startup", "idle") if state not in confirmed
                    )
                    if states:
                        self._start(entry, states)
            elif event.action == "offload":
                self._stop(instance_id)
                if (
                    event.outcome == "confirmed"
                    and mode
                    and f"offloaded:{mode}" not in confirmed
                ):
                    self._start(entry, (f"offloaded:{mode}",))
            elif event.action == "resume" and mode:
                state = f"resume:{mode}"
                if event.outcome == "started" and state not in confirmed:
                    self._start(entry, (state,), repeat=True)
                elif event.outcome == "confirmed":
                    self._stop(instance_id)
                    if state not in confirmed:
                        self._start(entry, (state,))

    # audit: purpose=memory.profile,state.observe; effects=pure; role=shared-helper
    def status(self, instance_id):
        with self.manager._child_lock, self.lock:
            entry = self.manager.residents.get(instance_id)
            if entry is None:
                return {
                    "sampling": False,
                    "complete": False,
                    "reason": "instance is not resident",
                }
            profile = self.profiles.get(entry.identity) or {}
            target = self._target(entry.configuration)
            required = ["startup", "idle", *(["active"] if target else [])]
            measurements = profile.get("measurements", {})
            missing = [
                state
                for state in required
                if state not in profile.get("confirmed_states", ())
                or not entry.configuration.get("gpu_ids")
                or any(
                    measurements.get(state, {}).get(gpu) is None
                    for gpu in entry.configuration.get("gpu_ids", ())
                )
            ]
            successful = profile.get("successful_operations", 0)
            return {
                "sampling": instance_id in self.windows,
                "complete": successful >= target and not missing,
                "successful_operations": successful,
                "target_operations": target,
                "missing_states": missing,
                "states": tuple(self.windows[instance_id].states)
                if instance_id in self.windows
                else (),
                "sample_interval_seconds": self.sample_interval,
                "sharing_margin_gib": entry.configuration.get("memory", {}).get(
                    "sharing_margin_gib", 2.0
                ),
                "error": self.errors.get(instance_id),
            }

    # audit: purpose=memory.profile; effects=filesystem,process,state,unknown; role=shared-helper
    def recalibrate(self, instance_id):
        with self.manager._child_lock, self.lock:
            entry = self.manager.residents[instance_id]
            if entry.state != "idle" or any(
                binding.kind in {"inference", "job"}
                for binding in entry.requests.values()
            ):
                raise RuntimeError("recalibration requires an idle resident")
            self._stop(instance_id)
            self.work.pop(instance_id, None)
            self.idle_pending.discard(instance_id)
            self.errors.pop(instance_id, None)
            self.profiles.reset(entry.identity)
            self.profiles.configure(entry.identity, self._target(entry.configuration))
            self._start(entry, ("idle",))
        return self.status(instance_id)

    # audit: purpose=memory.profile; effects=state; role=shared-helper
    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._unsubscribe()
            for instance_id in tuple(self.windows):
                self._stop(instance_id)
            threads = tuple(self.threads)
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join()
