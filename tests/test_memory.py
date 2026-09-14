"""Finite calibration driven by fake lifecycle time and GPU measurements."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from inference_manager.contracts import (
    ConfigurationIdentity,
    LifecycleEvent,
    RequestBinding,
    RequestNotification,
)
from inference_manager.memory import MemoryCalibration, MemoryProfiles


def identity():
    return ConfigurationIdentity(
        "config", ("weights",), "runtime", ("GPU-A:hardware",), "patch"
    )


def configuration(target=3):
    return {
        "name": "model",
        "backend": "fake",
        "gpu_ids": ("GPU-A",),
        "offload_modes": ("host", "discard"),
        "memory": {
            "calibration_operations": target,
            "estimates": {},
            "sharing_margin_gib": 2.0,
        },
    }


def eventually(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < deadline, "calibration worker did not settle"
        time.sleep(0.002)


class Harness:
    def __init__(self, path, target=3):
        self._child_lock = threading.RLock()
        self.listeners = []
        self.clock = 0.0
        self.entry = SimpleNamespace(
            instance_id="instance",
            identity=identity(),
            configuration=configuration(target),
            child=None,
            state="starting",
            requests={},
        )
        self.residents = {"instance": self.entry}
        self.values = {"GPU-A": 4.0}
        self.calls = []
        self.sequence = 0
        self.profiles = MemoryProfiles(path)
        self.calibration = MemoryCalibration(
            self, self.profiles, telemetry=self.telemetry, sample_interval=0.005
        )

    def subscribe(self, callback):
        self.listeners.append(callback)
        return lambda: self.listeners.remove(callback)

    def telemetry(self, pid, gpu_ids):
        self.calls.append((pid, gpu_ids, self.clock))
        return dict(self.values)

    def event(self, event):
        with self._child_lock:
            self.clock += 1.0
            for listener in tuple(self.listeners):
                listener(replace(event, timestamp=self.clock))

    def lifecycle(self, action, state, outcome, mode=None):
        with self._child_lock:
            previous, self.entry.state = self.entry.state, state
            self.event(
                LifecycleEvent(
                    "instance", action, state, previous, outcome, offload_mode=mode
                )
            )

    def started(self):
        self.lifecycle("load", "starting", "started")
        self.entry.child = SimpleNamespace(pid=123)
        self.lifecycle("load", "starting", "started")
        eventually(
            lambda: (
                "startup"
                in (self.profiles.get(identity()) or {}).get("measurements", {})
            )
        )
        self.lifecycle("load", "idle", "confirmed")
        self.settled()

    def admitted(self, kind="inference"):
        with self._child_lock:
            self.sequence += 1
            binding = RequestBinding(
                str(self.sequence),
                "instance",
                self.entry.configuration,
                self.entry.identity,
                kind,
            )
            self.entry.requests[binding.request_id] = binding
            if kind in {"inference", "job"}:
                self.entry.state = "executing"
            self.event(RequestNotification(binding, "admitted"))
        return binding

    def finished(self, binding, outcome="completed"):
        with self._child_lock:
            self.entry.requests.pop(binding.request_id)
            if not any(
                item.kind in {"inference", "job"}
                for item in self.entry.requests.values()
            ):
                self.entry.state = "idle"
            self.event(RequestNotification(binding, outcome))

    def measured(self, state, expected):
        eventually(
            lambda: (
                (self.profiles.get(identity()) or {}).get("measurements", {}).get(state)
                == expected
            )
        )

    def settled(self):
        eventually(lambda: not self.calibration.status("instance")["sampling"])

    def close(self):
        self.calibration.close()


@pytest.fixture
def harness(tmp_path):
    harness = Harness(tmp_path / "memory.json")
    try:
        yield harness
    finally:
        harness.close()


def test_startup_waits_for_pid_then_stops_between_operations(harness):
    harness.lifecycle("load", "starting", "started")
    time.sleep(0.02)
    assert harness.calls == []
    harness.entry.child = SimpleNamespace(pid=123)
    harness.lifecycle("load", "starting", "started")
    harness.measured("startup", {"GPU-A": 4.0})
    harness.values = {"GPU-A": 2.0}
    harness.lifecycle("load", "idle", "confirmed")
    harness.settled()
    assert harness.profiles.estimates(configuration(), identity())["startup"] == {
        "GPU-A": 4.0
    }
    assert harness.profiles.estimates(configuration(), identity())["idle"] == {
        "GPU-A": 2.0
    }
    sampled = len(harness.calls)
    time.sleep(0.025)
    assert len(harness.calls) == sampled
    assert harness.calibration.status("instance")["complete"] is False


def test_first_three_successes_finish_calibration_and_future_work_does_not_sample(
    harness,
):
    harness.started()
    for index in range(3):
        harness.values = {"GPU-A": 8.0 + index}
        binding = harness.admitted("job" if index == 1 else "inference")
        harness.measured("active", {"GPU-A": 8.0 + index})
        harness.event(RequestNotification(binding, "submitted"))
        assert harness.calibration.status("instance")["successful_operations"] == index
        harness.values = {"GPU-A": 3.0}
        harness.finished(binding)
        harness.settled()
    status = harness.calibration.status("instance")
    assert status["complete"] is True
    assert status["successful_operations"] == 3
    assert status["sharing_margin_gib"] == 2.0
    assert harness.profiles.estimates(configuration(), identity())["active"] == {
        "GPU-A": 10.0
    }
    sampled = len(harness.calls)
    harness.values = {"GPU-A": 99.0}
    later = harness.admitted()
    harness.finished(later)
    time.sleep(0.025)
    assert len(harness.calls) == sampled
    assert harness.profiles.get(identity())["successful_operations"] == 3
    assert harness.profiles.estimates(configuration(), identity())["active"] == {
        "GPU-A": 10.0
    }


def test_concurrent_requests_share_one_peak_and_idle_waits_for_all_work(harness):
    harness.entry.configuration["memory"]["calibration_operations"] = 1
    harness.started()
    harness.values = {"GPU-A": 8.0}
    first = harness.admitted()
    window = harness.calibration.windows["instance"]
    second = harness.admitted("job")
    assert harness.calibration.windows["instance"] is window
    harness.measured("active", {"GPU-A": 8.0})
    prior_idle = harness.profiles.get(identity())["measurements"]["idle"]
    harness.finished(first)
    assert harness.entry.state == "executing"
    assert not harness.calibration.status("instance")["sampling"]
    assert harness.profiles.get(identity())["measurements"]["idle"] == prior_idle
    third = harness.admitted()
    harness.values = {"GPU-A": 5.0}
    harness.finished(second)
    assert not harness.calibration.status("instance")["sampling"]
    assert harness.profiles.get(identity())["measurements"]["idle"] == prior_idle
    harness.finished(third)
    harness.settled()
    assert harness.profiles.get(identity())["measurements"]["idle"] == {"GPU-A": 5.0}
    assert harness.profiles.get(identity())["successful_operations"] == 1


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_failed_or_cancelled_operations_do_not_complete_calibration(harness, outcome):
    harness.entry.configuration["memory"]["calibration_operations"] = 1
    harness.started()
    harness.values = {"GPU-A": 8.0}
    binding = harness.admitted()
    harness.measured("active", {"GPU-A": 8.0})
    harness.finished(binding, outcome)
    harness.settled()
    assert harness.profiles.get(identity())["successful_operations"] == 0
    assert harness.profiles.estimates(configuration(), identity())["active"] == {
        "GPU-A": None
    }
    assert harness.calibration.status("instance")["complete"] is False


def test_cancel_request_does_not_end_sampling_before_actual_completion(harness):
    harness.entry.configuration["memory"]["calibration_operations"] = 1
    harness.started()
    binding = harness.admitted("job")
    harness.measured("active", {"GPU-A": 4.0})
    harness.event(RequestNotification(binding, "cancel_requested"))
    assert harness.calibration.status("instance")["sampling"]
    harness.finished(binding)
    harness.settled()
    assert harness.calibration.status("instance")["complete"]


def test_observation_and_control_do_not_start_calibration_windows(harness):
    harness.started()
    sampled = len(harness.calls)
    for kind in ("observation", "control"):
        binding = harness.admitted(kind)
        harness.finished(binding)
    time.sleep(0.02)
    assert len(harness.calls) == sampled
    assert harness.profiles.get(identity())["successful_operations"] == 0


def test_close_stops_active_sampling_and_ignores_later_notifications(harness):
    harness.started()
    binding = harness.admitted()
    harness.measured("active", {"GPU-A": 4.0})
    harness.calibration.close()
    assert not harness.calibration.windows
    assert not harness.calibration.threads
    sampled = len(harness.calls)
    harness.calibration._event(RequestNotification(binding, "completed"))
    time.sleep(0.02)
    assert len(harness.calls) == sampled
    assert harness.profiles.get(identity())["successful_operations"] == 0


def test_modes_measure_only_first_natural_release_and_resume(harness):
    harness.started()
    for index, mode in enumerate(("host", "discard")):
        harness.values = {"GPU-A": 1.0 + index}
        harness.lifecycle("offload", "offloading", "started", mode)
        assert not harness.calibration.status("instance")["sampling"]
        harness.lifecycle("offload", "offloaded", "confirmed", mode)
        harness.settled()
        assert (
            harness.profiles.estimates(configuration(), identity())[f"offloaded:{mode}"]
            == harness.values
        )
        harness.values = {"GPU-A": 9.0 + index}
        harness.lifecycle("resume", "resuming", "started", mode)
        harness.measured(f"resume:{mode}", harness.values)
        harness.values = {"GPU-A": 4.0}
        harness.lifecycle("resume", "idle", "confirmed", mode)
        harness.settled()
        assert harness.profiles.estimates(configuration(), identity())[
            f"resume:{mode}"
        ] == {"GPU-A": 9.0 + index}
    sampled = len(harness.calls)
    for mode in ("host", "discard"):
        harness.lifecycle("offload", "offloading", "started", mode)
        harness.lifecycle("offload", "offloaded", "confirmed", mode)
        harness.lifecycle("resume", "resuming", "started", mode)
        harness.lifecycle("resume", "idle", "confirmed", mode)
    time.sleep(0.025)
    assert len(harness.calls) == sampled


def test_failed_resume_and_stop_keep_partial_profile_incomplete(harness):
    harness.started()
    harness.lifecycle("resume", "resuming", "started", "host")
    harness.measured("resume:host", {"GPU-A": 4.0})
    harness.lifecycle("resume", "failed", "failed", "host")
    harness.settled()
    assert harness.profiles.estimates(configuration(), identity())["resume:host"] == {
        "GPU-A": None
    }
    sampled = len(harness.calls)
    harness.lifecycle("stop", "stopping", "started")
    harness.lifecycle("stop", "stopping", "confirmed")
    harness.residents.pop("instance")
    time.sleep(0.025)
    assert len(harness.calls) == sampled
    assert harness.calibration.status("instance")["complete"] is False


def test_explicit_estimates_unknown_zero_and_service_budget_precedence(tmp_path):
    profiles = MemoryProfiles(tmp_path / "memory.json")
    selected = configuration()
    selected["gpu_ids"] = ("GPU-A", "GPU-B")
    profiles.record(identity(), "active", {"GPU-A": 4.0, "GPU-B": 0.0})
    profiles.confirm(identity(), "active")
    assert profiles.estimates(selected, identity())["active"] == {
        "GPU-A": 4.0,
        "GPU-B": 0.0,
    }
    profiles.record(identity(), "active", {"GPU-A": None, "GPU-B": 0.0})
    profiles.record(identity(), "active", {"GPU-A": 8.0, "GPU-B": 0.0})
    assert profiles.get(identity())["measurements"]["active"]["GPU-A"] is None
    selected["memory"].update(
        service_budget_gib={"GPU-A": 12.0, "GPU-B": 7.0},
        estimates={"active": {"GPU-A": 2.0, "GPU-B": None}},
    )
    assert profiles.estimates(selected, identity())["active"] == {
        "GPU-A": 2.0,
        "GPU-B": None,
    }
    selected["memory"]["require_explicit_budget"] = True
    assert profiles.sharing_budget(selected, identity()) == {
        "GPU-A": 12.0,
        "GPU-B": None,
    }
    selected["memory"]["estimates"].update(
        startup={"GPU-A": 15.0, "GPU-B": 2.0},
        idle={"GPU-A": 2.0, "GPU-B": None},
        **{"offloaded:host": {"GPU-A": 1.0, "GPU-B": None}},
    )
    assert profiles.sharing_budget(selected, identity(), "startup") == {
        "GPU-A": 15.0,
        "GPU-B": 7.0,
    }
    assert profiles.sharing_budget(selected, identity(), "idle") == {
        "GPU-A": 2.0,
        "GPU-B": None,
    }
    assert profiles.sharing_budget(selected, identity(), "offloaded:host") == {
        "GPU-A": 1.0,
        "GPU-B": None,
    }
    selected["memory"]["service_budget_gib"] = {}
    assert profiles.sharing_budget(selected, identity()) == {
        "GPU-A": None,
        "GPU-B": None,
    }
    assert profiles.get(identity())["measurements"]["active"]["GPU-B"] == 0.0


def test_unknown_telemetry_never_claims_a_complete_calibration(harness):
    harness.entry.configuration["memory"]["calibration_operations"] = 1
    harness.values = {}
    harness.started()
    binding = harness.admitted()
    harness.measured("active", {"GPU-A": None})
    harness.finished(binding)
    harness.settled()
    assert harness.calibration.status("instance")["successful_operations"] == 1
    assert harness.calibration.status("instance")["complete"] is False
    assert harness.profiles.estimates(configuration(), identity())["active"] == {
        "GPU-A": None
    }
    sampled = len(harness.calls)
    later = harness.admitted()
    harness.finished(later)
    time.sleep(0.025)
    assert len(harness.calls) == sampled


def test_recalibrate_captures_idle_without_fake_restart_or_offload(harness):
    harness.started()
    binding = harness.admitted()
    with pytest.raises(RuntimeError, match="idle"):
        harness.calibration.recalibrate("instance")
    harness.finished(binding)
    harness.settled()
    harness.values = {"GPU-A": 2.0}
    harness.calibration.recalibrate("instance")
    harness.settled()
    profile = harness.profiles.get(identity())
    assert profile["measurements"] == {"idle": {"GPU-A": 2.0}}
    assert profile["successful_operations"] == 0
    assert profile["confirmed_states"] == ["idle"]
    assert harness.entry.child.pid == 123
    assert harness.entry.state == "idle"


def test_reusing_complete_profile_starts_no_sampler(tmp_path):
    path = tmp_path / "memory.json"
    profile = MemoryProfiles(path)
    for state in ("startup", "idle", "active"):
        profile.record(identity(), state, {"GPU-A": 4.0})
        profile.confirm(identity(), state)
    for _ in range(3):
        profile.complete_operation(identity(), 3)
    harness = Harness(path)
    try:
        harness.entry.child = SimpleNamespace(pid=123)
        harness.lifecycle("load", "starting", "started")
        harness.lifecycle("load", "idle", "confirmed")
        time.sleep(0.02)
        assert harness.calls == []
        assert harness.calibration.status("instance")["complete"]
    finally:
        harness.close()
