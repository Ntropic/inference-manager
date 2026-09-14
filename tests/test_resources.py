from __future__ import annotations

import ctypes
import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest

from inference_manager import resources
from inference_manager.contracts import (
    ConfigurationIdentity,
    OffloadMode,
    RequestBinding,
    Resources,
)
from inference_manager.memory import MemoryProfiles
from inference_manager.resources import ReservationTarget, ResourceReader


def configuration(name="one", gpu_ids=("GPU-A",)):
    return {
        "name": name,
        "backend": "fake",
        "gpu_ids": gpu_ids,
        "offload_modes": ("sleep",),
        "memory": {
            "estimates": {},
            "sharing_margin_gib": 2,
            "calibration_operations": 3,
        },
    }


def identity(name="one"):
    return ConfigurationIdentity(name, (), "installed", ("physical",), "patches")


def resident(name="one", gpu_ids=("GPU-A",), state="idle"):
    return SimpleNamespace(
        instance_id=name,
        configuration=configuration(name, gpu_ids),
        identity=identity(name),
        child=SimpleNamespace(pid=100 if name == "one" else 200),
        state=state,
        status={},
        requests={},
        offload_mode=None,
        reservation=Resources(host_gib=0.0),
    )


@pytest.fixture
def fixture(tmp_path):
    entry = resident()
    memory = MemoryProfiles(tmp_path / "profiles.json")
    mode = OffloadMode(
        "sleep", Resources((("GPU-A", 1),), 8), Resources((("GPU-A", 9),), 0)
    )
    backend = SimpleNamespace(
        _child_lock=threading.RLock(),
        residents={"one": entry},
        memory=memory,
        offload_modes=lambda _instance: (mode,),
    )
    inventory = [
        {"uuid": "GPU-A", "total_gib": 24, "used_gib": 10},
        {"uuid": "GPU-B", "total_gib": 16, "used_gib": 3},
    ]
    samples = {100: {"GPU-A": 4}, 200: {"GPU-B": 2}}

    def measure(pid, _gpus):
        assert not backend._child_lock._is_owned()
        return samples[pid]

    reader = ResourceReader(
        backend,
        inventory=lambda: {"devices": inventory},
        measure=measure,
        host=lambda: 20,
    )
    return SimpleNamespace(
        backend=backend,
        entry=entry,
        memory=memory,
        mode=mode,
        inventory=inventory,
        samples=samples,
        reader=reader,
    )


def test_snapshots_use_actual_memory_and_do_not_credit_learned_peaks(fixture):
    f = fixture
    for state, amount in (
        ("startup", 12),
        ("idle", 8),
        ("active", 16),
        ("offloaded:sleep", 1),
        ("resume:sleep", 14),
    ):
        f.memory.record(f.entry.identity, state, {"GPU-A": amount})
        f.memory.confirm(f.entry.identity, state)
    f.entry.requests = {
        "request": RequestBinding(
            "request", "one", f.entry.configuration, f.entry.identity
        )
    }
    waiting = RequestBinding("waiting", "", f.entry.configuration, f.entry.identity)
    original = deepcopy(f.entry.configuration)
    snapshot = f.reader.snapshot((waiting,), (), "resident-first")
    assert [gpu.external_gib for gpu in snapshot.gpus] == [6, 3]
    current = snapshot.residents[0]
    assert dict(current.current.gpu_gib) == {"GPU-A": 4}
    assert current.active_requests == 1
    assert current.offload_modes == (f.mode,)
    assert current.identity is f.entry.identity
    assert current.configuration["memory"]["estimates"]["active"] == {"GPU-A": 16}
    assert snapshot.waiting[0].configuration["memory"]["estimates"]["resume:sleep"] == {
        "GPU-A": 14
    }
    assert snapshot.waiting[0].identity is waiting.identity
    assert f.entry.configuration == original
    assert snapshot.host_available_gib == 20
    assert snapshot.policy == "resident-first"


def test_explicit_budget_rules_are_used_for_every_state(fixture):
    f = fixture
    f.entry.configuration["memory"].update(require_explicit_budget=True)
    f.memory.record(f.entry.identity, "active", {"GPU-A": 4})
    f.memory.confirm(f.entry.identity, "active")
    snapshot = f.reader.snapshot()
    assert snapshot.residents[0].configuration["memory"]["estimates"]["active"] == {
        "GPU-A": None
    }
    f.entry.configuration["memory"]["service_budget_gib"] = {"GPU-A": 10}
    snapshot = f.reader.snapshot()
    estimates = snapshot.residents[0].configuration["memory"]["estimates"]
    assert estimates["active"] == {"GPU-A": 10}
    assert estimates["startup"] == {"GPU-A": 10}


def test_each_gpu_subtracts_only_confirmed_owners(fixture):
    f = fixture
    f.backend.residents["two"] = resident("two", ("GPU-B",))
    assert [gpu.external_gib for gpu in f.reader.snapshot().gpus] == [6, 1]
    f.samples[100]["GPU-A"] = None
    assert [gpu.external_gib for gpu in f.reader.snapshot().gpus] == [None, 1]
    f.samples[100]["GPU-A"] = 0
    assert [gpu.external_gib for gpu in f.reader.snapshot().gpus] == [10, 1]
    f.samples[100]["GPU-A"] = (
        11  # Process/global snapshots disagree; never clamp to zero.
    )
    assert f.reader.snapshot().gpus[0].external_gib is None


def test_unresolved_assignment_never_silently_rewrites_identity_or_scope(fixture):
    f = fixture
    f.entry.configuration["gpu_ids"] = ()
    f.entry.status = {"gpu_memory": {"selected_uuids": ["GPU-A"]}}
    snapshot = f.reader.snapshot()
    assert snapshot.residents[0].configuration["gpu_ids"] == ()
    assert snapshot.residents[0].identity is f.entry.identity
    assert [gpu.external_gib for gpu in snapshot.gpus] == [6, None]
    f.entry.status = {}
    assert all(gpu.external_gib is None for gpu in f.reader.snapshot().gpus)


def test_transition_targets_follow_allocation_growth_without_double_count(fixture):
    f = fixture
    f.entry.state = "starting"
    target = ReservationTarget("load", "one", Resources((("GPU-A", 12),), 0))
    first = f.reader.snapshot((), (target,))
    assert dict(first.reservations)["one"].gpu_gib == (("GPU-A", 8),)
    f.samples[100]["GPU-A"] = 9
    second = f.reader.snapshot((), (target,))
    assert dict(second.reservations)["one"].gpu_gib == (("GPU-A", 3),)
    assert (
        dict(second.residents[0].current.gpu_gib)["GPU-A"]
        + dict(second.reservations)["one"].gpu_gib[0][1]
        == 12
    )
    f.samples[100]["GPU-A"] = 13
    assert dict(f.reader.snapshot((), (target,)).reservations)["one"].gpu_gib == (
        ("GPU-A", 0),
    )


def test_duplicate_owner_targets_use_max_and_pending_loads_keep_full_target(fixture):
    targets = (
        ReservationTarget("one-request", "one", Resources((("GPU-A", 12),), 3)),
        ReservationTarget("another-request", "one", Resources((("GPU-A", 10),), 2)),
        ReservationTarget("pending", None, Resources((("GPU-B", 8),), 0)),
    )
    result = dict(fixture.reader.snapshot((), targets).reservations)
    assert result == {
        "one": Resources((("GPU-A", 8),), 3),
        "pending": Resources((("GPU-B", 8),), 0),
    }
    fixture.samples[100]["GPU-A"] = None
    assert dict(fixture.reader.snapshot((), targets).reservations)["one"].gpu_gib == (
        ("GPU-A", None),
    )


def test_native_host_reservation_is_not_duplicated_or_retained_after_release(fixture):
    f = fixture
    f.entry.state = "offloading"
    f.entry.reservation = Resources(host_gib=8)
    target = ReservationTarget("release", "one", Resources((("GPU-A", 6),), 8))
    snapshot = f.reader.snapshot((), (target,))
    assert dict(snapshot.reservations)["one"].host_gib == 8
    assert snapshot.host_available_gib == 20
    f.entry.state = "offloaded"
    f.entry.offload_mode = "sleep"
    f.entry.reservation = Resources(host_gib=0)
    f.reader.host = lambda: 12  # OS already accounts for the retained host backup.
    snapshot = f.reader.snapshot()
    assert snapshot.reservations == () and snapshot.host_available_gib == 12
    assert snapshot.residents[0].offload_mode == "sleep"


def test_racing_state_change_discards_old_measurement_and_host_credit(fixture):
    f = fixture

    def measure(_pid, _gpu_ids):
        f.entry.state = "offloaded"
        return {"GPU-A": 4}

    f.reader.measure = measure
    snapshot = f.reader.snapshot()
    assert snapshot.residents[0].state == "offloaded"
    assert dict(snapshot.residents[0].current.gpu_gib) == {"GPU-A": None}
    assert snapshot.gpus[0].external_gib is None
    assert snapshot.host_available_gib is None


def test_new_resident_during_sampling_has_unknown_current(fixture):
    f = fixture

    def measure(_pid, _gpu_ids):
        f.backend.residents["two"] = resident("two", ("GPU-B",))
        return {"GPU-A": 4}

    f.reader.measure = measure
    snapshot = f.reader.snapshot()
    assert dict(snapshot.residents[1].current.gpu_gib) == {"GPU-B": None}
    assert snapshot.gpus[1].external_gib is None


def test_unavailable_inventory_and_cpu_only_host_fallback(fixture):
    fixture.reader.inventory = dict
    snapshot = fixture.reader.snapshot()
    assert snapshot.gpus == () and snapshot.host_available_gib == 20
    fixture.inventory[0]["mig_mode"] = "Enabled"
    fixture.reader.inventory = lambda: {"devices": fixture.inventory}
    assert fixture.reader.snapshot().gpus[0].external_gib is None


def test_linux_host_memory_uses_memavailable(monkeypatch):
    monkeypatch.setattr(resources.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        resources.Path,
        "read_text",
        lambda *_args, **_kwargs: "MemFree: 1024 kB\nMemAvailable: 8388608 kB\n",
    )
    assert resources.host_available_gib() == 8
    monkeypatch.setattr(
        resources.Path,
        "read_text",
        lambda *_args, **_kwargs: "MemAvailable: unavailable",
    )
    assert resources.host_available_gib() is None


def test_macos_host_memory_counts_free_and_inactive_without_speculative_twice(
    monkeypatch,
):
    monkeypatch.setattr(resources.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        resources.subprocess,
        "check_output",
        lambda *_args, **_kwargs: (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 32768.\nPages inactive: 65536.\nPages speculative: 2000.\n"
        ),
    )
    assert resources.host_available_gib() == 1.5
    monkeypatch.setattr(
        resources.subprocess, "check_output", lambda *_args, **_kwargs: "unavailable"
    )
    assert resources.host_available_gib() is None


def test_windows_host_memory_queries_native_available_physical_counter(monkeypatch):
    class Query:
        def __call__(self, pointer):
            assert pointer._obj.dwLength == ctypes.sizeof(pointer._obj)
            pointer._obj.ullAvailPhys = 5 * 1024**3
            return True

    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda *_args, **_kwargs: SimpleNamespace(GlobalMemoryStatusEx=Query()),
        raising=False,
    )
    assert resources._windows_available_ram() == 5
