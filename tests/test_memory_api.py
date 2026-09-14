"""Memory controls expose measurements without starting work or releasing residents."""

from copy import deepcopy
from threading import RLock
from types import SimpleNamespace

import pytest

from inference_manager.admission import RequestAdmission
from inference_manager.app import ControlService, HttpError
from inference_manager.contracts import ConfigurationIdentity
from inference_manager.memory import MemoryProfiles


def configuration(name, gpu="GPU-a", active=6.0, margin=2.0):
    return {
        "name": name,
        "backend": "fake",
        "gpu_ids": (gpu,),
        "offload_modes": ("release",),
        "memory": {
            "estimates": {"active": {gpu: active}},
            "sharing_margin_gib": margin,
            "calibration_operations": 3,
            "service_budget_gib": {},
            "require_explicit_budget": False,
        },
    }


@pytest.fixture
def service(tmp_path, monkeypatch):
    service = ControlService.__new__(ControlService)
    configurations = {
        "one": configuration("one"),
        "two": configuration("two", active=8.0, margin=3.0),
    }
    service.registry = SimpleNamespace(
        load=lambda: {"models": configurations},
        resolve_configuration=deepcopy,
    )
    service.request_record = lambda name: configurations[name]
    profiles = MemoryProfiles(tmp_path / "profiles.json")
    service.backend = SimpleNamespace(
        _child_lock=RLock(),
        subscribe=lambda _callback: lambda: None,
        memory=profiles,
        residents={},
        configuration_identity=lambda config: ConfigurationIdentity(
            config["name"], (), "runtime", tuple(config["gpu_ids"]), "patches"
        ),
    )
    resets = []

    def recalibrate(instance_id):
        resets.append(instance_id)
        profiles.reset(service.backend.residents[instance_id].identity)
        return {"sampling": True, "successful_operations": 0}

    service.backend.calibration = SimpleNamespace(
        status=lambda _: {"sampling": False, "successful_operations": 3, "complete": True},
        recalibrate=recalibrate,
    )
    service.configurations = configurations
    service.resets = resets
    service.devices = [
        {"uuid": "GPU-a", "free_gib": 20.0, "total_gib": 24.0},
        {"uuid": "GPU-b", "free_gib": 12.0, "total_gib": 16.0},
    ]
    monkeypatch.setattr(
        "inference_manager.app.gpu_memory_snapshot", lambda: {"devices": service.devices}
    )
    service.admission = RequestAdmission(service)
    yield service
    service.admission.close_sync()


def resident(service, name="one", state="idle", kind=None):
    config = service.configurations[name]
    entry = SimpleNamespace(
        instance_id=name + "-instance",
        configuration=config,
        identity=service.backend.configuration_identity(config),
        state=state,
        offload_mode=None,
        requests={"request": SimpleNamespace(kind=kind)} if kind else {},
    )
    service.backend.residents[entry.instance_id] = entry
    return entry


def test_report_preserves_states_explicit_precedence_and_calibration(service):
    entry = resident(service)
    profiles = service.backend.memory
    for state, value in {"startup": 10.0, "idle": 2.0, "active": 5.0,
                         "offloaded:release": 1.0, "resume:release": 9.0}.items():
        profiles.record(entry.identity, state, {"GPU-a": value})
        profiles.confirm(entry.identity, state)
    report = service.memory_report({"names": ["one"]})
    item = report["configurations"][0]
    assert item["estimates_gib"] == {
        "startup": {"GPU-a": 10.0}, "idle": {"GPU-a": 2.0},
        "active": {"GPU-a": 6.0}, "offloaded:release": {"GPU-a": 1.0},
        "resume:release": {"GPU-a": 9.0},
    }
    assert item["profile"]["measurements"]["active"] == {"GPU-a": 5.0}
    assert item["residents"][0]["calibration"]["complete"] is True
    assert item["sharing_margin_gib"] == 2.0
    assert report["fits"] is None
    assert service.resets == []


@pytest.mark.parametrize("available, fits", [(20.0, True), (18.0, False)])
def test_shared_gpu_margin_added_once_per_configuration(service, available, fits):
    service.devices[0]["free_gib"] = available
    report = service.memory_report({"names": ["one", "one", "two"]})
    assert report["required_gib"] == {"GPU-a": 19.0}
    assert report["fits"] is fits
    assert len(report["configurations"]) == 2


def test_isolated_gpus_do_not_pool_capacity_or_add_sharing_margins(service):
    service.configurations["two"] = configuration("two", "GPU-b", active=13.0)
    report = service.memory_report({})
    assert report["required_gib"] == {"GPU-a": 6.0, "GPU-b": 13.0}
    assert report["fits"] is False


def test_single_configuration_uses_no_sharing_margin(service):
    service.devices[0]["free_gib"] = 6.0
    report = service.memory_report({"names": ["one"]})
    assert report["required_gib"] == {"GPU-a": 6.0}
    assert report["fits"] is True


def test_existing_other_resident_makes_shared_gpu_fit_unknown(service):
    resident(service, "two")
    report = service.memory_report({"names": ["one"]})
    assert report["required_gib"] == {"GPU-a": 8.0}
    assert report["fits"] is None
    assert "projected memory use is unknown" in report["reason"]


def test_resident_on_independent_gpu_does_not_prevent_fit_comparison(service):
    service.configurations["two"] = configuration("two", "GPU-b")
    resident(service, "two")
    report = service.memory_report({"names": ["one"]})
    assert report["required_gib"] == {"GPU-a": 6.0}
    assert report["fits"] is True


@pytest.mark.parametrize("missing", ["telemetry", "budget", "assignment", "service-budget"])
def test_missing_capacity_evidence_returns_unknown(service, missing):
    config = service.configurations["one"]
    if missing == "telemetry":
        service.devices.clear()
    elif missing == "assignment":
        config["gpu_ids"] = ()
    elif missing == "service-budget":
        config["memory"]["require_explicit_budget"] = True
    else:
        config["memory"]["estimates"] = {}
    report = service.memory_report({"names": ["one"]})
    assert report["fits"] is None
    assert report["reason"]


def test_recalibration_resets_only_requested_idle_resident(service):
    one = resident(service)
    two = resident(service, "two", state="executing", kind="inference")
    for entry in (one, two):
        service.backend.memory.record(entry.identity, "active", {"GPU-a": 5.0})
    result = service.memory_recalibrate({"name": "one"})
    assert service.resets == [one.instance_id]
    assert result["calibration"][one.instance_id]["successful_operations"] == 0
    assert service.backend.memory.get(one.identity) is None
    assert service.backend.memory.get(two.identity) is not None


@pytest.mark.parametrize("state, kind", [("executing", "inference"), ("idle", "job"),
                                        ("offloaded", None), ("starting", None)])
def test_recalibration_rejects_busy_or_transitioning_resident(service, state, kind):
    entry = resident(service, state=state, kind=kind)
    service.backend.memory.record(entry.identity, "active", {"GPU-a": 5.0})
    with pytest.raises(HttpError, match="idle resident") as failure:
        service.memory_recalibrate({"name": "one"})
    assert failure.value.status_code == 409
    assert service.resets == []
    assert service.backend.memory.get(entry.identity) is not None


def test_nonresident_reset_preserves_other_configuration_profiles(service):
    one, two = (
        service.backend.configuration_identity(service.configurations[name])
        for name in ("one", "two")
    )
    for identity in (one, two):
        service.backend.memory.record(identity, "active", {"GPU-a": 5.0})
    assert service.memory_recalibrate({"name": "one"})["calibration"] == {}
    assert service.backend.memory.get(one) is None
    assert service.backend.memory.get(two) is not None
    assert service.resets == []


@pytest.mark.parametrize("payload", [None, [], {}, {"name": ""}, {"name": ["one"]}])
def test_recalibration_requires_a_selector(service, payload):
    with pytest.raises(ValueError):
        service.memory_recalibrate(payload)
