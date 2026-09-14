from __future__ import annotations

import asyncio
import json
import threading
import types

import pytest

from inference_manager.backend import (
    BackendBusyError,
    BackendError,
    BackendManager,
    launch_key,
)
from inference_manager.backends.vllm import LAUNCH_KEY_ENV
from inference_manager.contracts import (
    OffloadMode,
    RequestNotification,
    Resources,
)
from inference_manager.runtime import read_json_object


class FakeChild:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return 0 if self.returncode is None else self.returncode


def pool_record(name: str, **args):
    return {
        "name": name,
        "backend": "vllm",
        "load_target": f"org/{name}",
        "args": args,
        "environment": {},
        "paths": {},
        "gpu_ids": (),
        "offload_modes": ("sleep-1",),
        "memory": {},
        "scheduling_policy": "fair",
        "served_names": (name,),
        "backend_options": {"sleep_level": 1},
    }


def pool_harness(tmp_path, monkeypatch, *, limit=1, threaded=False):
    launched = []
    stopped = []
    parked = []
    resumed = []
    children = []

    def ineligible(record, _level):
        return (
            "native KV offloading is incompatible with vLLM sleep/wake"
            if (record.get("args") or {}).get("kv-offloading-size")
            else None
        )

    backend = types.ModuleType("fake_vllm_backend")
    backend.NAME = "vllm"
    backend.DISPLAY_NAME = "Fake vLLM"
    backend.RESERVED_ARGS = frozenset()
    backend.SLEEP_LEVELS = frozenset({1, 2})
    backend.INTERNAL_ROUTES = frozenset({"/sleep", "/wake_up"})
    backend._SOURCE_DIGEST = "fake-plugin"
    backend.legacy_offload_modes = lambda level: (f"sleep-{level}",) if level else ()
    backend.offload_modes = lambda record, status: tuple(
        OffloadMode(
            f"sleep-{level}",
            Resources((("GPU-A", 1.0),), 4.0),
            Resources((("GPU-A", 8.0),)),
            ineligible(record, level),
        )
        for level in (1, 2)
    )
    backend.offload = lambda url, headers, record, mode: parked.append((url, mode))
    backend.resume_offload = lambda url, headers, record, mode: resumed.append(
        (url, mode)
    )
    backend.model_names = lambda url, headers, record: [record["name"]]

    def prepare_launch(record, *, parking_enabled):
        managed = {
            **record,
            "args": dict(record.get("args") or {}),
            "launch_env": dict(record.get("launch_env") or {}),
        }
        level = int(record.get("sleep_level", 0) or 0)
        if parking_enabled and level and ineligible(record, level) is None:
            managed["args"]["enable-sleep-mode"] = True
            managed["launch_env"]["VLLM_SERVER_DEV_MODE"] = "1"
        return managed

    backend.prepare_launch = prepare_launch
    manager = BackendManager(
        tmp_path,
        "http://127.0.0.1:8001",
        runtime_env={},
        parked_model_limit=limit,
    )

    def launch(config, _plugin):
        child = FakeChild(100 + len(children))
        children.append(child)
        launched.append(config)
        return child

    def stop(child):
        stopped.append(child.pid)
        child.returncode = 0

    class NoopThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def join(self):
            pass

    manager.backends["vllm"] = backend
    monkeypatch.setattr(
        manager, "_next_port_locked", lambda: 40000 + len(manager.residents)
    )
    monkeypatch.setattr("inference_manager.backend.host_available_gib", lambda: 100.0)
    monkeypatch.setattr("inference_manager.backend.launch_child", launch)
    monkeypatch.setattr("inference_manager.backend.stop_child", stop)
    monkeypatch.setattr(
        "inference_manager.backend.stream_child_logs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr("inference_manager.backend.gpu_memory_snapshot", dict)
    if threaded:
        monkeypatch.setattr(manager, "_watch_entry", lambda *_: None)
        monkeypatch.setattr("inference_manager.memory.MemoryCalibration._event", lambda *_: None)
    else:
        monkeypatch.setattr("inference_manager.backend.threading.Thread", NoopThread)
    return manager, launched, stopped, parked, resumed, children


def test_launch_uses_resolved_record_without_runtime_manifest(
    tmp_path, monkeypatch
) -> None:
    launched = []
    monkeypatch.setattr(
        "inference_manager.memory.MemoryCalibration._event", lambda *_args: None
    )

    class Child(FakeChild):
        def __init__(self):
            super().__init__(42)

    manager = BackendManager(tmp_path, "http://127.0.0.1:8001", runtime_env={})
    monkeypatch.setattr(
        "inference_manager.backend.launch_child",
        lambda config, _plugin: launched.append(config) or Child(),
    )
    monkeypatch.setattr(
        "inference_manager.backend.stream_child_logs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(manager, "_watch_entry", lambda *_args: None)
    monkeypatch.setattr(manager, "_next_port_locked", lambda: 40000)
    patches = [{"root": str(tmp_path), "paths": ["first/patch_first.py", "second/patch_second.py"]}]
    for filename in patches[0]["paths"]:
        (tmp_path / filename).parent.mkdir()
        (tmp_path / filename).write_text("value = 1\n", encoding="utf-8")

    launch_id = manager.start_instance(
        {
            "name": "example",
            "backend": "vllm",
            "load_target": "org/example",
            "args": {"max-model-len": 32768, "enable-chunked-prefill": True},
            "environment": {"INFERENCE_MANAGER_PATCHES": "spoofed", "OTHER": "1"},
            "backend_options": {"monkey_patches": patches},
        }
    )
    manager.select_instance(launch_id)

    assert launched[0]["load_target"] == "org/example"
    assert launched[0]["args"] == {
        "max-model-len": 32768,
        "enable-chunked-prefill": True,
    }
    launch_env = launched[0]["launch_env"]
    assert launch_env.items() >= {
        "OTHER": "1",
        "INFERENCE_MANAGER_PATCHES": json.dumps(patches),
        "VLLM_ENABLE_STARTUP_PLAN": "1",
        LAUNCH_KEY_ENV: launched[0]["launch_key"],
    }.items()
    assert launched[0]["launch_id"] == launch_id
    assert manager.launch_status()["args"] == {
        "max-model-len": 32768,
        "enable-chunked-prefill": True,
    }
    assert manager.launch_status()["launch_key"] == launched[0]["launch_key"]


def test_first_ready_memory_is_sampled_before_parking(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("warm"))
    manager.select_instance(instance)
    manager.backends["vllm"].model_names = lambda _url, _headers, record: [
        record["name"]
    ]
    entry = manager._active_entry
    assert manager.ready_instance(instance)
    window = manager.calibration.windows[entry.instance_id]
    assert window.states == ("startup", "idle")
    assert not window.repeat
    monkeypatch.setattr(manager.calibration, "telemetry", lambda *_: {})
    manager.calibration._sample(window)
    profile = manager.memory.get(entry.identity)
    assert set(profile["confirmed_states"]) == {"startup", "idle"}
    assert not manager.calibration.status(entry.instance_id)["complete"]
    manager.unload()
    assert entry.instance_id not in manager.calibration.windows


def test_learned_resources_feed_lifecycle_with_explicit_precedence(
    tmp_path, monkeypatch
):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance({**pool_record("warm"), "gpu_ids": ["GPU-A"]})
    entry = manager.residents[instance]
    assert manager.ready_instance(instance)
    assert dict(manager.offload_modes(instance)[0].retained.gpu_gib) == {"GPU-A": 1.0}
    for state, value in (("idle", 3.0), ("active", 9.0), ("offloaded:sleep-1", 2.0)):
        manager.memory.record(entry.identity, state, {"GPU-A": value})
        manager.memory.confirm(entry.identity, state)
    binding = manager.bind_request(instance)
    assert dict(entry.current.gpu_gib) == {"GPU-A": 9.0}
    manager.request_event(binding.request_id, "completed")
    assert dict(entry.current.gpu_gib) == {"GPU-A": 3.0}
    assert dict(manager.offload_modes(instance)[0].retained.gpu_gib) == {"GPU-A": 2.0}
    entry.configuration["memory"]["estimates"] = {"offloaded:sleep-1": {"GPU-A": None}}
    assert dict(manager.offload_modes(instance)[0].retained.gpu_gib) == {"GPU-A": None}


def test_switch_preserves_existing_native_kv_offload(tmp_path, monkeypatch) -> None:
    manager, _launched, _stopped, _parked, _resumed, _children = pool_harness(
        tmp_path, monkeypatch, limit=0
    )
    cleanups = []
    manager.backends["vllm"].after_stop = lambda record: cleanups.append(record)
    manager.start_instance(pool_record("offloaded", **{"kv-offloading-size": 16}))

    manager.start_instance(pool_record("next"))

    assert cleanups == []
    assert len(manager.residents) == 2


def test_legacy_native_kv_offload_is_cleaned_after_crash(tmp_path, monkeypatch) -> None:
    manager, _launched, _stopped, _parked, _resumed, _children = pool_harness(
        tmp_path, monkeypatch, limit=0
    )
    cleanups = []
    manager.backends["vllm"].after_stop = lambda record: cleanups.append(record)
    instance = manager.start_instance(pool_record("offloaded", **{"kv-offloading-size": 16}))

    manager._watch_entry(manager.residents[instance])

    assert len(cleanups) == 1


def test_failed_after_launch_hook_stops_child_and_runs_cleanup(
    tmp_path, monkeypatch
) -> None:
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    stopped = []
    cleaned = []
    plugin = types.SimpleNamespace(
        NAME="fake",
        _SOURCE_DIGEST="fake-plugin",
        after_launch=lambda *_args: (_ for _ in ()).throw(RuntimeError("hook failed")),
        after_stop=cleaned.append,
    )
    manager.backends["fake"] = plugin
    child = FakeChild(42)
    monkeypatch.setattr(
        "inference_manager.backend.stop_child",
        lambda item: (stopped.append(item.pid), setattr(item, "returncode", -15)),
    )
    monkeypatch.setattr("inference_manager.backend.launch_child", lambda *_args: child)
    monkeypatch.setattr(manager, "_next_port_locked", lambda: 40000)
    record = {"backend": "fake", "name": "model"}

    with pytest.raises(RuntimeError, match="hook failed"):
        manager.start_instance(record)

    assert stopped == [42]
    assert len(cleaned) == 1 and cleaned[0]["name"] == "model"
    assert next(iter(manager.residents.values())).state == "failed"


def test_after_stop_hook_failure_does_not_break_teardown(tmp_path) -> None:
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    manager.backends["fake"] = types.SimpleNamespace(
        after_stop=lambda _record: (_ for _ in ()).throw(RuntimeError("cleanup failed"))
    )

    manager._after_stop({"backend": "fake"})


def test_launch_key_tracks_effective_settings_environment_and_patch_code(
    tmp_path,
) -> None:
    config_dir = tmp_path / "config"
    patch_dir = config_dir / "monkey_patches"
    patch_dir.mkdir(parents=True)
    patch = patch_dir / "tuning.py"
    patch.write_text("value = 1\n", encoding="utf-8")
    runtime_env = {
        "INFERENCE_MANAGER_CONFIG_DIR": str(config_dir),
        "VLLM_ATTENTION_BACKEND": "FLASHINFER",
        "INFERENCE_MANAGER_PUBLIC_API_KEY": "ignored-secret",
    }
    record = {
        "name": "example",
        "backend": "vllm",
        "load_target": "org/example",
        "args": {"gpu-memory-utilization": 0.9},
        "launch_env": {"CUDA_LAUNCH_BLOCKING": "0"},
        "monkey_patches": [{"root": str(patch_dir), "paths": ["tuning.py"]}],
    }
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001", runtime_env=runtime_env)
    original = launch_key(manager._managed_record(record), manager.runtime_env)
    prepared = manager._managed_record(record)

    assert (
        launch_key({**prepared, "args": dict(prepared["args"])}, dict(runtime_env))
        == original
    )
    assert (
        launch_key({**prepared, "args": {"gpu-memory-utilization": 0.8}}, runtime_env)
        != original
    )
    assert (
        launch_key(
            {**prepared, "launch_env": {"CUDA_LAUNCH_BLOCKING": "1"}}, runtime_env
        )
        != original
    )
    changed_engine = BackendManager(
        tmp_path,
        "http://127.0.0.1:8001",
        runtime_env={**runtime_env, "VLLM_ATTENTION_BACKEND": "TRITON_ATTN"},
    )
    assert launch_key(changed_engine._managed_record(record), changed_engine.runtime_env) != original
    changed_secret = BackendManager(
        tmp_path,
        "http://127.0.0.1:8001",
        runtime_env={**runtime_env, "INFERENCE_MANAGER_PUBLIC_API_KEY": "changed"},
    )
    assert launch_key(changed_secret._managed_record(record), changed_secret.runtime_env) == original
    assert launch_key({**prepared, "sleep_level": 1}, runtime_env) != launch_key(
        {**prepared, "sleep_level": 2}, runtime_env
    )
    assert launch_key(
        {**prepared, "_backend_source_digest": "changed-plugin"}, runtime_env
    ) != launch_key(prepared, runtime_env)

    patch.write_text("value = 2\n", encoding="utf-8")
    assert launch_key(manager._managed_record(record), manager.runtime_env) != original


def test_is_ready_requires_matching_configuration_and_served_model(
    tmp_path, monkeypatch
):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    record = pool_record("example", **{"max-model-len": 32768})
    manager.select_instance(manager.start_instance(record))
    assert manager.is_ready(record)
    assert not manager.is_ready({**record, "args": {"max-model-len": 65536}})
    manager.backends["vllm"].model_names = lambda *_args: ["different"]
    assert not manager.is_ready(record)


def test_launch_ids_are_fresh(tmp_path) -> None:
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    managed = manager._managed_record(manager._record(pool_record("example")))

    first = manager._launch_config(managed, 8001)["launch_id"]
    second = manager._launch_config(managed, 8001)["launch_id"]

    assert first != second


def test_backend_auth_headers_are_used_for_readiness(tmp_path, monkeypatch) -> None:
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    manager.backend_api_key = "backend-secret"
    seen = {}
    manager.backends["vllm"].model_names = lambda url, headers, record: (
        seen.update(headers) or [record["name"]]
    )
    manager.select_instance(manager.start_instance(pool_record("example")))
    assert manager.status() == "ready"
    assert seen == {"Authorization": "Bearer backend-secret"}


def test_status_without_a_selected_resident_never_probes_a_public_gateway(
    tmp_path, monkeypatch
):
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    monkeypatch.setattr(
        "inference_manager.backend.requests.get",
        lambda *_args, **_kwargs: pytest.fail("status contacted a gateway"),
    )
    assert manager.status() == "unreachable"


def test_unload_stops_owned_child_and_clears_status(tmp_path, monkeypatch):
    manager, _, stopped, _, _, children = pool_harness(tmp_path, monkeypatch)
    manager.select_instance(manager.start_instance(pool_record("example")))
    manager.unload()
    assert stopped == [children[0].pid]
    assert manager.launch_status()["state"] == "unloaded"
    assert manager.launch_status()["load_target"] == ""


def test_explicit_offload_resume_preserves_pid_port_and_configuration(
    tmp_path, monkeypatch
):
    manager, launched, stopped, offloaded, resumed, children = pool_harness(
        tmp_path, monkeypatch
    )
    first_id = manager.start_instance(pool_record("first"))
    first = manager.residents[first_id]
    assert manager.ready_instance(first_id)
    first.status_path.write_text(
        json.dumps({**first.status, "memory_profile": {"weights_gib": 14.5}})
    )
    manager.offload_instance(first_id, "sleep-1")
    second_id = manager.start_instance(pool_record("second"))
    assert first.state == "offloaded"
    assert manager.residents[second_id].state == "starting"
    assert len({config["port"] for config in launched}) == 2
    assert all(int(config["port"]) not in {8001, 8002} for config in launched)
    assert launched[0]["args"]["enable-sleep-mode"] is True
    assert offloaded == [(first.url, "sleep-1")]
    assert (
        read_json_object(first.status_path)["memory_profile"]["weights_gib"] == 14.5
    )
    manager.resume_instance(first_id)
    manager.select_instance(first_id)
    assert stopped == []
    assert resumed == [(first.url, "sleep-1")]
    assert first.child is children[0]
    assert first.state == "idle"
    assert manager.backend_url() == first.url
    assert len(manager.residents) == 2


def test_legacy_pool_limit_does_not_evict_residents(tmp_path, monkeypatch):
    manager, _, stopped, offloaded, _, _ = pool_harness(tmp_path, monkeypatch)
    for name in ("first", "second", "third"):
        manager.start_instance(pool_record(name))
    assert stopped == offloaded == []
    assert len(manager.residents) == 3


def test_switching_backend_families_preserves_unselected_residents(
    tmp_path, monkeypatch
):
    manager, _, stopped, _, _, _ = pool_harness(tmp_path, monkeypatch)
    first = manager.start_instance(pool_record("first"))
    manager.backends["other"] = manager.backends["vllm"]
    second = manager.start_instance({**pool_record("second"), "backend": "other"})
    manager.select_instance(second)
    assert set(manager.residents) == {first, second}
    assert stopped == []
    manager.unload()
    assert list(manager.residents) == [first]
    assert manager.selected_instance_id is None
    assert manager.launch_status()["state"] == "unloaded"


def test_close_stops_all_residents_and_clears_global_status(tmp_path, monkeypatch):
    manager, _, stopped, _, _, children = pool_harness(tmp_path, monkeypatch)
    manager.start_instance(pool_record("first"))
    manager.start_instance(pool_record("second"))
    manager.close()
    assert stopped == [child.pid for child in children]
    assert manager.residents == {}
    assert manager.pool_status()["active"] is None
    assert manager.launch_status()["pid"] is None


def test_incompatible_mode_rejected_without_stopping_or_offloading(
    tmp_path, monkeypatch
):
    manager, launched, stopped, offloaded, _, _children = pool_harness(
        tmp_path, monkeypatch
    )
    instance = manager.start_instance(pool_record("incompatible", **{"kv-offloading-size": 16}))
    assert manager.ready_instance(instance)
    with pytest.raises(BackendError, match="native KV offloading"):
        manager.offload_instance(instance, "sleep-1")
    assert stopped == offloaded == []
    assert manager.residents[instance].state == "idle"
    assert "enable-sleep-mode" not in launched[0]["args"]


@pytest.mark.parametrize("available", [None, 3.0])
def test_insufficient_or_unknown_host_ram_rejects_mode(
    tmp_path, monkeypatch, available
):
    manager, _, stopped, offloaded, _, _ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("first"))
    assert manager.ready_instance(instance)
    monkeypatch.setattr("inference_manager.backend.host_available_gib", lambda: available)
    with pytest.raises(BackendError, match="host RAM"):
        manager.offload_instance(instance, "sleep-1")
    assert manager.residents[instance].state == "idle"
    assert stopped == offloaded == []


def test_unconfigured_offload_mode_is_not_executed(tmp_path, monkeypatch):
    manager, _, _, offloaded, _, _ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("first"))
    assert manager.ready_instance(instance)
    with pytest.raises(BackendError, match="not configured"):
        manager.offload_instance(instance, "sleep-2")
    assert offloaded == []


def test_intentional_exit_watcher_does_not_clobber_new_same_configuration(
    tmp_path, monkeypatch
):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    record = pool_record("same")
    old_id = manager.start_instance(record)
    old_entry = manager.residents[old_id]
    manager.stop_instance(old_id)
    new_id = manager.start_instance(record)
    manager.select_instance(new_id)
    manager._watch_entry(old_entry)
    assert manager.selected_instance_id == new_id
    assert manager.launch_status()["launch_id"] == new_id
    assert manager.residents[new_id].state == "starting"


def test_binding_survives_switch_submission_and_cancel_request(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    original = pool_record("first", nested={"value": [1]})
    first_id = manager.start_instance(original)
    assert manager.ready_instance(first_id)
    events = []
    manager.subscribe(events.append)
    binding = manager.bind_request(first_id, "request", kind="job")
    original["args"]["nested"]["value"].append(2)
    second_id = manager.start_instance(pool_record("second"))
    manager.select_instance(second_id)
    manager.request_event(binding.request_id, "submitted")
    manager.request_event(binding.request_id, "cancel_requested")
    assert binding.instance_id == first_id != second_id
    assert binding.configuration["args"]["nested"]["value"] == (1,)
    assert manager.pool_status()["residents"][0]["active_requests"] == 1
    for action in (
        lambda: manager.stop_instance(first_id),
        lambda: manager.offload_instance(first_id, "sleep-1"),
    ):
        with pytest.raises(BackendBusyError):
            action()
    manager.request_event(binding.request_id, "cancelled")
    assert manager.residents[first_id].state == "idle"
    assert [item.event for item in events if isinstance(item, RequestNotification)] == [
        "admitted",
        "submitted",
        "cancel_requested",
        "cancelled",
    ]
    manager.offload_instance(first_id, "sleep-1")


def test_native_jobs_block_stop_offload_even_without_request_binding(
    tmp_path, monkeypatch
):
    manager, _, stopped, offloaded, _, _ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("first"))
    assert manager.ready_instance(instance)
    manager.backends["vllm"].busy = lambda *_: True
    for action in (
        lambda: manager.stop_instance(instance),
        lambda: manager.offload_instance(instance, "sleep-1"),
    ):
        with pytest.raises(BackendBusyError, match="queued or running jobs"):
            action()
    assert stopped == offloaded == []


def test_observation_connections_do_not_own_work(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("first"))
    manager.ready_instance(instance)
    manager.bind_request(instance, kind="observation")
    assert manager.pool_status()["residents"][0]["active_requests"] == 0
    manager.offload_instance(instance, "sleep-1")
    assert manager.residents[instance].state == "offloaded"


def test_offload_failure_retains_allocation_and_failed_state(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    record = {
        **pool_record("first"),
        "gpu_ids": ["GPU-A"],
        "memory": {"estimates": {"idle": {"GPU-A": 9.0}}},
    }
    instance = manager.start_instance(record)
    manager.ready_instance(instance)
    events = []
    manager.subscribe(events.append)

    def fail(*_):
        assert manager.residents[instance].state == "offloading"
        assert manager.residents[instance].current.gpu_gib == (("GPU-A", 9.0),)
        raise RuntimeError("release not confirmed")

    manager.backends["vllm"].offload = fail
    with pytest.raises(BackendError, match="release not confirmed"):
        manager.offload_instance(instance, "sleep-1")
    assert manager.residents[instance].state == "failed"
    assert manager.residents[instance].current.gpu_gib == (("GPU-A", 9.0),)
    assert [(item.action, item.outcome) for item in events] == [
        ("offload", "started"),
        ("offload", "failed"),
    ]
    assert not manager.ready_instance(instance)
    manager.stop_instance(instance)
    assert instance not in manager.residents


def test_resume_failure_keeps_retained_allocation(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("first"))
    manager.ready_instance(instance)
    manager.offload_instance(instance, "sleep-1")
    manager.backends["vllm"].model_names = lambda *_: []
    with pytest.raises(BackendError, match="did not become ready"):
        manager.resume_instance(instance, timeout=0)
    snapshot = manager.residents[instance]
    assert snapshot.state == "failed"
    assert snapshot.offload_mode == "sleep-1"
    assert snapshot.current == Resources((("GPU-A", 1.0),), 4.0)


def test_stop_failure_retains_instance_until_confirmed(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    instance = manager.start_instance(pool_record("first"))
    monkeypatch.setattr("inference_manager.backend.stop_child", lambda *_: None)
    with pytest.raises(BackendError, match="did not stop"):
        manager.stop_instance(instance)
    assert manager.residents[instance].state == "failed"


def test_start_failure_is_visible_and_can_be_explicitly_cleared(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)

    def fail(*_):
        raise OSError("spawn failed")

    monkeypatch.setattr("inference_manager.backend.launch_child", fail)
    with pytest.raises(BackendError, match="spawn failed"):
        manager.start_instance(pool_record("first"))
    (instance,) = manager.residents
    assert manager.residents[instance].state == "failed"
    monkeypatch.setattr("inference_manager.backend.stop_child", lambda *_: None)
    manager.stop_instance(instance)
    assert not manager.residents


def test_async_lifecycle_uses_same_executor_off_event_loop(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch, threaded=True)
    calls = []
    main_thread = threading.get_ident()
    for name in (
        "start_instance",
        "ready_instance",
        "offload_instance",
        "resume_instance",
        "stop_instance",
    ):
        original = getattr(manager, name)

        def checked(*args, _method=original):
            assert threading.get_ident() != main_thread
            calls.append(_method.__name__)
            return _method(*args)

        monkeypatch.setattr(manager, name, checked)

    async def exercise():
        instance = await manager.start(pool_record("first"))
        assert instance in manager.residents
        assert await manager.ready(instance)
        await manager.offload(instance, "sleep-1")
        await manager.resume(instance)
        await manager.stop(instance)

    async def with_heartbeat():
        task = asyncio.create_task(exercise())
        for _ in range(1000):
            if task.done():
                return await task
            await asyncio.sleep(0.001)
        task.cancel()
        pytest.fail("lifecycle worker did not finish")

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(with_heartbeat())
    finally:
        loop.close()
    assert calls == [
        "start_instance",
        "ready_instance",
        "offload_instance",
        "resume_instance",
        "ready_instance",
        "stop_instance",
    ]
    assert not manager.residents


def test_private_port_allocator_asks_os_and_skips_owned_ports(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    manager.start_instance(pool_record("first"))
    ports = iter([40000, 49100])
    binds = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def bind(self, address):
            binds.append(address)

        def getsockname(self):
            return "127.0.0.1", next(ports)

    monkeypatch.setattr("inference_manager.backend.socket.socket", Socket)
    assert BackendManager._next_port_locked(manager) == 49100
    assert binds == [("127.0.0.1", 0)] * 2


def test_frozen_binding_configuration_can_launch_another_instance(
    tmp_path, monkeypatch
):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    first_id = manager.start_instance(pool_record("first", nested={"values": [1, 2]}))
    manager.ready_instance(first_id)
    binding = manager.bind_request(first_id)
    second_id = manager.start_instance(binding.configuration)
    assert second_id != first_id
    assert manager.residents[second_id].identity == binding.identity


def test_resolved_environment_stays_private_but_facade_metadata_survives(
    tmp_path, monkeypatch
):
    manager, launched, *_ = pool_harness(tmp_path, monkeypatch)
    configuration = {
        **pool_record("first"),
        "artifacts": {"source_model": "org/first", "variant": "custom"},
        "environment": {"PUBLIC_NATIVE_SETTING": "explicit", "PRIVATE_RUNTIME_TOKEN": "secret"},
    }
    instance = manager.start_instance(configuration)
    manager.select_instance(instance)
    assert launched[0]["launch_env"]["PRIVATE_RUNTIME_TOKEN"] == "secret"
    assert manager.active_record()["source_model"] == "org/first"
    assert manager.active_record()["variant"] == "custom"
    assert "launch_env" not in manager.active_record()
    assert "secret" not in json.dumps(manager.pool_status())
    assert "secret" not in json.dumps(manager.launch_status())
    assert "secret" not in json.dumps(manager.active_record())
    assert (
        manager.residents[instance].configuration["environment"][
            "PRIVATE_RUNTIME_TOKEN"
        ]
        == "secret"
    )


def test_pending_and_failed_offload_host_reservations_prevent_overcommit(
    tmp_path, monkeypatch
):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    first = manager.start_instance(pool_record("first"))
    second = manager.start_instance(pool_record("second"))
    manager.ready_instance(first)
    manager.ready_instance(second)
    monkeypatch.setattr("inference_manager.backend.host_available_gib", lambda: 6.0)

    def release(*_):
        assert manager.residents[first].reservation.host_gib == 4.0
        with pytest.raises(BackendError, match="host RAM"):
            manager.offload_instance(second, "sleep-1")
        raise RuntimeError("release uncertain")

    manager.backends["vllm"].offload = release
    with pytest.raises(BackendError, match="release uncertain"):
        manager.offload_instance(first, "sleep-1")
    assert manager.residents[first].reservation.host_gib == 4.0
    with pytest.raises(BackendError, match="host RAM"):
        manager.offload_instance(second, "sleep-1")
    manager.stop_instance(first)
    manager.backends["vllm"].offload = lambda *_: None
    manager.offload_instance(second, "sleep-1")
    assert manager.residents[second].reservation.host_gib == 0.0


def test_startup_hook_must_finish_before_readiness_or_admission(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)

    def starting(*_):
        (instance,) = manager.residents
        assert manager.residents[instance].child is not None
        assert manager.ready_instance(instance) is False
        with pytest.raises(BackendBusyError):
            manager.bind_request(instance)

    manager.backends["vllm"].after_launch = starting
    instance = manager.start_instance(pool_record("first"))
    assert manager.ready_instance(instance)


def test_offloading_blocks_readiness_and_request_binding(tmp_path, monkeypatch):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    first = manager.start_instance(pool_record("first"))
    manager.ready_instance(first)

    def offloading(*_):
        assert manager.ready_instance(first) is False
        with pytest.raises(BackendBusyError, match="offloading"):
            manager.bind_request(first)
        assert len(manager.residents) == 1

    manager.backends["vllm"].offload = offloading
    manager.offload_instance(first, "sleep-1")


def test_post_spawn_setup_failure_rolls_back_owned_child(tmp_path, monkeypatch):
    manager, _, stopped, _, _, children = pool_harness(tmp_path, monkeypatch)

    def fail(*_, **__):
        raise RuntimeError("log wiring failed")

    monkeypatch.setattr("inference_manager.backend.stream_child_logs", fail)
    with pytest.raises(BackendError, match="log wiring failed"):
        manager.start_instance(pool_record("first"))
    (instance,) = manager.residents
    assert stopped == [children[0].pid]
    assert manager.residents[instance].state == "failed"
    assert not manager.residents[instance].launching


def test_explicit_gpu_assignment_drives_private_and_public_telemetry(
    tmp_path, monkeypatch
):
    manager, *_ = pool_harness(tmp_path, monkeypatch)
    observed = []
    monkeypatch.setattr(
        "inference_manager.backend.selected_gpu_snapshot",
        lambda raw, env: observed.append(dict(env)) or {},
    )
    instance = manager.start_instance({
        **pool_record("first"),
        "gpu_ids": ("GPU-B",),
        "environment": {"CUDA_VISIBLE_DEVICES": "GPU-B", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    })
    manager.select_instance(instance)
    manager.gpu_memory_snapshot()
    assert all(env["CUDA_VISIBLE_DEVICES"] == "GPU-B" for env in observed)
    assert all(env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" for env in observed)
