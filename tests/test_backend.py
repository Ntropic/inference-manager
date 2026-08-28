from __future__ import annotations

import json

from llm_control.backend import BackendManager, launch_identity


def test_launch_uses_resolved_record_without_runtime_manifest(tmp_path, monkeypatch) -> None:
    launched = []

    class Child:
        pid = 42

    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    monkeypatch.setattr("llm_control.backend.prepare_gpu_for_launch", lambda *_args: {})
    monkeypatch.setattr(
        "llm_control.backend.launch_child",
        lambda config, _env: launched.append(config) or Child(),
    )
    monkeypatch.setattr("llm_control.backend.stream_child_logs", lambda *_args: None)
    monkeypatch.setattr(manager, "_watch_child", lambda *_args: None)

    launch_id = manager.launch(
        {
            "name": "example",
            "backend": "vllm",
            "load_target": "org/example",
            "args": {"max-model-len": 32768, "enable-chunked-prefill": True},
            "launch_env": {"LLM_CONTROL_PATCHES": "spoofed", "OTHER": "1"},
            "vllm_patches": ["first", "second"],
        }
    )

    assert launched[0]["load_target"] == "org/example"
    assert json.loads(launched[0]["args"]) == {
        "max-model-len": 32768,
        "enable-chunked-prefill": True,
    }
    assert json.loads(launched[0]["launch_env"]) == {
        "OTHER": "1",
        "LLM_CONTROL_PATCHES": '["first", "second"]',
    }
    assert launched[0]["launch_id"] == launch_id
    assert manager.launch_status()["args"] == {
        "max-model-len": 32768,
        "enable-chunked-prefill": True,
    }


def test_launch_ids_are_fresh(tmp_path) -> None:
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    record = {"name": "example", "backend": "vllm", "load_target": "org/example"}

    first = manager._launch_config(record)["launch_id"]
    second = manager._launch_config(record)["launch_id"]

    assert first != second


def test_backend_auth_headers_are_used_for_readiness(tmp_path, monkeypatch) -> None:
    manager = BackendManager(
        tmp_path,
        "http://127.0.0.1:8001",
        backend_api_key="backend-secret",
    )
    seen = {}

    class Response:
        def raise_for_status(self) -> None:
            pass

    def get(_url, **kwargs):
        seen.update(kwargs["headers"])
        return Response()

    monkeypatch.setattr("llm_control.backend.requests.get", get)

    assert manager.status() == "ready"
    assert seen == {"Authorization": "Bearer backend-secret"}


def test_unload_stops_owned_child_and_clears_status(tmp_path, monkeypatch) -> None:
    child = object()
    stopped = []
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    manager._child = child
    monkeypatch.setattr("llm_control.backend.stop_child", stopped.append)
    monkeypatch.setattr("llm_control.backend.cleanup_stale_vllm_processes", lambda: [])

    manager.unload()

    assert stopped == [child]
    assert manager.launch_status()["state"] == "unloaded"
    assert manager.launch_status()["load_target"] == ""


def test_unloaded_launch_status_has_no_identity() -> None:
    assert launch_identity(
        {
            "state": "unloaded",
            "pid": None,
            "started_at": 123.0,
        }
    ) is None


def test_wait_ready_ignores_same_load_target_from_previous_backend(tmp_path, monkeypatch) -> None:
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    old_status = {
        "pid": 100,
        "started_at": 1.0,
        "load_target": "org/example",
    }
    statuses = iter(
        [
            old_status,
            {
                "pid": 200,
                "started_at": 2.0,
                "load_target": "org/example",
            },
        ]
    )
    requests_seen = []

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"data": [{"id": "example"}]}

    monkeypatch.setattr(manager, "launch_status", lambda: next(statuses))
    monkeypatch.setattr(
        "llm_control.backend.requests.get",
        lambda *args, **kwargs: requests_seen.append((args, kwargs)) or Response(),
    )
    monkeypatch.setattr("llm_control.backend.time.sleep", lambda _: None)

    manager.wait_ready(
        ["example"],
        previous_launch_status=old_status,
        expected_load_target="org/example",
    )

    assert len(requests_seen) == 1


def test_wait_ready_ignores_stale_failed_status_for_same_load_target(tmp_path, monkeypatch) -> None:
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001")
    statuses = iter(
        [
            {"state": "failed", "load_target": "org/example", "launch_id": "old"},
            {"state": "running", "load_target": "org/example", "launch_id": "new"},
        ]
    )
    requests_seen = []

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"data": [{"id": "example"}]}

    monkeypatch.setattr(manager, "launch_status", lambda: next(statuses))
    monkeypatch.setattr(
        "llm_control.backend.requests.get",
        lambda *args, **kwargs: requests_seen.append((args, kwargs)) or Response(),
    )
    monkeypatch.setattr("llm_control.backend.time.sleep", lambda _: None)

    manager.wait_ready(
        ["example"],
        expected_load_target="org/example",
        expected_launch_id="new",
    )

    assert len(requests_seen) == 1
