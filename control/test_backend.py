from __future__ import annotations

from .backend import BackendManager, launch_identity, parse_env


def test_runtime_env_contains_only_native_runtime_configuration(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    manager.write_runtime({
        "name": "example", "backend": "vllm", "load_target": "org/example",
        "args": {"max-model-len": 32768, "gpu-memory-utilization": 0.8},
        "launch_env": {"VLLM_USE_V1": "1"},
    })

    runtime = parse_env(runtime_path)
    assert runtime["MODEL_BACKEND"] == "vllm"
    assert runtime["MODEL_LOAD_TARGET"] == "org/example"
    assert runtime["MODEL_ARGS"] == '{"max-model-len": 32768, "gpu-memory-utilization": 0.8}'
    assert runtime["MODEL_LAUNCH_ENV"] == '{"VLLM_USE_V1": "1"}'


def test_runtime_env_encodes_vllm_args(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")
    manager.write_runtime(
        {
            "name": "example",
            "load_target": "org/example",
            "backend": "vllm",
            "args": {"hf-overrides": {"diffusion_sampler": "entropy_bound"}, "bool-flag": True},
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["MODEL_ARGS"] == (
        '{"hf-overrides": {"diffusion_sampler": "entropy_bound"}, "bool-flag": true}'
    )


def test_runtime_env_encodes_llama_args(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")
    manager.write_runtime(
        {
            "name": "example",
            "backend": "llama.cpp",
            "load_target": "/models/example.gguf",
            "args": {"kv-unified": True, "no-kv-offload": True},
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["MODEL_ARGS"] == '{"kv-unified": true, "no-kv-offload": true}'


def test_runtime_env_preserves_native_boolean_values(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    manager.write_runtime(
        {
            "name": "example",
            "backend": "vllm",
            "load_target": "org/example",
            "args": {"enable-chunked-prefill": True, "async-scheduling": False},
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["MODEL_ARGS"] == '{"enable-chunked-prefill": true, "async-scheduling": false}'


def test_runtime_env_writes_fresh_launch_id(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")
    record = {"name": "example", "backend": "vllm", "load_target": "org/example", "args": {}}

    manager.write_runtime(record)
    first = parse_env(runtime_path)["MODEL_LAUNCH_ID"]
    manager.write_runtime(record)
    second = parse_env(runtime_path)["MODEL_LAUNCH_ID"]

    assert first
    assert second != first


def test_runtime_env_does_not_translate_native_values(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    manager.write_runtime(
        {
            "name": "example",
            "backend": "vllm",
            "load_target": "org/example",
            "args": {"max-model-len": "auto", "gpu-memory-utilization": 0.8},
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["MODEL_ARGS"] == '{"max-model-len": "auto", "gpu-memory-utilization": 0.8}'


def test_unload_runtime_sets_sentinel_and_clears_load_target(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    runtime_path.write_text("MODEL_LOAD_TARGET=org/example\n", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    previous = manager.write_unload_runtime()

    runtime = parse_env(runtime_path)
    assert previous["MODEL_LOAD_TARGET"] == "org/example"
    assert runtime["MODEL_UNLOADED"] == "true"
    assert runtime["MODEL_LOAD_TARGET"] == ""
    assert manager.launch_status()["state"] == "unloaded"
    assert manager.launch_status()["load_target"] == ""


def test_restart_restarts_runtime_service(tmp_path, monkeypatch) -> None:
    calls = []

    monkeypatch.setattr("control.backend.subprocess.run", lambda *args, **kwargs: calls.append((args, kwargs)))

    manager = BackendManager(tmp_path, tmp_path / ".env", tmp_path / ".env.vllm-runtime", "http://127.0.0.1:8001")
    manager.restart()

    assert calls == [
        (
            (["systemctl", "--user", "restart", "vllm-runtime.service"],),
            {"check": True, "timeout": 30},
        )
    ]


def test_unloaded_launch_status_has_no_identity() -> None:
    assert launch_identity(
        {
            "state": "unloaded",
            "pid": None,
            "started_at": 123.0,
        }
    ) is None


def test_wait_ready_ignores_same_load_target_from_previous_backend(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")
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
        "control.backend.requests.get",
        lambda *args, **kwargs: requests_seen.append((args, kwargs)) or Response(),
    )
    monkeypatch.setattr("control.backend.time.sleep", lambda _: None)

    manager.wait_ready(
        ["example"],
        previous_launch_status=old_status,
        expected_load_target="org/example",
    )

    assert len(requests_seen) == 1


def test_wait_ready_ignores_stale_failed_status_for_same_load_target(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")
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
        "control.backend.requests.get",
        lambda *args, **kwargs: requests_seen.append((args, kwargs)) or Response(),
    )
    monkeypatch.setattr("control.backend.time.sleep", lambda _: None)

    manager.wait_ready(
        ["example"],
        expected_load_target="org/example",
        expected_launch_id="new",
    )

    assert len(requests_seen) == 1
