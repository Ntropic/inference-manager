from __future__ import annotations

from .backend import BackendManager, launch_identity, parse_env


def test_runtime_env_explicit_kv_cache_memory_clears_gpu_budget(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    manager.write_runtime(
        {
            "name": "example",
            "load_target": "org/example",
            "dtype": "auto",
            "max_model_len": 32768,
            "gpu_memory_utilization": 0.8,
            "gpu_memory_budget_gb": 26,
            "kv_cache_memory_gb": 1.5,
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["VLLM_KV_CACHE_MEMORY_BYTES"] == str(int(1.5 * 1024**3))
    assert runtime["VLLM_GPU_MEMORY_UTILIZATION"] == ""
    assert runtime["VLLM_GPU_MEMORY_BUDGET_GB"] == ""


def test_runtime_env_encodes_extra_vllm_args(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")
    manager.write_runtime(
        {
            "name": "example",
            "load_target": "org/example",
            "dtype": "auto",
            "max_model_len": "auto",
            "vllm_args": {"hf-overrides": {"diffusion_sampler": "entropy_bound"}, "bool-flag": True},
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["VLLM_EXTRA_ARGS"] == (
        '{"hf-overrides": {"diffusion_sampler": "entropy_bound"}, "bool-flag": true}'
    )


def test_runtime_env_auto_max_model_len_is_not_passed_to_backend(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    manager.write_runtime(
        {
            "name": "example",
            "load_target": "org/example",
            "dtype": "auto",
            "max_model_len": "auto",
            "gpu_memory_utilization": 0.8,
        }
    )

    runtime = parse_env(runtime_path)
    assert runtime["VLLM_MAX_MODEL_LEN"] == "auto"
    assert runtime["VLLM_GPU_MEMORY_UTILIZATION"] == "0.8"


def test_unload_runtime_sets_sentinel_and_clears_load_target(tmp_path) -> None:
    env_path = tmp_path / ".env"
    runtime_path = tmp_path / ".env.vllm-runtime"
    env_path.write_text("", encoding="utf-8")
    runtime_path.write_text("VLLM_LOAD_TARGET=org/example\n", encoding="utf-8")
    manager = BackendManager(tmp_path, env_path, runtime_path, "http://127.0.0.1:8001")

    previous = manager.write_unload_runtime()

    runtime = parse_env(runtime_path)
    assert previous["VLLM_LOAD_TARGET"] == "org/example"
    assert runtime["VLLM_UNLOADED"] == "true"
    assert runtime["VLLM_LOAD_TARGET"] == ""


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
