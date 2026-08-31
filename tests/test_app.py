from __future__ import annotations

import types
import threading

import pytest

from llm_control.app import (
    ControlService,
    apply_load_overrides,
    resolve_huggingface_token,
)


def test_control_service_defaults_runtime_state_under_config(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".llm-control"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "LLM_CONTROL_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setenv("LLM_CONTROL_ROOT", str(root))
    monkeypatch.setattr("llm_control.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert service.registry.path == config_dir / "models.yaml"
    assert service.registry.state_path == config_dir / "state" / "control-state.json"
    assert service.backend.status_path() == config_dir / "state" / "backend-status.json"
    assert service.api_model_switching is False
    assert service.backend.runtime_env["VLLM_ENABLE_STARTUP_PLAN"] == "1"


def test_selected_env_overrides_process_environment_by_key_presence(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".llm-control"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "LLM_CONTROL_BACKEND_PORT=9001\n"
        "LLM_CONTROL_BACKEND_API_KEY=file-secret\n"
        "LLM_CONTROL_PUBLIC_API_KEY=\n",
        encoding="utf-8",
    )
    (config_dir / "models.yaml").write_text(
        "api_model_switching: true\nmodels: {}\n", encoding="utf-8"
    )
    monkeypatch.setenv("LLM_CONTROL_ROOT", str(root))
    monkeypatch.setenv("LLM_CONTROL_BACKEND_PORT", "9002")
    monkeypatch.setenv("LLM_CONTROL_BACKEND_API_KEY", "process-secret")
    monkeypatch.setenv("LLM_CONTROL_PUBLIC_API_KEY", "process-public")
    monkeypatch.setattr("llm_control.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert service.backend.backend_url() == "http://127.0.0.1:9001"
    assert service.backend_api_key == "file-secret"
    assert service.public_api_key == ""
    assert service.api_model_switching is True


def test_service_resolves_configured_tool_paths(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / ".llm-control"
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "LLM_CONTROL_BACKEND_API_KEY=secret\n"
        "LLM_CONTROL_COMPUTE_SANITIZER_BIN=tools/compute-sanitizer\n"
        "LLM_CONTROL_LOG_DIR=state/logs\n",
        encoding="utf-8",
    )
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setattr("llm_control.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert service.backend.runtime_env["LLM_CONTROL_COMPUTE_SANITIZER_BIN"] == str(
        (config_dir / "tools" / "compute-sanitizer").resolve()
    )
    assert service.backend.runtime_env["LLM_CONTROL_LOG_DIR"] == str(
        (config_dir / "state" / "logs").resolve()
    )


def test_service_refuses_missing_backend_key(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / ".llm-control"
    config_dir.mkdir()
    (config_dir / ".env").write_text("LLM_CONTROL_BACKEND_API_KEY=\n", encoding="utf-8")
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setenv("LLM_CONTROL_BACKEND_API_KEY", "process-secret")
    monkeypatch.setattr("llm_control.app.find_config_dir", lambda: config_dir)

    with pytest.raises(RuntimeError, match="BACKEND_API_KEY is required"):
        ControlService()


def test_selected_model_is_not_reported_loaded_when_backend_is_down(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".llm-control"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "LLM_CONTROL_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    (config_dir / "models.yaml").write_text(
        "models:\n  example:\n    backend: vllm\n    load_target: org/example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_CONTROL_ROOT", str(root))
    monkeypatch.setattr("llm_control.app.find_config_dir", lambda: config_dir)
    service = ControlService()
    service.registry.set_active("example")
    monkeypatch.setattr(service.backend, "launch_status", lambda: {"state": "stopping"})

    payload = service.current_model()

    assert payload["selected_model"] == "example"
    assert payload["loaded_model"] is None
    assert payload["active_model"] is None


def test_request_models_formats_registry_catalog() -> None:
    service = ControlService.__new__(ControlService)
    service.api_model_switching = True
    service.registry = types.SimpleNamespace(
        request_model_names=lambda: ["example", "example:fim"],
        current=lambda: (None, None),
    )

    assert service.request_models() == {
        "object": "list",
        "data": [
            {
                "id": "example",
                "object": "model",
                "created": 0,
                "owned_by": "llm-control",
            },
            {
                "id": "example:fim",
                "object": "model",
                "created": 0,
                "owned_by": "llm-control",
            },
        ],
    }


def test_ensure_request_model_keeps_healthy_active_model() -> None:
    service = ControlService.__new__(ControlService)
    record = {"name": "example"}
    service.mutation_lock = threading.Lock()
    service.registry = types.SimpleNamespace(current=lambda: ("example", record))
    service._loaded_model = lambda name, value: name if value is record else None
    service._load_model = lambda *_args: pytest.fail("active model was reloaded")

    service.ensure_request_model("example")


def test_ensure_request_model_loads_inactive_model() -> None:
    service = ControlService.__new__(ControlService)
    service.mutation_lock = threading.Lock()
    service.registry = types.SimpleNamespace(current=lambda: ("old", {}))
    service._loaded_model = lambda *_args: "old"
    loads = []
    service._load_model = lambda name, payload: loads.append((name, payload))

    service.ensure_request_model("new")

    assert loads == [("new", {"name": "new"})]


def test_service_start_selects_configured_default_model(tmp_path, monkeypatch) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".llm-control"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "LLM_CONTROL_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    (config_dir / "models.yaml").write_text(
        "default_model: example\n"
        "models:\n"
        "  example:\n"
        "    backend: vllm\n"
        "    load_target: org/example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_CONTROL_ROOT", str(root))
    monkeypatch.setattr("llm_control.app.find_config_dir", lambda: config_dir)
    service = ControlService()
    loads = []
    monkeypatch.setattr(
        service,
        "start_load_model",
        lambda payload: loads.append(payload) or {"id": "job"},
    )

    service.start()

    assert loads == [{"name": "example"}]
    assert service.registry.current()[0] == "example"


def test_load_override_forwards_args_to_selected_backend() -> None:
    llama = {"backend": "llama.cpp", "args": {"metrics": True}}
    vllm = {"backend": "vllm", "args": {"trust-remote-code": True}}

    apply_load_overrides(llama, {"extra_args": {"parallel": "1"}})
    apply_load_overrides(vllm, {"extra_args": {"max-num-seqs": "1"}})

    assert llama["args"] == {"metrics": True, "parallel": "1"}
    assert vllm["args"] == {"trust-remote-code": True, "max-num-seqs": "1"}


def test_cuda_debugging_is_a_temporary_load_override() -> None:
    record = {"backend": "vllm", "args": {}, "launch_env": {}}

    apply_load_overrides(record, {"debug_cuda": True})

    assert record["launch_env"]["VLLM_LOGGING_LEVEL"] == "DEBUG"
    assert "VLLM_TRACE_FUNCTION" not in record["launch_env"]
    assert record["launch_env"]["CUDA_LAUNCH_BLOCKING"] == "1"
    assert record["args"]["enable-logging-iteration-details"] is True


def test_cuda_sanitizer_is_temporary_and_nonblocking() -> None:
    record = {"backend": "vllm", "args": {}, "launch_env": {}}

    apply_load_overrides(
        record,
        {
            "sanitize_cuda": True,
            "sanitize_kernels": ["triton_red_fused", "cutlass"],
        },
    )

    assert record["launch_env"]["LLM_CONTROL_COMPUTE_SANITIZER"] == "1"
    assert record["launch_env"]["LLM_CONTROL_COMPUTE_SANITIZER_KERNELS"] == (
        '["triton_red_fused", "cutlass"]'
    )
    assert "CUDA_LAUNCH_BLOCKING" not in record["launch_env"]
    assert record["args"]["enable-logging-iteration-details"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {"sanitize_kernels": ["triton_red"]},
        {"sanitize_cuda": True, "sanitize_kernels": []},
        {"sanitize_cuda": True, "sanitize_kernels": [" "]},
        {"sanitize_cuda": True, "sanitize_kernels": ["bad,filter"]},
    ],
)
def test_cuda_sanitizer_rejects_invalid_filters(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="sanitize_kernel"):
        apply_load_overrides({"backend": "vllm", "args": {}}, payload)


def test_load_timeout_unloads_backend(tmp_path, monkeypatch) -> None:
    service = ControlService.__new__(ControlService)
    service.cache_root = tmp_path
    service.mutation_lock = threading.Lock()
    service.jobs_lock = threading.Lock()
    service.jobs = {"job": {"pre_load": None}}
    unloads = []
    service.backend = types.SimpleNamespace(
        is_ready=lambda _record: False,
        launch_status=lambda: {},
        launch=lambda _record: "launch-id",
        unload=lambda: unloads.append(True),
    )
    monkeypatch.setattr(
        "llm_control.app.cache_summary", lambda *_args: {"complete": True}
    )
    times = iter((0, 0, 0, 3601, 3601))
    monkeypatch.setattr("llm_control.app.time.time", lambda: next(times))

    service._run_load_job(
        "job", "example", {"name": "example", "load_target": "org/example"}
    )

    assert unloads == [True]
    assert service.jobs["job"]["status"] == "failed"


def test_load_job_reuses_identical_ready_backend(tmp_path, monkeypatch) -> None:
    service = ControlService.__new__(ControlService)
    service.cache_root = tmp_path
    service.mutation_lock = threading.Lock()
    service.jobs_lock = threading.Lock()
    service.jobs = {"job": {"pre_load": None}}
    active = []
    service.registry = types.SimpleNamespace(set_active=active.append)
    service.backend = types.SimpleNamespace(
        is_ready=lambda _record: True,
        model_names=lambda: ["example"],
        launch_status=lambda: {"state": "running"},
        launch=lambda _record: pytest.fail("ready backend was restarted"),
    )
    monkeypatch.setattr(
        "llm_control.app.cache_summary", lambda *_args: {"complete": True}
    )

    service._run_load_job(
        "job",
        "example",
        {"name": "example", "backend": "vllm", "load_target": "org/example"},
    )

    assert active == ["example"]
    assert service.jobs["job"]["status"] == "complete"
    assert service.jobs["job"]["reused"] is True


def test_load_snapshot_uses_shared_gpu_probe(monkeypatch) -> None:
    service = ControlService.__new__(ControlService)
    service.mutation_lock = threading.Lock()
    service.jobs_lock = threading.Lock()
    service.jobs = {}
    service.registry = types.SimpleNamespace(current=lambda: (None, None))
    service.backend = types.SimpleNamespace(status=lambda: {}, launch_status=lambda: {})
    service._record_with_overrides = lambda name, _payload: {
        "name": name,
        "backend": "vllm",
        "load_target": name,
        "args": {},
    }
    monkeypatch.setattr("llm_control.app.gpu_memory_snapshot", lambda: {"used_gib": 2})
    monkeypatch.setattr(
        "llm_control.app.threading.Thread",
        lambda **_kwargs: types.SimpleNamespace(start=lambda: None),
    )

    job = service.start_load_model({"name": "example"})

    assert service.jobs[job["id"]]["pre_load"]["gpu_memory"] == {"used_gib": 2}


def test_pull_job_does_not_rewrite_models_yaml(tmp_path, monkeypatch) -> None:
    models_path = tmp_path / "models.yaml"
    original = "models:\n  example:\n    backend: vllm\n    load_target: org/example\n"
    models_path.write_text(original, encoding="utf-8")
    service = ControlService.__new__(ControlService)
    record = {"name": "example", "backend": "vllm", "load_target": "org/example"}
    service.registry = types.SimpleNamespace(get_model=lambda _name: record)
    service.downloader = types.SimpleNamespace(download=lambda value: dict(value))
    service.cache_root = tmp_path / "cache"
    service.huggingface_token_source = "none"
    service.jobs_lock = threading.Lock()
    service.jobs = {"job": {}}
    monkeypatch.setattr(service, "_download_total_bytes", lambda _record: 0)
    monkeypatch.setattr(
        "llm_control.app.cache_summary",
        lambda *_args: {
            "exists": True,
            "complete": True,
            "incomplete_files": 0,
            "bytes": 1,
        },
    )

    service._run_pull_job("job", "example")

    assert service.jobs["job"]["status"] == "complete"
    assert models_path.read_text(encoding="utf-8") == original


def test_non_memory_backend_failure_does_not_suggest_lower_vram() -> None:
    message = ControlService._format_backend_failure(
        object(), "backend emitted an error", {"last_log": "documentation warning"}
    )

    assert "lower --vram-budget" not in message


def test_load_override_rejects_manager_plumbing() -> None:
    with pytest.raises(ValueError, match="manager-owned"):
        apply_load_overrides(
            {"backend": "vllm", "args": {}}, {"extra_args": {"port": 9999}}
        )


def test_resolve_huggingface_token_prefers_env_file(monkeypatch) -> None:
    env = {"HUGGING_FACE_HUB_TOKEN": "from_env_file", "HF_TOKEN": "fallback"}
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "from_process")
    monkeypatch.setenv("HF_TOKEN", "from_hf_token")
    assert resolve_huggingface_token(env) == "from_env_file"


def test_resolve_huggingface_token_uses_merged_process_env() -> None:
    env = {"HUGGING_FACE_HUB_TOKEN": "from_process"}
    assert resolve_huggingface_token(env) == "from_process"


def test_empty_selected_huggingface_token_disables_process_token(monkeypatch) -> None:
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "from_process")

    assert resolve_huggingface_token({"HUGGING_FACE_HUB_TOKEN": ""}) is False


def test_resolve_huggingface_token_falls_back_to_hf_token() -> None:
    env = {"HF_TOKEN": "fallback_token"}
    assert resolve_huggingface_token(env) == "fallback_token"


def test_absent_huggingface_token_uses_credential_store() -> None:
    assert resolve_huggingface_token({}) is None
