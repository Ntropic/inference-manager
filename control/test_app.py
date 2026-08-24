from __future__ import annotations

import sys
import types
import os
import threading

import pytest

sys.modules.setdefault(
    "huggingface_hub",
    types.SimpleNamespace(
        HfApi=object,
        hf_hub_download=lambda *args, **kwargs: None,
        snapshot_download=lambda *args, **kwargs: None,
    ),
)

from .app import ControlService, apply_load_overrides, resolve_huggingface_token


def test_control_service_keeps_config_separate_from_runtime_state(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".config"
    root.mkdir()
    config_dir.mkdir()
    (root / ".env").write_text("", encoding="utf-8")
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setenv("CONTROL_ROOT", str(root))
    monkeypatch.setattr("control.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert service.registry.path == config_dir / "models.yaml"
    assert service.registry.state_path == root / "run" / "control-state.json"


def test_selected_model_is_not_reported_loaded_when_backend_is_down(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".config"
    root.mkdir()
    config_dir.mkdir()
    (root / ".env").write_text("", encoding="utf-8")
    (config_dir / "models.yaml").write_text(
        "models:\n  example:\n    backend: vllm\n    load_target: org/example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CONTROL_ROOT", str(root))
    monkeypatch.setattr("control.app.find_config_dir", lambda: config_dir)
    service = ControlService()
    service.registry.set_active("example")
    monkeypatch.setattr(service.backend, "launch_status", lambda: {"state": "stopping"})

    payload = service.current_model()

    assert payload["selected_model"] == "example"
    assert payload["loaded_model"] is None
    assert payload["active_model"] is None


def test_service_start_selects_configured_default_model(tmp_path, monkeypatch) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".config"
    root.mkdir()
    config_dir.mkdir()
    (root / ".env").write_text("", encoding="utf-8")
    (config_dir / "models.yaml").write_text(
        "default_model: example\n"
        "models:\n"
        "  example:\n"
        "    backend: vllm\n"
        "    load_target: org/example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CONTROL_ROOT", str(root))
    monkeypatch.setattr("control.app.find_config_dir", lambda: config_dir)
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

    apply_load_overrides(record, {
        "sanitize_cuda": True,
        "sanitize_kernels": ["triton_red_fused", "cutlass"],
    })

    assert record["launch_env"]["VLLM_CONTROL_COMPUTE_SANITIZER"] == "1"
    assert record["launch_env"]["VLLM_CONTROL_COMPUTE_SANITIZER_KERNELS"] == (
        '["triton_red_fused", "cutlass"]'
    )
    assert "CUDA_LAUNCH_BLOCKING" not in record["launch_env"]
    assert record["args"]["enable-logging-iteration-details"] is True


@pytest.mark.parametrize("payload", [
    {"sanitize_kernels": ["triton_red"]},
    {"sanitize_cuda": True, "sanitize_kernels": []},
    {"sanitize_cuda": True, "sanitize_kernels": [" "]},
    {"sanitize_cuda": True, "sanitize_kernels": ["bad,filter"]},
])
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
        launch_status=lambda: {},
        launch=lambda _record: "launch-id",
        unload=lambda: unloads.append(True),
    )
    monkeypatch.setattr("control.app.cache_summary", lambda *_args: {})
    times = iter((0, 0, 0, 3601, 3601))
    monkeypatch.setattr("control.app.time.time", lambda: next(times))

    service._run_load_job("job", "example", {"name": "example", "load_target": "org/example"})

    assert unloads == [True]
    assert service.jobs["job"]["status"] == "failed"


def test_non_memory_backend_failure_does_not_suggest_lower_vram() -> None:
    message = ControlService._format_backend_failure(
        object(), "backend emitted an error", {"last_log": "documentation warning"}
    )

    assert "lower --vram-budget" not in message


def test_load_override_rejects_manager_plumbing() -> None:
    with pytest.raises(ValueError, match="manager-owned"):
        apply_load_overrides({"backend": "vllm", "args": {}}, {"extra_args": {"port": 9999}})


def test_resolve_huggingface_token_prefers_env_file(monkeypatch) -> None:
    env = {"HUGGING_FACE_HUB_TOKEN": "from_env_file", "HF_TOKEN": "fallback"}
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "from_process")
    monkeypatch.setenv("HF_TOKEN", "from_hf_token")
    assert resolve_huggingface_token(env) == "from_env_file"


def test_resolve_huggingface_token_falls_back_to_process_env(monkeypatch) -> None:
    env = {}
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "from_process")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert resolve_huggingface_token(env) == "from_process"


def test_resolve_huggingface_token_falls_back_to_hf_token(monkeypatch) -> None:
    env = {}
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "legacy_token")
    assert resolve_huggingface_token(env) == "legacy_token"
