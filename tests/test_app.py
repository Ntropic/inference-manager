from __future__ import annotations

import threading
import types

import pytest

from test_admission import service_harness


from inference_manager.app import (
    ControlService,
    _load_job_identity,
    _record_overrides,
    _refresh_record,
    apply_load_overrides,
    resolve_huggingface_token,
)


@pytest.fixture
def standalone_service(tmp_path, monkeypatch):
    admission = service_harness(tmp_path, monkeypatch)
    service = ControlService.__new__(ControlService)
    service.__dict__.update(vars(admission.service))
    service.admission = admission
    admission.service = service
    service.cache_root = tmp_path
    service.jobs_lock = threading.Lock()
    service.jobs, service.inflight_jobs = {}, {}
    service._record_with_overrides = lambda name, payload: {
        **service.request_record(name), "args": payload.get("args", {})
    }
    monkeypatch.setattr("inference_manager.app.model_cache_summary", lambda *_: {"complete": True})
    yield service
    service.close()


def test_sync_and_background_load_share_one_loop_and_resident(standalone_service):
    service = standalone_service
    payload = {"name": "text", "args": {"batch-size": 7}}
    first = service.load_model(payload)
    loop_thread = service.admission._loop_thread
    completed = threading.Event()
    update = service._update_job

    def updated(job_id, **fields):
        update(job_id, **fields)
        if fields.get("status") in {"complete", "failed"}:
            completed.set()

    service._update_job = updated
    job = service.start_load_model(payload)
    assert completed.wait(3)
    result = service.job_status(job["id"])
    assert result["status"] == "complete", result
    assert result["instance_id"] == first["instance_id"]
    assert result["reused"] is True
    assert service.backend.active_record()["args"] == payload["args"]
    assert service.admission._loop_thread is loop_thread
    service.close()
    assert not loop_thread.is_alive()
    assert not service.backend.residents


def test_standalone_close_waits_for_actual_work_completion(standalone_service):
    service = standalone_service
    service.load_model({"name": "text"})
    binding = service.admission.run_sync(service.admission.acquire("text"))
    closed = threading.Event()

    def close():
        service.close()
        closed.set()

    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert not closed.wait(0.05)
        service.admission.cancel_requested(binding)
        assert not closed.wait(0.05)
    finally:
        service.admission.complete(binding)
        thread.join(3)
    assert closed.is_set()
    assert not service.admission._loop_thread.is_alive()


def test_standalone_sync_bridge_refuses_to_block_its_own_loop(standalone_service):
    async def check():
        with pytest.raises(RuntimeError, match="await admission directly"):
            standalone_service.load_model({"name": "text"})

    standalone_service.admission.run_sync(check())


def test_control_service_defaults_runtime_state_under_config(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".inference-manager"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    (config_dir / "models.yaml").write_text(
        "parked_model_limit: 1\nmodels: {}\n", encoding="utf-8"
    )
    monkeypatch.setenv("INFERENCE_MANAGER_ROOT", str(root))
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert service.registry.path == config_dir / "models.yaml"
    assert service.registry.state_path == config_dir / "state" / "control-state.json"
    assert service.backend.status_path() == config_dir / "state" / "backend-status.json"
    assert service.api_model_switching is False
    assert service.backend.parked_model_limit == 1


def test_selected_env_overrides_process_environment_by_key_presence(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".inference-manager"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_PORT=9001\n"
        "INFERENCE_MANAGER_BACKEND_API_KEY=file-secret\n"
        "INFERENCE_MANAGER_PUBLIC_API_KEY=\n",
        encoding="utf-8",
    )
    (config_dir / "models.yaml").write_text(
        "api_model_switching: true\nmodels: {}\n", encoding="utf-8"
    )
    monkeypatch.setenv("INFERENCE_MANAGER_ROOT", str(root))
    monkeypatch.setenv("INFERENCE_MANAGER_BACKEND_PORT", "9002")
    monkeypatch.setenv("INFERENCE_MANAGER_BACKEND_API_KEY", "process-secret")
    monkeypatch.setenv("INFERENCE_MANAGER_PUBLIC_API_KEY", "process-public")
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert service.backend.backend_url() == "http://127.0.0.1:9001"
    assert service.backend_api_key == "file-secret"
    assert service.public_api_key == ""
    assert service.api_model_switching is True


def test_service_resolves_shared_paths_but_forwards_backend_tool_paths(
    tmp_path, monkeypatch
) -> None:
    config_dir = tmp_path / ".inference-manager"
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_API_KEY=secret\n"
        "INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN=tools/compute-sanitizer\n"
        "INFERENCE_MANAGER_LOG_DIR=state/logs\n",
        encoding="utf-8",
    )
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config_dir)

    service = ControlService()

    assert (
        service.backend.runtime_env["INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN"]
        == "tools/compute-sanitizer"
    )
    assert service.backend.runtime_env["INFERENCE_MANAGER_LOG_DIR"] == str(
        (config_dir / "state" / "logs").resolve()
    )


def test_service_refuses_missing_backend_key(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / ".inference-manager"
    config_dir.mkdir()
    (config_dir / ".env").write_text("INFERENCE_MANAGER_BACKEND_API_KEY=\n", encoding="utf-8")
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    monkeypatch.setenv("INFERENCE_MANAGER_BACKEND_API_KEY", "process-secret")
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config_dir)

    with pytest.raises(RuntimeError, match="BACKEND_API_KEY is required"):
        ControlService()


def test_selected_model_is_not_reported_loaded_when_backend_is_down(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".inference-manager"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    (config_dir / "models.yaml").write_text(
        "models:\n  example:\n    backend: vllm\n    load_target: org/example\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INFERENCE_MANAGER_ROOT", str(root))
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config_dir)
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
                "owned_by": "inference-manager",
            },
            {
                "id": "example:fim",
                "object": "model",
                "created": 0,
                "owned_by": "inference-manager",
            },
        ],
    }


def test_switching_disabled_hides_selected_but_unloaded_model() -> None:
    service = ControlService.__new__(ControlService)
    service.api_model_switching = False
    service.registry = types.SimpleNamespace(
        current=lambda: (
            "example",
            {"name": "example", "request_profiles": {"fim": {}}},
        )
    )
    service._loaded_model = lambda *_args: None

    assert service.request_models() == {"object": "list", "data": []}


def test_service_start_selects_configured_default_model(tmp_path, monkeypatch) -> None:
    root = tmp_path / "runtime"
    config_dir = tmp_path / ".inference-manager"
    root.mkdir()
    config_dir.mkdir()
    (config_dir / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_API_KEY=secret\n", encoding="utf-8"
    )
    (config_dir / "models.yaml").write_text(
        "default_model: example\n"
        "models:\n"
        "  example:\n"
        "    backend: vllm\n"
        "    load_target: org/example\n"
        "  selected:\n"
        "    backend: vllm\n"
        "    load_target: org/selected\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("INFERENCE_MANAGER_ROOT", str(root))
    monkeypatch.setattr("inference_manager.app.find_config_dir", lambda: config_dir)
    service = ControlService()
    loads = []
    monkeypatch.setattr(
        service,
        "start_load_model",
        lambda payload: loads.append(payload) or {"id": "job"},
    )

    service.start()

    assert loads == [{"name": "example"}]
    assert service.registry.current()[0] is None

    service.registry.set_active("selected")
    loads.clear()
    service.start()

    assert loads == [{"name": "example"}]


@pytest.mark.parametrize("autoload,default", [(False, "example"), (True, None)])
def test_service_start_without_autoload_or_default_stays_unloaded(autoload, default):
    service = ControlService.__new__(ControlService)
    service.autoload = autoload
    service.registry = types.SimpleNamespace(
        current=lambda: pytest.fail("startup must not restore a saved selection"),
        default=lambda: (default, {} if default else None),
    )
    unloads = []
    service.backend = types.SimpleNamespace(unload=lambda: unloads.append(True))
    service.start_load_model = lambda *_: pytest.fail("unexpected startup load")
    service.start()
    assert unloads == [True]


def test_load_override_forwards_args_to_selected_backend() -> None:
    llama = {"backend": "llama.cpp", "args": {"metrics": True}}
    vllm = {"backend": "vllm", "args": {"trust-remote-code": True}}

    apply_load_overrides(llama, {"extra_args": {"parallel": "1"}})
    apply_load_overrides(vllm, {"extra_args": {"max-num-seqs": "1"}})

    assert llama["args"] == {"metrics": True, "parallel": "1"}
    assert vllm["args"] == {"trust-remote-code": True, "max-num-seqs": "1"}


def test_nested_load_override_updates_final_resolved_backend_args() -> None:
    record = {
        "backend": "vllm",
        "args": {
            "speculative-config": {
                "method": "dflash",
                "model": "/models/draft",
                "linear_backend": "auto",
                "num_speculative_tokens": 8,
            }
        },
    }

    result = apply_load_overrides(
        record,
        {"extra_args": {"speculative-config.num_speculative_tokens": "12"}},
    )

    assert result["args"]["speculative-config"] == {
        "method": "dflash",
        "model": "/models/draft",
        "linear_backend": "auto",
        "num_speculative_tokens": 12,
    }


def test_active_temporary_record_is_used_for_readiness_and_requests() -> None:
    configured = {
        "name": "model",
        "selector": "model@draft",
        "args": {"speculative-config": {"num_speculative_tokens": 8}},
    }
    effective = {
        **configured,
        "args": {"speculative-config": {"num_speculative_tokens": 12}},
    }
    service = ControlService.__new__(ControlService)
    service.registry = types.SimpleNamespace(
        current=lambda: ("model@draft", configured),
        get_model=lambda _name: configured,
        resolve_configuration=lambda record: {
            "name": record["selector"], "args": record["args"], "environment": {},
        },
    )
    service.backend = types.SimpleNamespace(
        active_record=lambda: effective,
        is_ready=lambda configuration: configuration == {
            "name": "model@draft", "args": effective["args"], "environment": {},
        },
    )

    assert service._loaded_model("model@draft", configured) == "model@draft"
    assert service.request_record("model@draft") == effective


def test_cuda_debugging_is_a_temporary_load_override() -> None:
    record = {"backend": "vllm", "args": {}, "launch_env": {}}

    record = apply_load_overrides(record, {"debug_cuda": True})

    assert record["launch_env"]["VLLM_LOGGING_LEVEL"] == "DEBUG"
    assert "VLLM_TRACE_FUNCTION" not in record["launch_env"]
    assert record["launch_env"]["CUDA_LAUNCH_BLOCKING"] == "1"
    assert record["args"]["enable-logging-iteration-details"] is True


def test_cuda_sanitizer_is_temporary_and_nonblocking() -> None:
    record = {"backend": "vllm", "args": {}, "launch_env": {}}

    record = apply_load_overrides(
        record,
        {
            "sanitize_cuda": True,
            "sanitize_kernels": ["triton_red_fused", "cutlass"],
        },
    )

    assert record["launch_env"]["INFERENCE_MANAGER_COMPUTE_SANITIZER"] == "1"
    assert record["launch_env"]["INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS"] == (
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


def test_pull_on_load_preserves_temporary_overrides(tmp_path) -> None:
    service = ControlService.__new__(ControlService)
    service.cache_root = tmp_path
    service.pull_on_load = True
    service.jobs_lock = threading.Lock()
    service.download_locks = {}
    downloaded = []
    persisted = {
        "selector": "example@draft",
        "name": "example",
        "backend": "vllm",
        "load_target": "org/example",
        "args": {
            "gpu-memory-utilization": 0.9,
            "speculative-config": {"model": "org/draft"},
        },
        "launch_env": {},
    }
    refreshed = {
        **persisted,
        "load_target": "/cache/example",
        "args": {
            **persisted["args"],
            "speculative-config": {"model": "/cache/draft"},
        },
    }
    service.registry = types.SimpleNamespace(
        get_model=lambda _selector: refreshed if downloaded else persisted
    )
    service.downloader = types.SimpleNamespace(
        download=lambda item: downloaded.append(item)
    )
    service._missing_cache_entries = lambda _record: [("model", persisted)]
    record = {
        **persisted,
        "args": {**persisted["args"], "gpu-memory-utilization": 0.95},
        "launch_env": {"CUDA_LAUNCH_BLOCKING": "1"},
        "vision_device": "cpu",
    }

    service._ensure_cached(record)

    assert record["load_target"] == "/cache/example"
    assert record["args"]["speculative-config"]["model"] == "/cache/draft"
    assert record["args"]["gpu-memory-utilization"] == 0.95
    assert record["launch_env"] == {"CUDA_LAUNCH_BLOCKING": "1"}
    assert record["vision_device"] == "cpu"


def test_load_job_identity_includes_plugin_owned_overrides() -> None:
    record = {
        "name": "example",
        "selector": "example",
        "backend": "vllm",
        "source_model": "org/example",
        "load_target": "org/example",
        "args": {},
        "vision_device": None,
    }

    assert _load_job_identity(record) != _load_job_identity(
        {**record, "vision_device": "cpu"}
    )


def test_refresh_replaces_native_dict_flag_instead_of_deep_merging() -> None:
    persisted = {
        "args": {"speculative-config": {"method": "mtp", "num_speculative_tokens": 3}},
        "launch_env": {},
    }
    effective = {
        **persisted,
        "args": {"speculative-config": {"method": "dflash", "model": "/draft"}},
    }
    refreshed = {
        **persisted,
        "args": {"speculative-config": {"method": "mtp", "num_speculative_tokens": 4}},
    }
    record = {}

    _refresh_record(record, refreshed, _record_overrides(persisted, effective))

    assert record["args"]["speculative-config"] == {
        "method": "dflash",
        "model": "/draft",
    }


def test_shared_artifact_download_is_serialized_across_selectors(
    tmp_path, monkeypatch
) -> None:
    service = ControlService.__new__(ControlService)
    service.cache_root = tmp_path
    service.pull_on_load = True
    service.jobs_lock = threading.Lock()
    service.download_locks = {}
    complete = threading.Event()
    calls = []
    service.downloader = types.SimpleNamespace(
        download=lambda _record: (calls.append(True), complete.set())
    )
    service.registry = types.SimpleNamespace(
        get_model=lambda selector: {
            "name": selector,
            "selector": selector,
            "backend": "vllm",
            "source_model": "org/shared",
            "load_target": "/cache/shared" if complete.is_set() else "org/shared",
            "args": {},
            "launch_env": {},
        }
    )
    monkeypatch.setattr(
        "inference_manager.app.cache_summary",
        lambda *_args: {"complete": complete.is_set()},
    )
    barrier = threading.Barrier(2)
    records = [
        {
            "name": selector,
            "selector": selector,
            "backend": "vllm",
            "source_model": "org/shared",
            "load_target": "org/shared",
            "args": {},
            "launch_env": {},
        }
        for selector in ("one", "two")
    ]

    workers = [
        threading.Thread(
            target=lambda record=record: (
                barrier.wait(),
                service._ensure_cached(record),
            )
        )
        for record in records
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert calls == [True]
    assert {record["load_target"] for record in records} == {"/cache/shared"}


def test_load_snapshot_uses_shared_gpu_probe(monkeypatch) -> None:
    service = ControlService.__new__(ControlService)
    service.jobs_lock = threading.Lock()
    service.jobs = {}
    service.inflight_jobs = {}
    service.registry = types.SimpleNamespace(current=lambda: (None, None))
    service.backend = types.SimpleNamespace(status=lambda: {}, launch_status=lambda: {})
    service._record_with_overrides = lambda name, _payload: {
        "name": name,
        "backend": "vllm",
        "load_target": name,
        "args": {},
    }
    monkeypatch.setattr("inference_manager.app.gpu_memory_snapshot", lambda: {"used_gib": 2})
    monkeypatch.setattr(
        "inference_manager.app.threading.Thread",
        lambda **_kwargs: types.SimpleNamespace(start=lambda: None),
    )

    job = service.start_load_model({"name": "example"})

    assert service.jobs[job["id"]]["pre_load"]["gpu_memory"] == {"used_gib": 2}


def test_simultaneous_pulls_join_one_job(tmp_path, monkeypatch) -> None:
    service = ControlService.__new__(ControlService)
    record = {
        "name": "example",
        "selector": "example",
        "backend": "vllm",
        "load_target": "org/example",
    }
    service.registry = types.SimpleNamespace(get_model=lambda _name: record)
    service.cache_root = tmp_path
    service.huggingface_token_source = "none"
    service.jobs_lock = threading.Lock()
    service.jobs = {}
    service.inflight_jobs = {}
    service._missing_cache_entries = lambda _record: [("model", record)]
    barrier = threading.Barrier(2)
    service._download_total_bytes = lambda _record: barrier.wait() or 0
    started = threading.Event()
    service._run_pull_job = lambda *_args: started.set()
    monkeypatch.setattr(
        "inference_manager.app.cache_summary",
        lambda *_args: {"complete": False},
    )
    results = []

    callers = [
        threading.Thread(
            target=lambda: results.append(service.start_pull_model({"name": "example"}))
        )
        for _ in range(2)
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()

    assert len({job["id"] for job in results}) == 1
    assert started.wait(1)


def test_download_size_counts_shared_artifact_once(monkeypatch) -> None:
    service = ControlService.__new__(ControlService)
    service.downloader = types.SimpleNamespace(token="")
    calls = []

    class Api:
        def __init__(self, **_kwargs):
            pass

        def model_info(self, repo_id, **_kwargs):
            calls.append(repo_id)
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(size=7)])

    monkeypatch.setattr("inference_manager.app.HfApi", Api)
    record = {
        "load_target": "org/shared",
        "dependencies": {
            "same": {"load_target": "org/shared"},
            "other": {"load_target": "org/other"},
        },
    }

    assert service._download_total_bytes(record) == 14
    assert calls == ["org/shared", "org/other"]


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
        "inference_manager.app.cache_summary",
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


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"names": "model"},
        {"names": [None]},
        {"reserve_gib": -1},
        {"reserve_gib": float("nan")},
        {"reserve_gib": float("inf")},
        {"reserve_gib": True},
    ],
)
def test_memory_report_rejects_invalid_budgets(payload):
    service = ControlService.__new__(ControlService)
    with pytest.raises(ValueError):
        service.memory_report(payload)
