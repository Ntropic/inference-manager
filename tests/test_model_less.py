"""Service cache behavior through the unchanged management API."""

import threading
from types import SimpleNamespace

from inference_manager.app import ControlService
from inference_manager.registry import Registry


def test_service_pull_has_no_model_download_or_checkout_scan(tmp_path, monkeypatch):
    catalog = tmp_path / "models.yaml"
    catalog.write_text("models:\n  images:\n    backend: comfyui\n", encoding="utf-8")
    service = ControlService.__new__(ControlService)
    service.registry = Registry(catalog, tmp_path / "cache")
    service.cache_root = tmp_path / "cache"
    service.downloader = SimpleNamespace(token=None)
    service.jobs_lock = threading.Lock()
    service.jobs = {}
    service.inflight_jobs = {}
    service.huggingface_token_source = "none"

    def unexpected(*args, **kwargs):
        raise AssertionError("service pull must not access Hugging Face")

    monkeypatch.setattr("inference_manager.app.HfApi", unexpected)
    record = service.registry.get_model("images")
    assert service._cache_entries(record) == []
    service._ensure_cached(record)
    result = service.start_pull_model({"name": "images"})
    assert result["status"] == "complete"
    assert result["cache"]["bytes"] == 0
    assert result["cache"]["total_bytes"] == 0
    assert not service.cache_root.exists()


def test_benchmark_target_validation_uses_plugin_capabilities(tmp_path, monkeypatch):
    import pytest

    from inference_manager.cli import benchmark

    catalog = tmp_path / "models.yaml"
    catalog.write_text(
        "models:\n  target:\n    backend: custom\n    load_target: org/model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(benchmark, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(benchmark, "HF_CACHE_DIR", tmp_path / "cache")
    plugin = SimpleNamespace(RESERVED_ARGS=frozenset(), MODEL_REQUIRED=False)
    monkeypatch.setattr(
        "inference_manager.registry.load_backends", lambda: {"custom": plugin}
    )
    with pytest.raises(SystemExit, match="does not support OpenAI model benchmarks"):
        benchmark.load_benchmark_record("target")
    plugin.MODEL_REQUIRED = True
    plugin.OPENAI_API = False
    with pytest.raises(SystemExit, match="does not support OpenAI model benchmarks"):
        benchmark.load_benchmark_record("target")
    plugin.OPENAI_API = True
    assert benchmark.load_benchmark_record("target")["load_target"] == "org/model"


def test_eval_rejects_service_before_loading_or_running_harness(tmp_path, monkeypatch):
    import pytest

    from inference_manager.cli import benchmark

    (tmp_path / "models.yaml").write_text(
        "models:\n  images:\n    backend: comfyui\n", encoding="utf-8"
    )
    monkeypatch.setattr(benchmark, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(benchmark, "HF_CACHE_DIR", tmp_path / "cache")

    def unexpected(*args, **kwargs):
        raise AssertionError(
            "unsupported eval must not load a service or start a harness"
        )

    monkeypatch.setattr(benchmark, "load_benchmark_model", unexpected)
    monkeypatch.setattr(benchmark.subprocess, "run", unexpected)
    with pytest.raises(SystemExit, match="does not support OpenAI model benchmarks"):
        benchmark.run_eval_model(SimpleNamespace(), tmp_path / "python", "images")


def test_service_throughput_profile_is_rejected_before_load(tmp_path, monkeypatch):
    import pytest

    from inference_manager.cli import profile

    monkeypatch.setattr(
        profile, "configured_model_record", lambda model: {"backend": "comfyui"}
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported throughput profile must not load a service")

    monkeypatch.setattr(profile, "load_model", unexpected)
    args = SimpleNamespace(
        model="images", measure=["pp"], pp_tokens=[512], tg_tokens=[]
    )
    with pytest.raises(SystemExit, match="does not support token throughput profiling"):
        profile.run_case(args, "http://unused", {})


def test_native_profile_hook_allows_service_and_gpu_only_still_loads(
    tmp_path, monkeypatch
):
    from inference_manager.cli import profile

    result = {"runs_ok": 1}
    service = SimpleNamespace(
        MODEL_REQUIRED=False, OPENAI_API=False, profile_requests=lambda **kwargs: result
    )
    monkeypatch.setitem(profile.BACKENDS, "native-service", service)
    assert (
        profile.run_request_mode(
            "http://unused", "service", "native-service", "case", "pp", 1, 512, 0, None
        )
        is result
    )
    monkeypatch.setattr(
        profile, "configured_model_record", lambda model: {"backend": "comfyui"}
    )
    loaded = []
    monkeypatch.setattr(
        profile,
        "load_model",
        lambda *args: (
            loaded.append(args) or SimpleNamespace(returncode=1, stdout="failed")
        ),
    )
    args = SimpleNamespace(
        model="images", measure=["gpu-mem"], pp_tokens=[], tg_tokens=[], load_timeout=1
    )
    assert (
        profile.run_case(args, "http://unused", {})["status"] == "load_failed"
    )
    assert loaded
