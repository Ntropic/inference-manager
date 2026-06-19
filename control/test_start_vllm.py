from __future__ import annotations

import json

from .start_vllm import (
    build_args,
    child_env_for_vllm,
    cleanup_stale_vllm_processes,
    error_excerpt_from_lines,
    fatal_error_from_log,
    merge_status,
    parse_memory_line,
    resolve_load_target,
    stage_from_log,
)


def runtime_config(**overrides: str) -> dict[str, str]:
    config = {
        "unloaded": "",
        "load_target": "org/model",
        "dtype": "auto",
        "max_model_len": "32768",
        "max_num_seqs": "",
        "max_num_batched_tokens": "",
        "gpu_memory_utilization": "0.8",
        "gpu_memory_budget_gb": "",
        "kv_cache_memory_bytes": "",
        "port": "8001",
        "tokenizer": "",
        "served_names": "",
        "quantization": "",
        "kv_cache_dtype": "",
        "kv_cache_layout": "",
        "attention_backend": "",
        "moe_backend": "",
        "enable_prefix_caching": "",
        "enable_chunked_prefill": "",
        "async_scheduling": "",
        "enable_expert_parallel": "",
        "enforce_eager": "",
        "reasoning_parser": "",
        "tool_call_parser": "",
        "speculative_config": "",
        "vllm_args": "",
        "trust_remote_code": "",
    }
    config.update(overrides)
    return config


def test_parse_memory_profile_line() -> None:
    payload = parse_memory_line(
        "Memory profiling takes 1.23 seconds. Total non KV cache memory: "
        "6.50GiB; torch peak memory increase: 1.25GiB; non-torch forward "
        "increase memory: 0.75GiB; weights memory: 4.50GiB."
    )

    assert payload["non_kv_cache_gib"] == 6.5
    assert payload["torch_peak_gib"] == 1.25
    assert payload["non_torch_gib"] == 0.75
    assert payload["weights_gib"] == 4.5


def test_child_env_strips_supervisor_vllm_names(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_STATUS_FILE", "/tmp/status.json")
    monkeypatch.setenv("VLLM_RUNTIME_ENV_FILE", "/tmp/runtime.env")
    monkeypatch.setenv("VLLM_SRC_DIR", "/src")
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    monkeypatch.setenv("VLLM_USE_V1", "1")

    env = child_env_for_vllm()

    assert "VLLM_STATUS_FILE" not in env
    assert "VLLM_RUNTIME_ENV_FILE" not in env
    assert "VLLM_SRC_DIR" not in env
    assert "VLLM_ATTENTION_BACKEND" not in env
    assert env["VLLM_USE_V1"] == "1"


def test_parse_cuda_graph_line() -> None:
    payload = parse_memory_line("Graph capturing finished in 12 secs, took 2.25 GiB")

    assert payload["cuda_graph_seconds"] == 12
    assert payload["cuda_graph_gib"] == 2.25


def test_parse_available_kv_line() -> None:
    payload = parse_memory_line("Available KV cache memory: 10.75 GiB")

    assert payload["available_kv_cache_gib"] == 10.75


def test_parse_needed_kv_line() -> None:
    payload = parse_memory_line(
        "ValueError: To serve at least one request with the models's max seq len (32768), "
        "(1.29 GiB KV cache is needed, which is larger than the available KV cache memory "
        "(0.66 GiB). Based on the available memory, the estimated maximum model length is 10976."
    )

    assert payload["needed_kv_cache_gib"] == 1.29
    assert payload["available_kv_cache_gib"] == 0.66
    assert payload["allocated_kv_cache_gib"] == 0.66
    assert payload["estimated_max_model_len"] == 10976


def test_parse_cuda_oom_line() -> None:
    payload = parse_memory_line(
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 800.00 MiB. "
        "GPU 0 has a total capacity of 31.37 GiB of which 641.81 MiB is free. "
        "Including non-PyTorch memory, this process has 29.82 GiB memory in use. "
        "Of the allocated memory 28.26 GiB is allocated by PyTorch, and 908.52 MiB "
        "is reserved by PyTorch but unallocated."
    )

    assert round(payload["failed_allocation_gib"], 2) == 0.78
    assert round(payload["free_at_oom_gib"], 2) == 0.63
    assert payload["process_memory_at_oom_gib"] == 29.82
    assert payload["pytorch_allocated_gib"] == 28.26
    assert round(payload["pytorch_reserved_gib"], 2) == 0.89


def test_parse_kv_padding_warning() -> None:
    payload = parse_memory_line("Add 3 padding layers, may waste at most 6.25% KV cache memory")

    assert payload["kv_cache_padding_layers"] == 3
    assert payload["kv_cache_padding_waste_percent"] == 6.25


def test_cleanup_stale_vllm_processes_kills_orphan_engine_core(monkeypatch) -> None:
    cmdlines = {
        101: "python\x00-m\x00vllm\x00serve\x00org/model",
        102: "VLLM::EngineCore",
        103: "pgrep\x00-f\x00vllm serve|VLLM::EngineCore",
    }
    signals: list[tuple[int, int]] = []
    terminated: set[int] = set()

    monkeypatch.setattr(
        "control.start_vllm.subprocess.check_output",
        lambda *args, **kwargs: "101\n102\n103\n",
    )
    monkeypatch.setattr(
        "control.start_vllm.Path.read_text",
        lambda self, **kwargs: cmdlines[int(str(self).split("/")[-2])],
    )

    def fake_kill(pid: int, sig: int) -> None:
        if sig == 0:
            if pid in terminated:
                raise OSError
            return
        signals.append((pid, sig))
        terminated.add(pid)

    monkeypatch.setattr("control.start_vllm.os.kill", fake_kill)
    monkeypatch.setattr("control.start_vllm.time.sleep", lambda _: None)

    assert cleanup_stale_vllm_processes() == [101, 102]
    assert signals == [(101, 15), (102, 15)]


def test_stage_reports_current_activity_after_completion_logs() -> None:
    assert stage_from_log("Model loading took 21.69 GiB") == "profiling memory"
    assert stage_from_log("Memory profiling takes 1.23 seconds. Total non KV cache memory: 6.50GiB;") == (
        "allocating KV cache"
    )
    assert stage_from_log("Available KV cache memory: 10.75 GiB") == "capturing CUDA graphs"
    assert stage_from_log("Graph capturing finished in 12 secs, took 2.25 GiB") == "starting API server"


def test_merge_status_does_not_revive_failed_state(tmp_path) -> None:
    path = tmp_path / "status.json"
    path.write_text('{"state":"failed","stage":"runtime supervisor stopped"}', encoding="utf-8")

    merge_status(path, state="running", last_log="KeyboardInterrupt: terminated")

    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "failed"


def test_stage_ignores_warning_tracebacks_from_compile_cache_fallback() -> None:
    assert (
        stage_from_log(
            "WARNING 06-18 13:30:44 [decorators.py:321] "
            "Compiling model again due to a load failure, reason: Kernel index 1 not found"
        )
        is None
    )
    assert stage_from_log("WARNING 06-18 13:30:44 [decorators.py:321] Original traceback:") is None


def test_stage_reports_real_backend_errors() -> None:
    assert stage_from_log("ERROR 06-18 13:30:44 [core.py:1202] RuntimeError: bad") == (
        "backend emitted an error"
    )
    assert stage_from_log("Traceback (most recent call last):") == "backend emitted an error"


def test_fatal_error_reports_kv_cache_capacity() -> None:
    line = (
        "ValueError: To serve at least one request with the models's max seq len (32768), "
        "(1.29 GiB KV cache is needed, which is larger than the available KV cache memory "
        "(0.66 GiB)."
    )

    assert fatal_error_from_log(line) == "not enough KV cache memory for configured context"


def test_error_excerpt_preserves_root_cause_and_drops_generic_wrapper() -> None:
    lines = [
        "(EngineCore pid=42) Traceback (most recent call last):",
        '  File "/opt/vllm/foo.py", line 10, in load',
        "    raise ValueError('backend unsupported')",
        "(EngineCore pid=42) ValueError: backend unsupported",
        "(APIServer pid=10) RuntimeError: Engine core initialization failed. See root cause above.",
    ]

    excerpt = error_excerpt_from_lines(lines)

    assert "Traceback (most recent call last)" in excerpt
    assert "ValueError: backend unsupported" in excerpt
    assert "Engine core initialization failed" not in excerpt


def test_error_excerpt_prefers_engine_core_over_api_server_wrapper() -> None:
    lines = [
        "(EngineCore pid=42) Traceback (most recent call last):",
        '(EngineCore pid=42)   File "/opt/vllm/kernel.py", line 10, in load',
        "(EngineCore pid=42) ValueError: backend unsupported on SM120",
        "(APIServer pid=10) Traceback (most recent call last):",
        '(APIServer pid=10)   File "/opt/vllm/utils.py", line 20, in start',
        "(APIServer pid=10) RuntimeError: Engine core initialization failed. See root cause above.",
    ]

    excerpt = error_excerpt_from_lines(lines)

    assert "EngineCore pid=42" in excerpt
    assert "backend unsupported on SM120" in excerpt
    assert "APIServer pid=10" not in excerpt


def test_error_excerpt_keeps_keyboard_interrupt() -> None:
    excerpt = error_excerpt_from_lines(
        [
            "(APIServer pid=10) Traceback (most recent call last):",
            "(APIServer pid=10) KeyboardInterrupt: terminated",
        ]
    )

    assert "KeyboardInterrupt: terminated" in excerpt


def test_build_args_uses_explicit_kv_cache_memory_instead_of_gpu_utilization() -> None:
    args = build_args(runtime_config(kv_cache_memory_bytes="1610612736"))

    assert "--kv-cache-memory-bytes" in args
    assert args[args.index("--kv-cache-memory-bytes") + 1] == "1610612736"
    assert "--gpu-memory-utilization" not in args


def test_build_args_uses_gpu_utilization_when_configured_without_explicit_kv_cache_memory() -> None:
    args = build_args(runtime_config(gpu_memory_utilization="0.84"))

    assert "--gpu-memory-utilization" in args
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.84"
    assert "--kv-cache-memory-bytes" not in args


def test_build_args_skips_auto_max_model_len() -> None:
    args = build_args(runtime_config(max_model_len="auto"))

    assert "--max-model-len" not in args


def test_build_args_does_not_invent_gpu_utilization_default() -> None:
    args = build_args(runtime_config(gpu_memory_utilization=""))

    assert "--gpu-memory-utilization" not in args
    assert "--kv-cache-memory-bytes" not in args


def test_pruned_container_path_maps_to_host_path(monkeypatch) -> None:
    monkeypatch.setenv("PRUNED_MODELS_DIR", "/home/vllm/vllm/pruned-models")

    assert resolve_load_target("/models/pruned-models/example") == "/home/vllm/vllm/pruned-models/example"
    assert resolve_load_target("org/model") == "org/model"


def test_runtime_config_unloaded_does_not_fall_back_to_default_model(tmp_path, monkeypatch) -> None:
    runtime_file = tmp_path / ".env.vllm-runtime"
    runtime_file.write_text("VLLM_UNLOADED=true\nVLLM_LOAD_TARGET=\n", encoding="utf-8")
    monkeypatch.setenv("VLLM_MODEL", "org/default")

    config = __import__("control.start_vllm", fromlist=["runtime_config"]).runtime_config(runtime_file)

    assert config["unloaded"] == "true"
    assert config["load_target"] == ""


def test_build_args_includes_profiled_backends_and_mtp() -> None:
    args = build_args(
        runtime_config(
            attention_backend="TRITON_ATTN",
            moe_backend="marlin",
            speculative_config='{"method":"mtp","num_speculative_tokens":2}',
        )
    )

    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert args[args.index("--moe-backend") + 1] == "marlin"
    assert args[args.index("--speculative-config") + 1] == (
        '{"method":"mtp","num_speculative_tokens":2}'
    )


def test_build_args_includes_vllm_args() -> None:
    args = build_args(
        runtime_config(
            vllm_args='{"hf-overrides":"{\\\"a\\\":1}","diffusion-config":"{\\\"canvas_length\\\":256}",'
            '"bool-flag":true,"maybe-num":128}'
        )
    )

    assert args[args.index("--hf-overrides") + 1] == '{"a":1}'
    assert args[args.index("--diffusion-config") + 1] == '{"canvas_length":256}'
    assert "--bool-flag" in args
