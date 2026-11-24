from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

from inference_manager.backends import load_backends
from inference_manager.backends.vllm import (
    LAUNCH_KEY_ENV,
    error_excerpt_from_lines,
    fatal_error_from_log,
    parse_memory_line,
    stage_from_log,
    wrap_command,
)
from inference_manager.start_vllm import (
    build_args,
    child_env_for_backend,
    launch_child,
    merge_status,
    stop_child,
    stream_child_logs,
)


def runtime_config(**overrides) -> dict:
    config = {
        "backend": "vllm",
        "load_target": "org/model",
        "launch_id": "",
        "args": {},
        "port": 8001,
        "served_names": [],
        "launch_env": {},
        "api_key": "",
        "root": Path(__file__).resolve().parents[1],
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


def test_child_env_strips_manager_secrets_but_keeps_native_vllm_env(
    monkeypatch,
) -> None:
    monkeypatch.setenv("INFERENCE_MANAGER_STATUS_FILE", "/tmp/status.json")
    monkeypatch.setenv("INFERENCE_MANAGER_BACKEND_API_KEY", "secret")
    monkeypatch.setenv("INFERENCE_MANAGER_API_MODEL_SWITCHING", "1")
    monkeypatch.setenv("INFERENCE_MANAGER_CONFIG_DIR", "/tmp/config")
    monkeypatch.setenv(LAUNCH_KEY_ENV, "stale-launch")
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
    monkeypatch.setenv("VLLM_USE_V1", "1")

    from inference_manager.runtime import launch_environment

    env = launch_environment(load_backends()["vllm"], Path("/tmp/config"), child_env_for_backend())

    assert "INFERENCE_MANAGER_STATUS_FILE" not in env
    assert "INFERENCE_MANAGER_BACKEND_API_KEY" not in env
    assert "INFERENCE_MANAGER_API_MODEL_SWITCHING" not in env
    assert LAUNCH_KEY_ENV not in env
    assert env["INFERENCE_MANAGER_CONFIG_DIR"] == "/tmp/config"
    assert env["VLLM_ATTENTION_BACKEND"] == "TRITON_ATTN"
    assert env["VLLM_USE_V1"] == "1"


@pytest.mark.parametrize("tensor_ops", [None, "0"])
def test_compute_sanitizer_log_is_bounded_and_replaced(tmp_path, tensor_ops) -> None:
    log = tmp_path / "logs" / "compute-sanitizer.log"
    log.parent.mkdir()
    log.write_text("old", encoding="utf-8")
    env = {
        "INFERENCE_MANAGER_COMPUTE_SANITIZER": "1",
        "INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN": "/bin/true",
        "INFERENCE_MANAGER_LOG_DIR": str(log.parent),
        "INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS": json.dumps(
            ["triton_red_fused", "cutlass"]
        ),
    }
    if tensor_ops is not None:
        env["INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS"] = tensor_ops

    command = wrap_command(["python", "-m", "inference_manager.backends.vllm.entrypoint"], env)

    assert not log.exists()
    assert "INFERENCE_MANAGER_COMPUTE_SANITIZER" not in env
    assert "INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN" not in env
    assert "INFERENCE_MANAGER_LOG_DIR" not in env
    assert "INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS" not in env
    assert "INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS" not in env
    assert command[:3] == ["/bin/true", "--tool", "memcheck"]
    assert "--padding" not in command
    assert command[command.index("--print-limit") + 1] == "100"
    assert command[command.index("--log-file") + 1] == str(log)
    assert "--check-api-memory-access" not in command
    assert "--check-tensor-ops" not in command
    assert [
        command[index + 1]
        for index, item in enumerate(command)
        if item == "--kernel-name"
    ] == ["kernel_substring=triton_red_fused", "kernel_substring=cutlass"]


def test_compute_sanitizer_tensor_ops_preserves_previous_logs(tmp_path) -> None:
    log = tmp_path / "compute-sanitizer.log"
    log.write_text("earlier evidence", encoding="utf-8")
    paths = []
    for _ in range(2):
        env = {
            "INFERENCE_MANAGER_COMPUTE_SANITIZER": "1",
            "INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN": "/bin/true",
            "INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS": "1",
            "INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS": '["dense_blockscaled_gemm_sm120_b12x"]',
            "INFERENCE_MANAGER_LOG_DIR": str(tmp_path),
        }
        command = wrap_command(["python"], env)
        assert command[command.index("--check-tensor-ops") + 1] == "yes"
        assert "INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS" not in env
        assert command[command.index("--kernel-name") + 1] == (
            "kernel_substring=dense_blockscaled_gemm_sm120_b12x"
        )
        path = Path(command[command.index("--log-file") + 1])
        assert path.parent == tmp_path
        assert path.name.startswith("compute-sanitizer.")
        assert path.name.endswith(f".{os.getpid()}.log")
        assert path not in paths
        path.write_text("diagnostic evidence", encoding="utf-8")
        paths.append(path)

    assert log.read_text(encoding="utf-8") == "earlier evidence"
    assert all(path.read_text(encoding="utf-8") == "diagnostic evidence" for path in paths)


def test_tensor_ops_does_not_enable_compute_sanitizer(tmp_path) -> None:
    command = ["python", "-m", "inference_manager.backends.vllm.entrypoint"]
    env = {
        "INFERENCE_MANAGER_COMPUTE_SANITIZER": "0",
        "INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN": "/bin/true",
        "INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS": "1",
        "INFERENCE_MANAGER_LOG_DIR": str(tmp_path / "unused"),
    }

    assert wrap_command(command, env) == command
    assert "INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS" not in env
    assert not (tmp_path / "unused").exists()


def test_invalid_compute_sanitizer_filter_keeps_previous_log(tmp_path) -> None:
    log = tmp_path / "run" / "compute-sanitizer.log"
    log.parent.mkdir()
    log.write_text("previous evidence", encoding="utf-8")

    with pytest.raises(RuntimeError, match="must be a JSON list"):
        wrap_command(
            ["python"],
            {
                "INFERENCE_MANAGER_COMPUTE_SANITIZER": "1",
                "INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN": "/bin/true",
                "INFERENCE_MANAGER_LOG_DIR": str(log.parent),
                "INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS": "not-json",
            },
        )

    assert log.read_text(encoding="utf-8") == "previous evidence"


def test_parse_cuda_graph_line() -> None:
    payload = parse_memory_line("Graph capturing finished in 12 secs, took 2.25 GiB")

    assert payload["cuda_graph_seconds"] == 12
    assert payload["cuda_graph_gib"] == 2.25


def test_parse_available_kv_line() -> None:
    payload = parse_memory_line("Available KV cache memory: 10.75 GiB")

    assert payload["available_kv_cache_gib"] == 10.75


def test_parse_persisted_startup_plan_hit() -> None:
    line = (
        "Applying persisted startup plan (fingerprint abc123): "
        "kv_cache_memory_bytes=11005853696 (10.25 GiB), recorded free-memory "
        "baseline 30.00 GiB, current 30.10 GiB. Memory profiling will be skipped."
    )

    payload = parse_memory_line(line)

    assert payload["startup_plan_cache_hit"] is True
    assert payload["startup_plan_fingerprint"] == "abc123"
    assert payload["allocated_kv_cache_gib"] == 10.25
    assert payload["available_kv_cache_gib"] == 10.25
    assert stage_from_log(line) == "compiling model"


def test_parse_explicit_or_cached_kv_reservation() -> None:
    line = (
        "Initial free memory 30.10 GiB, reserved 10.25 GiB memory for KV Cache "
        "as specified by kv_cache_memory_bytes config and skipped memory profiling."
    )

    payload = parse_memory_line(line)

    assert payload["allocated_kv_cache_gib"] == 10.25
    assert payload["available_kv_cache_gib"] == 10.25
    assert stage_from_log(line) == "allocating KV cache"


def test_vllm_entrypoint_extends_upstream_startup_plan_fingerprint(
    monkeypatch,
) -> None:
    monkeypatch.delenv(LAUNCH_KEY_ENV, raising=False)
    from inference_manager.backends.vllm import entrypoint

    class StartupPlan:
        @staticmethod
        def compute_plan_fingerprint(*_args, **_kwargs):
            return "upstream"

    startup_plan = StartupPlan()
    monkeypatch.setattr(
        entrypoint.importlib,
        "import_module",
        lambda _name: startup_plan,
    )
    monkeypatch.setenv(LAUNCH_KEY_ENV, "launch-a")
    monkeypatch.setenv("VLLM_ENABLE_STARTUP_PLAN", "1")

    entrypoint.apply_startup_plan_launch_key()

    expected = hashlib.sha256(b"upstream:launch-a").hexdigest()[:16]
    assert startup_plan.compute_plan_fingerprint(None, 0, 1) == expected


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
    payload = parse_memory_line(
        "Add 3 padding layers, may waste at most 6.25% KV cache memory"
    )

    assert payload["kv_cache_padding_layers"] == 3
    assert payload["kv_cache_padding_waste_percent"] == 6.25


def test_backend_children_start_in_their_own_process_group(monkeypatch) -> None:
    seen = {}
    child = object()

    def popen(*_args, **kwargs):
        seen.update(kwargs)
        return child

    monkeypatch.setattr("inference_manager.start_vllm.subprocess.Popen", popen)
    plugin = load_backends()["llama.cpp"]

    assert (
        launch_child(
            runtime_config(
                backend="llama.cpp",
                load_target="/models/model.gguf",
            ),
            plugin,
        )
        is child
    )
    assert seen["start_new_session"] is True


@pytest.mark.skipif(os.name == 'nt', reason='Windows cannot unlink the current directory')
def test_backend_launch_does_not_inherit_deleted_manager_directory(tmp_path, monkeypatch):
    stable = tmp_path / 'configuration'
    stable.mkdir()
    replaced = tmp_path / 'old-manager-package'
    replaced.mkdir()
    plugin = types.SimpleNamespace(build_command=lambda *args, **kwargs: [
        sys.executable, '-c', 'import os; print(os.getcwd())',
    ])
    config = runtime_config(launch_env={
        'INFERENCE_MANAGER_CONFIG_DIR': str(stable),
    })
    monkeypatch.chdir(replaced)
    replaced.rmdir()  # Model the running service's cwd after uv replaces its package.
    with pytest.raises(FileNotFoundError):
        os.getcwd()
    child = launch_child(config, plugin)
    try:
        output, _ = child.communicate(timeout=10)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert child.returncode == 0
    assert output.strip() == str(stable)


def test_stop_child_signals_its_process_group_even_after_parent_exit(
    monkeypatch,
) -> None:
    signals = []

    class Child:
        pid = 123

        @staticmethod
        def poll():
            return 0

    def killpg(pid, sig):
        if sig == 0:
            raise ProcessLookupError
        signals.append((pid, sig))

    monkeypatch.setattr("inference_manager.start_vllm.os.killpg", killpg)

    stop_child(Child())

    assert signals == [(123, 15)]


def test_stop_child_kills_a_process_group_that_survives_its_parent(monkeypatch) -> None:
    signals = []

    class Child:
        pid = 123

        @staticmethod
        def poll():
            return 0

    monkeypatch.setattr(
        "inference_manager.start_vllm.os.killpg",
        lambda pid, sig: signals.append((pid, sig)),
    )
    times = iter((0.0, 2.0))
    monkeypatch.setattr("inference_manager.start_vllm.time.monotonic", lambda: next(times))

    stop_child(Child(), timeout=1)

    assert signals == [(123, 15), (123, 9)]


def test_stage_reports_current_activity_after_completion_logs() -> None:
    assert stage_from_log("Model loading took 21.69 GiB") == "profiling memory"
    assert stage_from_log(
        "Memory profiling takes 1.23 seconds. Total non KV cache memory: 6.50GiB;"
    ) == ("allocating KV cache")
    assert (
        stage_from_log("Available KV cache memory: 10.75 GiB")
        == "capturing CUDA graphs"
    )
    assert (
        stage_from_log("Graph capturing finished in 12 secs, took 2.25 GiB")
        == "starting API server"
    )


def test_merge_status_does_not_revive_failed_state(tmp_path) -> None:
    path = tmp_path / "status.json"
    path.write_text(
        '{"state":"failed","stage":"runtime supervisor stopped"}', encoding="utf-8"
    )

    merge_status(path, state="running", last_log="KeyboardInterrupt: terminated")

    assert json.loads(path.read_text(encoding="utf-8"))["state"] == "failed"


def test_old_log_worker_cannot_overwrite_new_launch_status(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "status.json"
    current = {"state": "running", "launch_id": "new", "stage": "ready"}
    path.write_text(json.dumps(current), encoding="utf-8")
    child = types.SimpleNamespace(stdout=iter(["fatal old log\n"]))
    monkeypatch.setattr("inference_manager.start_vllm.gpu_memory_snapshot", lambda: {})

    thread = stream_child_logs(
        child,
        path,
        {"state": "running", "launch_id": "old"},
        parse_log=lambda _line: {"fatal_error": "old launch failed"},
    )
    thread.join(1)

    assert not thread.is_alive()
    assert json.loads(path.read_text(encoding="utf-8")) == current


def test_stage_ignores_warning_tracebacks_from_compile_cache_fallback() -> None:
    assert (
        stage_from_log(
            "WARNING 06-18 13:30:44 [decorators.py:321] "
            "Compiling model again due to a load failure, reason: Kernel index 1 not found"
        )
        is None
    )
    assert (
        stage_from_log("WARNING 06-18 13:30:44 [decorators.py:321] Original traceback:")
        is None
    )


def test_stage_ignores_transformers_docstring_validation_error() -> None:
    assert (
        stage_from_log(
            "[ERROR] `max_frames` is part of Qwen3VLVideoProcessorInitKwargs, "
            "but not documented. Make sure to add it to the docstring"
        )
        is None
    )


def test_stage_reports_real_backend_errors() -> None:
    assert stage_from_log("ERROR 06-18 13:30:44 [core.py:1202] RuntimeError: bad") == (
        "backend emitted an error"
    )
    assert (
        stage_from_log("Traceback (most recent call last):")
        == "backend emitted an error"
    )


def test_fatal_error_reports_kv_cache_capacity() -> None:
    line = (
        "ValueError: To serve at least one request with the models's max seq len (32768), "
        "(1.29 GiB KV cache is needed, which is larger than the available KV cache memory "
        "(0.66 GiB)."
    )

    assert (
        fatal_error_from_log(line)
        == "not enough KV cache memory for configured context"
    )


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


def test_build_args_serializes_native_values_exactly(tmp_path) -> None:
    args = build_args(
        runtime_config(
            args={
                    "max-model-len": "auto",
                    "enabled": True,
                    "disabled": False,
                    "missing": None,
                    "repeat": ["one", "two"],
                    "speculative-config": {
                        "method": "mtp",
                        "num_speculative_tokens": 2,
                    },
                },
        ),
        {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(tmp_path / "backend env")},
        load_backends()["vllm"],
    )

    assert args[args.index("--max-model-len") + 1] == "auto"
    assert "--enabled" in args
    assert "--disabled" not in args and "--missing" not in args
    assert args.count("--repeat") == 2
    assert json.loads(args[args.index("--speculative-config") + 1]) == {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }
    assert args[:4] == [
        str(tmp_path / "backend env/bin/python"),
        str(Path(__file__).resolve().parents[1] / ".inference-manager/backends/vllm/entrypoint.py"),
        "serve",
        "org/model",
    ]


def test_native_command_hook_cannot_mutate_resident_launch_arguments() -> None:
    config = runtime_config(args={"nested": {"values": [1]}}, served_names=["model"])

    def command(_target, args, names, **_kwargs):
        args["nested"]["values"].append(2)
        names.append("alias")
        return ["native"]

    assert build_args(config, {}, types.SimpleNamespace(build_command=command)) == ["native"]
    assert config["args"] == {"nested": {"values": [1]}}
    assert config["served_names"] == ["model"]


def test_gguf_uses_llama_cpp_with_concurrency_and_q8_kv() -> None:
    config = runtime_config(
        backend="llama.cpp",
        load_target="/models/model.gguf",
        served_names=["example"],
        args={
            "ctx-size": 8192, "parallel": 4, "batch-size": 2048,
            "cache-type-k": "q8_0", "cache-type-v": "q8_0",
            "spec-type": "draft-mtp", "spec-draft-n-max": 3,
            "kv-unified": True, "no-kv-offload": True,
        },
    )

    args = build_args(config, {}, load_backends()["llama.cpp"])

    assert args[0].endswith("/llama-server")
    assert args[args.index("--ctx-size") + 1] == "8192"
    assert args[args.index("--parallel") + 1] == "4"
    assert args[args.index("--batch-size") + 1] == "2048"
    assert args[args.index("--cache-type-k") + 1] == "q8_0"
    assert args[args.index("--cache-type-v") + 1] == "q8_0"
    assert args[args.index("--alias") + 1] == "example"
    assert args[args.index("--spec-type") + 1] == "draft-mtp"
    assert args[args.index("--spec-draft-n-max") + 1] == "3"
    assert "--kv-unified" in args
    assert "--no-kv-offload" in args


def test_backend_api_key_is_passed_to_both_backends() -> None:
    for backend in ("vllm", "llama.cpp"):
        args = build_args(
            runtime_config(backend=backend, api_key="secret"),
            {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": "/runtime"},
            load_backends()[backend],
        )
        assert args[args.index("--api-key") + 1] == "secret"
        assert args[args.index("--host") + 1] == "127.0.0.1"


def test_build_args_includes_profiled_backends_and_mtp() -> None:
    args = build_args(
        runtime_config(
            args={"attention-backend": "TRITON_ATTN", "moe-backend": "marlin",
                  "speculative-config": {"method": "mtp", "num_speculative_tokens": 2}},
        ),
        {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": "/runtime"},
        load_backends()["vllm"],
    )

    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert args[args.index("--moe-backend") + 1] == "marlin"
    assert json.loads(args[args.index("--speculative-config") + 1]) == {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }


def test_build_args_includes_native_vllm_args() -> None:
    args = build_args(
        runtime_config(
            args={"hf-overrides": {"a": 1}, "diffusion-config": {"canvas_length": 256},
                  "bool-flag": True, "maybe-num": 128},
        ),
        {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": "/runtime"},
        load_backends()["vllm"],
    )

    assert json.loads(args[args.index("--hf-overrides") + 1]) == {"a": 1}
    assert json.loads(args[args.index("--diffusion-config") + 1]) == {
        "canvas_length": 256
    }
    assert "--bool-flag" in args
