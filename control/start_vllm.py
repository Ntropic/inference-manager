from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


SUPERVISOR_ENV = {
    "MODEL_ARGS",
    "MODEL_BACKEND",
    "MODEL_LAUNCH_ENV",
    "MODEL_LAUNCH_ID",
    "MODEL_LOAD_TARGET",
    "MODEL_SERVED_NAMES",
    "MODEL_UNLOADED",
    "LLAMA_EXTRA_ARGS",
    "VLLM_ASYNC_SCHEDULING",
    "VLLM_ATTENTION_BACKEND",
    "VLLM_BACKEND_PORT",
    "VLLM_CMAKE_CUDA_FLAGS",
    "VLLM_CONTROL_PATCHES",
    "VLLM_DTYPE",
    "VLLM_ENABLE_CHUNKED_PREFILL",
    "VLLM_ENABLE_EXPERT_PARALLEL",
    "VLLM_ENABLE_PREFIX_CACHING",
    "VLLM_ENFORCE_EAGER",
    "VLLM_EXTRA_ARGS",
    "VLLM_GPU_MEMORY_BUDGET_GB",
    "VLLM_GPU_MEMORY_UTILIZATION",
    "VLLM_IMAGE",
    "VLLM_KV_CACHE_DTYPE",
    "VLLM_KV_CACHE_LAYOUT",
    "VLLM_KV_CACHE_MEMORY_BYTES",
    "VLLM_LAUNCH_ENV",
    "VLLM_LAUNCH_ID",
    "VLLM_LOAD_TARGET",
    "VLLM_MAX_MODEL_LEN",
    "VLLM_MAX_NUM_BATCHED_TOKENS",
    "VLLM_MAX_NUM_SEQS",
    "VLLM_MODEL",
    "VLLM_MOE_BACKEND",
    "VLLM_QUANTIZATION",
    "VLLM_REASONING_PARSER",
    "VLLM_RUNTIME_ENV_FILE",
    "VLLM_SERVED_MODEL_NAMES",
    "VLLM_SPECULATIVE_CONFIG",
    "VLLM_SRC_BRANCH",
    "VLLM_SRC_DIR",
    "VLLM_SRC_REMOTE",
    "VLLM_STATUS_FILE",
    "VLLM_TOKENIZER",
    "VLLM_TOOL_CALL_PARSER",
    "VLLM_TORCH_CUDA_ARCH_LIST",
    "VLLM_TRUST_REMOTE_CODE",
    "VLLM_UNLOADED",
    "VLLM_WHEELHOUSE_DIR",
}


def parse_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key] = value
    return env


def runtime_config(runtime_file: Path) -> dict[str, str]:
    runtime = parse_env_file(runtime_file)
    unloaded = runtime.get("MODEL_UNLOADED") or os.environ.get("MODEL_UNLOADED", "")
    load_target = ""
    if unloaded.lower() not in {"1", "true", "yes", "on"}:
        load_target = runtime.get("MODEL_LOAD_TARGET") or os.environ.get("MODEL_LOAD_TARGET", "")
    return {
        "unloaded": unloaded,
        "backend": runtime.get("MODEL_BACKEND") or os.environ.get("MODEL_BACKEND", ""),
        "load_target": load_target,
        "launch_id": runtime.get("MODEL_LAUNCH_ID") or os.environ.get("MODEL_LAUNCH_ID", ""),
        "args": runtime.get("MODEL_ARGS") or os.environ.get("MODEL_ARGS", ""),
        "launch_env": runtime.get("MODEL_LAUNCH_ENV") or os.environ.get("MODEL_LAUNCH_ENV", ""),
        "served_names": runtime.get("MODEL_SERVED_NAMES") or os.environ.get("MODEL_SERVED_NAMES", ""),
        "port": os.environ.get("VLLM_BACKEND_PORT", "8001"),
    }


def config_signature(config: dict[str, str]) -> tuple[str, ...]:
    return (
        config["unloaded"],
        config["backend"],
        config["load_target"],
        config["launch_id"],
        config["args"],
        config["served_names"],
        config["launch_env"],
    )


def is_unloaded(config: dict[str, str]) -> bool:
    return config["unloaded"].lower() in {"1", "true", "yes", "on"}


def _append_args(raw_args: str, args: list[str]) -> None:
    if not raw_args:
        return
    try:
        parsed_args = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        raise RuntimeError("MODEL_ARGS must be a JSON object") from exc
    if not isinstance(parsed_args, dict):
        raise RuntimeError("MODEL_ARGS must be a JSON object")
    for key, value in parsed_args.items():
        if not isinstance(key, str) or not key or key.startswith("--") or "_" in key:
            raise RuntimeError("MODEL_ARGS keys must be exact hyphenated option names without leading --")
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, bool):
                    if item:
                        args.append(flag)
                    continue
                if item is None:
                    continue
                if isinstance(item, (int, float, str)):
                    args.extend([flag, str(item)])
                else:
                    args.extend([flag, json.dumps(item)])
            continue
        if isinstance(value, (int, float, str)):
            args.extend([flag, str(value)])
        else:
            args.extend([flag, json.dumps(value)])


def _append_launch_env(config: dict[str, str], env: dict[str, str]) -> None:
    raw_launch_env = config.get("launch_env", "")
    if not raw_launch_env:
        return
    try:
        launch_env = json.loads(raw_launch_env)
    except json.JSONDecodeError as exc:
        raise RuntimeError("MODEL_LAUNCH_ENV must be a JSON object") from exc
    if not isinstance(launch_env, dict):
        raise RuntimeError("MODEL_LAUNCH_ENV must be a JSON object")
    for key, value in launch_env.items():
        env[str(key)] = str(value)


def child_env_for_vllm() -> dict[str, str]:
    env = os.environ.copy()
    for key in SUPERVISOR_ENV:
        env.pop(key, None)
    return env


def triton_libcuda_path() -> str:
    for path in (
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "/usr/local/nvidia/lib64",
        "/usr/local/cuda/lib64",
    ):
        if os.path.exists(os.path.join(path, "libcuda.so.1")):
            return path
    return ""


def resolve_load_target(load_target: str) -> str:
    return load_target


def backend_kind(config: dict[str, str]) -> str:
    return config["backend"]


def build_llama_args(config: dict[str, str]) -> list[str]:
    args = [
        os.environ.get("LLAMA_SERVER_BIN", "/home/vllm/llama.cpp/build/bin/llama-server"),
        "--model",
        resolve_load_target(config["load_target"]),
        "--host",
        "0.0.0.0",
        "--port",
        config["port"],
    ]
    _append_args(config.get("args", ""), args)
    if config["served_names"]:
        names = json.loads(config["served_names"])
        if isinstance(names, list) and names:
            args.extend(["--alias", names[0]])
    return args


def build_args(config: dict[str, str]) -> list[str]:
    if backend_kind(config) == "llama.cpp":
        return build_llama_args(config)
    args = [
        sys.executable,
        "-m",
        "control.vllm_entrypoint",
        "serve",
        resolve_load_target(config["load_target"]),
        "--host",
        "0.0.0.0",
        "--port",
        config["port"],
    ]
    _append_args(config.get("args", ""), args)
    served_names = config["served_names"]
    if served_names:
        names = json.loads(served_names)
        if isinstance(names, list) and names:
            args.extend(["--served-model-name", *names])
    return args


def gpu_memory_snapshot() -> dict[str, Any]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        used_mib, total_mib = [float(part.strip()) for part in output.splitlines()[0].split(",", 1)]
        return {
            "used_gib": used_mib / 1024,
            "total_gib": total_mib / 1024,
            "used_fraction": used_mib / total_mib if total_mib else None,
        }
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return {}


def write_status(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(payload)
        payload["updated_at"] = time.time()
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(path)
    except OSError as exc:
        print(json.dumps({"event": "status_write_failed", "path": str(path), "error": str(exc)}), flush=True)


def merge_status(path: Path, **updates: Any) -> None:
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(current, dict):
            current = {}
    except (OSError, json.JSONDecodeError):
        current = {}
    if current.get("state") in {"failed", "stopping"} and updates.get("state") == "running":
        updates.pop("state")
    if isinstance(current.get("memory_profile"), dict) and isinstance(updates.get("memory_profile"), dict):
        updates["memory_profile"] = {**current["memory_profile"], **updates["memory_profile"]}
    if (
        current.get("fatal_error")
        and updates.get("fatal_error") == "engine core initialization failed"
        and current.get("fatal_error") != updates.get("fatal_error")
    ):
        updates["secondary_fatal_error"] = updates["fatal_error"]
        updates["fatal_error"] = current["fatal_error"]
    current.update(updates)
    write_status(path, current)


def size_to_gib(value: str, unit: str) -> float:
    size = float(value)
    normalized = unit.lower()
    if normalized == "mib":
        return size / 1024
    if normalized == "gib":
        return size
    return size


def parse_memory_line(line: str) -> dict[str, Any]:
    memory: dict[str, Any] = {}
    match = re.search(
        r"\((?P<needed>[0-9.]+) GiB KV cache is needed, which is larger than the available KV cache memory "
        r"\((?P<available>[0-9.]+) GiB\)",
        line,
    )
    if match:
        memory["needed_kv_cache_gib"] = float(match.group("needed"))
        memory["available_kv_cache_gib"] = float(match.group("available"))
        memory["allocated_kv_cache_gib"] = float(match.group("available"))
    match = re.search(r"estimated maximum model length is (?P<max_len>[0-9]+)", line)
    if match:
        memory["estimated_max_model_len"] = int(match.group("max_len"))
    match = re.search(
        r"Memory profiling takes (?P<seconds>[0-9.]+) seconds\. Total non KV cache memory: "
        r"(?P<non_kv>[0-9.]+)GiB; torch peak memory increase: (?P<torch_peak>[0-9.]+)GiB; "
        r"non-torch forward increase memory: (?P<non_torch>[0-9.]+)GiB; weights memory: "
        r"(?P<weights>[0-9.]+)GiB\.",
        line,
    )
    if match:
        memory["profile_seconds"] = float(match.group("seconds"))
        memory["non_kv_cache_gib"] = float(match.group("non_kv"))
        memory["torch_peak_gib"] = float(match.group("torch_peak"))
        memory["non_torch_gib"] = float(match.group("non_torch"))
        memory["weights_gib"] = float(match.group("weights"))
    match = re.search(r"Available KV cache memory: (?P<kv>[0-9.]+) GiB", line)
    if match:
        memory["available_kv_cache_gib"] = float(match.group("kv"))
        memory["allocated_kv_cache_gib"] = float(match.group("kv"))
    match = re.search(r"Graph capturing finished in (?P<seconds>[0-9.]+) secs, took (?P<graph>[0-9.]+) GiB", line)
    if match:
        memory["cuda_graph_seconds"] = float(match.group("seconds"))
        memory["cuda_graph_gib"] = float(match.group("graph"))
    match = re.search(
        r"CUDA graph pool memory: (?P<actual>[0-9.]+) GiB \(actual\), (?P<estimated>[0-9.]+) GiB \(estimated\)",
        line,
    )
    if match:
        memory["cuda_graph_gib"] = float(match.group("actual"))
        memory["cuda_graph_estimated_gib"] = float(match.group("estimated"))
    match = re.search(r"Model loading took (?P<weights>[0-9.]+) GiB", line)
    if match:
        memory["weights_gib"] = float(match.group("weights"))
    match = re.search(
        r"Add (?P<layers>[0-9]+) padding layers, may waste at most (?P<percent>[0-9.]+)% KV cache memory",
        line,
    )
    if match:
        memory["kv_cache_padding_layers"] = int(match.group("layers"))
        memory["kv_cache_padding_waste_percent"] = float(match.group("percent"))
    match = re.search(
        r"Tried to allocate (?P<attempt>[0-9.]+) (?P<attempt_unit>MiB|GiB).*"
        r"of which (?P<free>[0-9.]+) (?P<free_unit>MiB|GiB) is free\."
        r".*this process has (?P<process>[0-9.]+) (?P<process_unit>MiB|GiB) memory in use\."
        r".*Of the allocated memory (?P<allocated>[0-9.]+) (?P<allocated_unit>MiB|GiB) is allocated by PyTorch, "
        r"and (?P<reserved>[0-9.]+) (?P<reserved_unit>MiB|GiB) is reserved by PyTorch",
        line,
    )
    if match:
        memory["failed_allocation_gib"] = size_to_gib(match.group("attempt"), match.group("attempt_unit"))
        memory["free_at_oom_gib"] = size_to_gib(match.group("free"), match.group("free_unit"))
        memory["process_memory_at_oom_gib"] = size_to_gib(match.group("process"), match.group("process_unit"))
        memory["pytorch_allocated_gib"] = size_to_gib(match.group("allocated"), match.group("allocated_unit"))
        memory["pytorch_reserved_gib"] = size_to_gib(match.group("reserved"), match.group("reserved_unit"))
    return memory


def fatal_error_from_log(line: str) -> str | None:
    lower = line.lower()
    if "failed to load model - not enough gpu memory" in lower or "cuda out of memory" in lower:
        return "CUDA out of memory while loading model"
    if "kv cache is needed" in lower and "available kv cache memory" in lower:
        return "not enough KV cache memory for configured context"
    if "engine core initialization failed" in lower:
        return "engine core initialization failed"
    return None


def error_excerpt_from_lines(lines: list[str], limit: int = 80) -> str:
    cleaned = [line.rstrip() for line in lines if line.strip()]
    if not cleaned:
        return ""

    traceback_indexes = [
        index for index, line in enumerate(cleaned) if "Traceback (most recent call last)" in line
    ]
    candidates: list[list[str]] = []
    for position, start in enumerate(traceback_indexes):
        end = traceback_indexes[position + 1] if position + 1 < len(traceback_indexes) else len(cleaned)
        candidates.append(cleaned[start:end])

    exception_pattern = re.compile(
        r"(?:AssertionError|ImportError|KeyError|NotImplementedError|RuntimeError|"
        r"KeyboardInterrupt|TypeError|ValueError|torch\.\w*Error):"
    )
    generic = "RuntimeError: Engine core initialization failed."

    def score(candidate: list[str]) -> tuple[int, int]:
        text = "\n".join(candidate)
        terminal_errors = [
            line for line in candidate if exception_pattern.search(line) and generic not in line
        ]
        return (
            100 if "EngineCore" in text else 0,
            20 if terminal_errors else 0,
        )

    complete_candidates = [candidate for candidate in candidates if score(candidate)[1]]
    if complete_candidates:
        excerpt = max(complete_candidates, key=score)
    else:
        exception_indexes = [
            index
            for index, line in enumerate(cleaned)
            if exception_pattern.search(line) and generic not in line
        ]
        if not exception_indexes:
            return ""
        excerpt = cleaned[max(0, exception_indexes[-1] - 8) :]

    while excerpt and generic in excerpt[-1]:
        excerpt.pop()
    return "\n".join(excerpt[-limit:]).strip()


def stage_from_log(line: str) -> str | None:
    lower = line.lower()
    if fatal_error_from_log(line):
        return "failed"
    if "initializing a v1 llm engine" in lower:
        return "initializing engine"
    if "model loading took" in lower:
        return "profiling memory"
    if "memory profiling takes" in lower:
        return "allocating KV cache"
    if "available kv cache memory" in lower:
        return "capturing CUDA graphs"
    if "graph capturing finished" in lower:
        return "starting API server"
    if "loading safetensors checkpoint shards" in lower:
        return "loading checkpoint shards"
    if "loading weights took" in lower:
        return "profiling memory"
    if "torch.compile takes" in lower:
        return "capturing CUDA graphs"
    if "cudagraph capturing" in lower:
        return "capturing CUDA graphs"
    if "init engine" in lower or "engine initialization" in lower:
        return "initializing engine"
    if "starting vllm api server" in lower:
        return "starting API server"
    if "uvicorn running" in lower or "application startup complete" in lower:
        return "API server running"
    if " warning " not in lower and (
        re.search(r"\berror\b", lower) or "traceback (most recent call last)" in lower
    ):
        return "backend emitted an error"
    return None


def stream_child_logs(
    child: subprocess.Popen[str],
    status_path: Path,
    base_status: dict[str, Any],
) -> threading.Thread:
    def stream() -> None:
        assert child.stdout is not None
        recent_lines: list[str] = []
        best_error_excerpt = ""
        for line in child.stdout:
            print(line, end="", flush=True)
            recent_lines.append(line.rstrip())
            recent_lines[:] = recent_lines[-500:]
            stage = stage_from_log(line)
            memory = parse_memory_line(line)
            fatal_error = fatal_error_from_log(line)
            error_excerpt = error_excerpt_from_lines(recent_lines)
            if error_excerpt and (
                not best_error_excerpt
                or ("EngineCore" in error_excerpt and "EngineCore" not in best_error_excerpt)
                or len(error_excerpt) > len(best_error_excerpt)
            ):
                best_error_excerpt = error_excerpt
            if "failed_allocation_gib" in memory and any("_allocate_kv_cache_tensors" in item for item in recent_lines):
                memory["failed_allocation_kind"] = "KV cache tensor"
            if stage or memory or fatal_error or best_error_excerpt:
                updates: dict[str, Any] = {
                    **base_status,
                    "state": "failed" if fatal_error else "running",
                    "last_log": line.rstrip(),
                    "gpu_memory": gpu_memory_snapshot(),
                }
                if stage:
                    updates["stage"] = stage
                if memory:
                    updates["memory_profile"] = memory
                if best_error_excerpt:
                    updates["error_excerpt"] = best_error_excerpt
                if fatal_error:
                    updates["fatal_error"] = fatal_error
                    if "needed_kv_cache_gib" in memory:
                        updates["root_cause_log"] = line.rstrip()
                merge_status(status_path, **updates)

    thread = threading.Thread(target=stream, daemon=True)
    thread.start()
    return thread


def stop_child(child: subprocess.Popen[str] | None, timeout: int = 30) -> None:
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=10)


def cleanup_stale_vllm_processes(active_pid: int | None = None) -> list[int]:
    try:
        output = subprocess.check_output(
            ["pgrep", "-f", "vllm serve|control.vllm_entrypoint|VLLM::EngineCore|llama-server"],
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return []
    killed: list[int] = []
    protected = {os.getpid()}
    if active_pid:
        protected.add(active_pid)
    for line in output.splitlines():
        try:
            pid = int(line.strip())
        except ValueError:
            continue
        if pid in protected:
            continue
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "pgrep" in cmdline:
            continue
        if (
            "vllm\x00serve" not in cmdline
            and "control.vllm_entrypoint" not in cmdline
            and "VLLM::EngineCore" not in cmdline
            and "llama-server" not in cmdline
        ):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            killed.append(pid)
        except OSError:
            continue
    deadline = time.time() + 10
    for pid in killed:
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(0.2)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return killed


def cleanup_stale_offload_files(
    backend_started_at: float, shm_dir: Path = Path("/dev/shm")
) -> list[str]:
    removed: list[str] = []
    for path in shm_dir.glob("vllm_offload_*.mmap"):
        try:
            if path.stat().st_mtime < backend_started_at:
                path.unlink()
                removed.append(str(path))
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                json.dumps(
                    {"event": "stale_offload_cleanup_failed", "path": str(path), "error": str(exc)}
                ),
                flush=True,
            )
    if removed:
        print(json.dumps({"event": "stale_offload_cleanup", "removed": removed}), flush=True)
    return removed


def prepare_gpu_for_launch(
    status_path: Path,
    status_base: dict[str, Any],
    child: subprocess.Popen[str] | None = None,
) -> dict[str, Any]:
    stop_child(child)
    killed = cleanup_stale_vllm_processes()
    last_snapshot = {}
    for _ in range(10):
        snapshot = gpu_memory_snapshot()
        if snapshot:
            last_snapshot = snapshot
        used_gib = float(snapshot.get("used_gib", 0) or 0)
        if used_gib < 1.0:
            break
        time.sleep(1)
    updates = dict(status_base)
    updates.update(
        stage="prepared GPU for backend launch",
        stale_pids_killed=killed,
        gpu_memory=last_snapshot,
        baseline_gpu_memory=last_snapshot,
    )
    merge_status(status_path, **updates)
    return last_snapshot


def launch_child(config: dict[str, str]) -> subprocess.Popen[str]:
    args = build_args(config)
    print(json.dumps({"event": "launch", "load_target": config["load_target"], "args": args}), flush=True)
    child_env = child_env_for_vllm()
    _append_launch_env(config, child_env)
    if not child_env.get("TRITON_LIBCUDA_PATH"):
        libcuda_path = triton_libcuda_path()
        if libcuda_path:
            child_env["TRITON_LIBCUDA_PATH"] = libcuda_path
    backend_started_at = time.time()
    child = subprocess.Popen(
        args,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if backend_kind(config) == "vllm":
        threading.Thread(
            target=cleanup_stale_offload_files,
            args=(backend_started_at,),
            daemon=True,
        ).start()
    return child


def main() -> int:
    runtime_file = Path(os.environ.get("VLLM_RUNTIME_ENV_FILE", "/opt/vllm-control/.env.vllm-runtime"))
    status_path = Path(os.environ.get("VLLM_STATUS_FILE", "/opt/vllm-control/run/backend-status.json"))
    should_stop = False
    restart_count = 0

    def handle_signal(signum: int, _frame) -> None:
        nonlocal should_stop
        should_stop = True
        print(json.dumps({"event": "signal", "signal": signum}))
        try:
            merge_status(
                status_path,
                state="failed",
                stage=f"runtime supervisor stopped by signal {signum}",
                fatal_error=f"runtime supervisor stopped by signal {signum}",
                gpu_memory=gpu_memory_snapshot(),
            )
        except Exception:
            pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    def unloaded_status() -> dict[str, Any]:
        return {
            "state": "unloaded",
            "stage": "backend unloaded",
            "load_target": "",
            "launch_id": "",
            "pid": None,
            "started_at": time.time(),
            "restart_count": restart_count,
            "gpu_memory": gpu_memory_snapshot(),
        }

    config = runtime_config(runtime_file)
    signature = config_signature(config)
    child: subprocess.Popen[str] | None = None
    status_base: dict[str, Any] = unloaded_status()
    if is_unloaded(config):
        write_status(status_path, status_base)
    else:
        status_base = {
            "state": "running",
            "stage": "launched backend process",
            "backend": backend_kind(config),
            "load_target": config["load_target"],
            "launch_id": config["launch_id"],
            "pid": None,
            "started_at": time.time(),
            "restart_count": restart_count,
        }
        baseline_gpu_memory = prepare_gpu_for_launch(status_path, status_base)
        status_base["baseline_gpu_memory"] = baseline_gpu_memory
        child = launch_child(config)
        status_base["pid"] = child.pid
        write_status(status_path, dict(status_base, gpu_memory=gpu_memory_snapshot()))
        stream_child_logs(child, status_path, status_base)

    while True:
        if should_stop:
            write_status(status_path, dict(status_base, state="stopping", stage="stopping backend process"))
            stop_child(child)
            return 0

        latest_config = runtime_config(runtime_file)
        latest_signature = config_signature(latest_config)
        if latest_signature != signature:
            print(
                json.dumps(
                    {
                        "event": "reload",
                        "previous_load_target": config["load_target"],
                        "next_load_target": latest_config["load_target"],
                    }
                )
            )
            if is_unloaded(latest_config):
                stop_child(child)
                cleanup_stale_vllm_processes()
                child = None
                config = latest_config
                signature = latest_signature
                status_base = unloaded_status()
                write_status(status_path, status_base)
                time.sleep(1)
                continue
            baseline_gpu_memory = prepare_gpu_for_launch(
                status_path,
                dict(status_base, state="reloading", stage="preparing GPU for reload"),
                child,
            )
            config = latest_config
            signature = latest_signature
            child = launch_child(config)
            status_base = {
                "state": "running",
                "stage": "reloaded backend process",
                "backend": backend_kind(config),
                "load_target": config["load_target"],
                "launch_id": config["launch_id"],
                "pid": child.pid,
                "started_at": time.time(),
                "restart_count": restart_count,
                "baseline_gpu_memory": baseline_gpu_memory,
            }
            write_status(status_path, dict(status_base, gpu_memory=gpu_memory_snapshot()))
            stream_child_logs(child, status_path, status_base)
            time.sleep(1)
            continue

        if child is None:
            time.sleep(1)
            continue

        return_code = child.poll()
        if return_code is not None:
            if should_stop:
                return return_code
            print(json.dumps({"event": "exit", "return_code": return_code, "load_target": config["load_target"]}), flush=True)
            previous_status = {}
            try:
                previous_status = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
            previous_error_excerpt = previous_status.get("error_excerpt")
            write_status(
                status_path,
                dict(
                    status_base,
                    state="failed",
                    stage=f"backend exited with code {return_code}",
                    fatal_error=f"backend exited with code {return_code}",
                    return_code=return_code,
                    gpu_memory=gpu_memory_snapshot(),
                    previous_error_excerpt=previous_error_excerpt,
                ),
            )
            child = None
            continue

        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())
