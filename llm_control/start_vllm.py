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


ROOT = Path(__file__).resolve().parent.parent
LAUNCH_KEY_ENV = "LLM_CONTROL_LAUNCH_KEY"
COMPUTE_SANITIZER = Path(
    os.environ.get("LLM_CONTROL_COMPUTE_SANITIZER_BIN", "/opt/cuda/bin/compute-sanitizer")
)


SUPERVISOR_ENV = {
    "LLM_CONTROL_BACKEND_API_KEY",
    "LLM_CONTROL_BACKEND_PORT",
    "LLM_CONTROL_API_MODEL_SWITCHING",
    "LLM_CONTROL_HF_CACHE_DIR",
    "LLM_CONTROL_HOST",
    "LLM_CONTROL_LLAMA_SERVER_BIN",
    LAUNCH_KEY_ENV,
    "LLM_CONTROL_PORT",
    "LLM_CONTROL_PUBLIC_API_KEY",
    "LLM_CONTROL_ROOT",
    "LLM_CONTROL_STATE_FILE",
    "LLM_CONTROL_STATUS_FILE",
    "LLM_CONTROL_PATCHES",
}


def _append_args(raw_args: str, args: list[str]) -> None:
    if not raw_args:
        return
    try:
        parsed_args = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        raise RuntimeError("backend args must be a JSON object") from exc
    if not isinstance(parsed_args, dict):
        raise RuntimeError("backend args must be a JSON object")
    for key, value in parsed_args.items():
        if not isinstance(key, str) or not key or key.startswith("--") or "_" in key:
            raise RuntimeError("backend arg keys must be exact hyphenated names without leading --")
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
        raise RuntimeError("backend launch environment must be a JSON object") from exc
    if not isinstance(launch_env, dict):
        raise RuntimeError("backend launch environment must be a JSON object")
    for key, value in launch_env.items():
        env[str(key)] = str(value)


def child_env_for_vllm(source_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if source_env is None else source_env)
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


def wrap_compute_sanitizer(args: list[str], env: dict[str, str]) -> list[str]:
    compute_sanitizer = Path(
        env.pop("LLM_CONTROL_COMPUTE_SANITIZER_BIN", str(COMPUTE_SANITIZER))
    )
    log_dir = Path(env.pop("LLM_CONTROL_LOG_DIR", str(ROOT / "run")))
    if env.pop("LLM_CONTROL_COMPUTE_SANITIZER", "") != "1":
        return args
    if not compute_sanitizer.is_file():
        raise RuntimeError(f"compute-sanitizer not found: {compute_sanitizer}")
    raw_filters = env.pop("LLM_CONTROL_COMPUTE_SANITIZER_KERNELS", "")
    try:
        filters = json.loads(raw_filters) if raw_filters else []
    except json.JSONDecodeError as exc:
        raise RuntimeError("LLM_CONTROL_COMPUTE_SANITIZER_KERNELS must be a JSON list") from exc
    if not isinstance(filters, list) or any(
        not isinstance(name, str) or not name or "," in name or "\0" in name for name in filters
    ):
        raise RuntimeError("LLM_CONTROL_COMPUTE_SANITIZER_KERNELS must be a JSON list of names")
    log_path = log_dir / "compute-sanitizer.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.unlink(missing_ok=True)
    filter_args = [item for name in filters for item in ("--kernel-name", f"kernel_substring={name}")]
    return [
        str(compute_sanitizer),
        "--tool", "memcheck",
        "--target-processes", "all",
        "--error-exitcode", "86",
        "--print-limit", "100",
        "--show-backtrace", "yes",
        "--log-file", str(log_path),
        *filter_args,
        *args,
    ]


def backend_kind(config: dict[str, str]) -> str:
    return config["backend"]


def build_llama_args(config: dict[str, str]) -> list[str]:
    managed = ROOT / "run" / "backends" / "llama.cpp" / "bin" / "llama-server"
    default = managed
    args = [
        config.get("llama_server_bin") or str(default),
        "--model",
        config["load_target"],
        "--host",
        "127.0.0.1",
        "--port",
        config["port"],
    ]
    if config.get("api_key"):
        args.extend(["--api-key", config["api_key"]])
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
        "llm_control.vllm_entrypoint",
        "serve",
        config["load_target"],
        "--host",
        "127.0.0.1",
        "--port",
        config["port"],
    ]
    if config.get("api_key"):
        args.extend(["--api-key", config["api_key"]])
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
            "free_gib": (total_mib - used_mib) / 1024,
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
        r"Applying persisted startup plan \(fingerprint (?P<fingerprint>[0-9a-f]+)\): "
        r"kv_cache_memory_bytes=(?P<bytes>[0-9]+) \((?P<kv>[0-9.]+) GiB\).*"
        r"Memory profiling will be skipped",
        line,
        re.IGNORECASE,
    )
    if match:
        memory.update(
            startup_plan_cache_hit=True,
            startup_plan_fingerprint=match.group("fingerprint"),
            available_kv_cache_gib=float(match.group("kv")),
            allocated_kv_cache_gib=float(match.group("kv")),
        )
    match = re.search(
        r"reserved (?P<kv>[0-9.]+) GiB memory for KV Cache .*skipped memory profiling",
        line,
        re.IGNORECASE,
    )
    if match:
        memory["available_kv_cache_gib"] = float(match.group("kv"))
        memory["allocated_kv_cache_gib"] = float(match.group("kv"))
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
    if "but not documented. make sure to add it to the docstring" in lower:
        return None
    if fatal_error_from_log(line):
        return "failed"
    if "applying persisted startup plan" in lower:
        return "compiling model"
    if "skipped memory profiling" in lower:
        return "allocating KV cache"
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
            ["pgrep", "-f", "vllm serve|llm_control.vllm_entrypoint|VLLM::EngineCore|llama-server"],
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
            and "llm_control.vllm_entrypoint" not in cmdline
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


def launch_child(
    config: dict[str, str], source_env: dict[str, str] | None = None
) -> subprocess.Popen[str]:
    args = build_args(config)
    child_env = child_env_for_vllm(source_env)
    _append_launch_env(config, child_env)
    args = wrap_compute_sanitizer(args, child_env)
    logged_args = list(args)
    if "--api-key" in logged_args:
        logged_args[logged_args.index("--api-key") + 1] = "***"
    print(
        json.dumps({"event": "launch", "load_target": config["load_target"], "args": logged_args}),
        flush=True,
    )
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
