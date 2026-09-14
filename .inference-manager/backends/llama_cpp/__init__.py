"""llama.cpp backend plugin."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .. import (
    native_args,
    prometheus_sum,
    prometheus_sum_by_position,
)
from .installer import install_runtime as install_runtime
from .installer import server_executable
from .installer import verify_runtime as verify_runtime

NAME = "llama.cpp"
MAX_CONTEXT_ARG = "ctx-size"
PROFILE_CONCURRENCY_ARG = "parallel"
DISPLAY_NAME = "llama.cpp"
RESERVED_ARGS = frozenset({"model", "host", "port", "alias", "api-key"})
RUNTIME_PACKAGES: tuple[str, ...] = ()
SUPPORTED_OS = ("Linux", "Windows", "Darwin")
ACCELERATORS = ("cpu", "cuda", "metal", "rocm")
PYTHON_VERSION = "3.12"


# audit: purpose=path.resolve; effects=filesystem; role=plugin-hook
def identity_files(configuration):
    env = configuration.get("environment", {})
    if executable := env.get("INFERENCE_MANAGER_LLAMA_SERVER_BIN"):
        path = _path(Path(env.get("INFERENCE_MANAGER_ROOT") or Path.cwd()), executable)
    elif runtime := configuration.get("paths", {}).get("runtime"):
        path = server_executable(Path(runtime))
    else:
        return []
    # External builds can load adjacent ggml/backend libraries dynamically.
    return [path, path.parent]


# audit: purpose=environment.resolve; effects=pure; role=plugin-hook
def activate_environment(runtime: Path, source: Path, env: Mapping[str, str]) -> dict[str, str]:
    del source
    return {**env, "INFERENCE_MANAGER_LLAMA_SERVER_BIN": str(server_executable(runtime))}


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _server(root: Path, env: Mapping[str, str]) -> str:
    if "INFERENCE_MANAGER_LLAMA_SERVER_BIN" in env:
        return str(_path(root, env["INFERENCE_MANAGER_LLAMA_SERVER_BIN"]))
    if runtime := env.get("INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR"):
        return str(server_executable(Path(runtime)))
    return str(root / "run/backends/llama.cpp/bin/llama-server")


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def resolve_environment(env: Mapping[str, str], config_dir: Path) -> dict[str, str]:
    """Resolve native storage and executable settings without following symlinks."""
    child = dict(env)
    if cache := child.get("LLAMA_CACHE"):
        child["LLAMA_CACHE"] = os.path.abspath(config_dir / Path(cache).expanduser())
    executable = child.get("INFERENCE_MANAGER_LLAMA_SERVER_BIN")
    if executable:
        path = Path(executable).expanduser()
        if path.is_absolute():
            child["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] = str(path)
        elif (config_dir / "config.yaml").is_file():
            child["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] = os.path.abspath(config_dir / path)
        elif root := child.get("INFERENCE_MANAGER_ROOT"):
            child["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] = os.path.abspath(Path(root) / path)
        # Legacy launchers pass root to build_command after removing manager env.
    return child


# audit: purpose=path.resolve; effects=filesystem; role=plugin-hook
def resolve_record_paths(record: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """Native paths declared in YAML belong to the declaring fragment."""
    resolved = deepcopy(dict(record))
    env = resolved.get("launch_env")
    if isinstance(env, dict):
        for key in ("LLAMA_CACHE", "INFERENCE_MANAGER_LLAMA_SERVER_BIN"):
            if isinstance(env.get(key), str) and env[key]:
                env[key] = os.path.abspath(directory / Path(env[key]).expanduser())
    return resolved


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def migrate_environment(root: Path, config_dir: Path, env: Mapping[str, str]) -> dict[str, str]:
    """Keep native build locations and root-relative executable settings usable."""
    del config_dir
    updates = {}
    runtime = root / "run/backends/llama.cpp"
    if "INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR" not in env and runtime.is_dir():
        updates["INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR"] = str(runtime.resolve())
    ref = env.get("INFERENCE_MANAGER_LLAMA_CPP_REF")
    if ref and "INFERENCE_MANAGER_LLAMA_CPP_SOURCE_DIR" not in env:
        source = root / "run/builds" / f"llama.cpp-{ref}"
        if source.is_dir():
            updates["INFERENCE_MANAGER_LLAMA_CPP_SOURCE_DIR"] = str(source.resolve())
    key = "INFERENCE_MANAGER_LLAMA_SERVER_BIN"
    if executable := env.get(key):
        path = Path(executable).expanduser()
        if not path.is_absolute():
            updates[key] = os.path.abspath(root / path)
    elif key not in env and (runtime / "bin/llama-server").is_file():
        updates[key] = str((runtime / "bin/llama-server").absolute())
    return updates


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


# audit: purpose=process.launch; effects=filesystem; role=plugin-hook
def build_command(
    load_target: str,
    args: Mapping[str, Any] | str | None,
    served_names: Sequence[str],
    *,
    host: str,
    port: int | str,
    api_key: str,
    root: Path,
    env: Mapping[str, str],
) -> list[str]:
    executable = _server(root, env)
    command = [
        str(_path(root, executable)),
        "--model",
        load_target,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if api_key:
        command.extend(["--api-key", api_key])
    command.extend(native_args(args, reserved=RESERVED_ARGS))
    if served_names:
        command.extend(["--alias", str(served_names[0])])
    return command


# audit: purpose=config.resolve; effects=filesystem; role=plugin-hook
def prepare_launch(
    record: Mapping[str, Any], *, parking_enabled: bool
) -> dict[str, Any]:
    del parking_enabled
    runtime_env = record.get("_runtime_env") or {}
    runtime_env = {
        **runtime_env,
        **(record.get("launch_env") or {}),
    }
    executable = _server(Path(runtime_env.get("INFERENCE_MANAGER_ROOT") or "."), runtime_env)
    managed = {
        **record,
        "args": dict(record.get("args") or {}),
        "launch_env": dict(record.get("launch_env") or {}),
        "_plugin_launch_fingerprint": {"executable": executable},
    }
    managed.pop("_config_dir", None)
    managed.pop("_runtime_env", None)
    return managed


# audit: purpose=runtime.verify; effects=filesystem; role=plugin-hook
def install_status(root: Path, config_dir: Path, env: Mapping[str, str]) -> str:
    from ...runtime import runtime_environment

    env = runtime_environment(sys.modules[__name__], config_dir, env)
    if env.get("INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR") or "INFERENCE_MANAGER_LLAMA_SERVER_BIN" in env:
        server = Path(_server(root, env))
        return f"installed: {server}" if server.is_file() else "not installed"
    prefix = root / "run" / "backends" / "llama.cpp"
    marker = _read_marker(prefix / ".install")
    installed = (prefix / "bin" / "llama-server").is_file() and bool(marker)
    if installed:
        commit = marker.get("commit", "")
        return f"installed: {marker.get('ref', commit[:12])} ({commit[:7]})"
    return "incomplete" if marker else "not installed"


# audit: purpose=config.validate; effects=filesystem; role=plugin-hook
def validate_install_env(
    root: Path, config_dir: Path, env: Mapping[str, str]
) -> list[str]:
    del root
    issues = []
    commit = env.get("INFERENCE_MANAGER_LLAMA_CPP_COMMIT", "")
    if commit and not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        issues.append("INFERENCE_MANAGER_LLAMA_CPP_COMMIT (must be 40 hex characters)")
    cuda_home = env.get("INFERENCE_MANAGER_LLAMA_CPP_CUDA_HOME")
    if cuda_home and not (_path(config_dir, cuda_home) / "bin" / "nvcc").is_file():
        issues.append("INFERENCE_MANAGER_LLAMA_CPP_CUDA_HOME (nvcc missing)")
    return issues


# audit: purpose=runtime.verify; effects=filesystem,process; role=plugin-hook
def doctor(
    root: Path, config_dir: Path, env: Mapping[str, str]
) -> list[tuple[str, str]]:
    from ...runtime import runtime_environment

    env = runtime_environment(sys.modules[__name__], config_dir, env)
    if env.get("INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR") or "INFERENCE_MANAGER_LLAMA_SERVER_BIN" in env:
        server = Path(_server(root, env))
        if not server.is_file():
            return [("warn", f"llama.cpp server is missing: {server}")]
        try:
            completed = subprocess.run([str(server), "--version"], env=dict(env), capture_output=True, text=True, check=False, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [("error", f"llama.cpp executable failed: {exc}")]
        return [("ok" if completed.returncode == 0 else "error", f"llama.cpp executable: {server}")]
    prefix = root / "run" / "backends" / "llama.cpp"
    server = prefix / "bin" / "llama-server"
    marker = prefix / ".install"
    if not server.exists() and not marker.exists():
        return [("warn", "llama.cpp runtime not installed")]
    if not server.is_file() or not os.access(server, os.X_OK):
        return [("error", f"llama.cpp server missing or not executable: {server}")]

    expected = {
        "ref": env.get("INFERENCE_MANAGER_LLAMA_CPP_REF", ""),
        "commit": env.get("INFERENCE_MANAGER_LLAMA_CPP_COMMIT", ""),
        "cuda_architectures": env.get("INFERENCE_MANAGER_LLAMA_CPP_CUDA_ARCHITECTURES")
        or "native",
    }
    installed = _read_marker(marker)
    matches = all(installed.get(key) == value for key, value in expected.items())
    return [
        (
            "ok" if matches else "error",
            "llama.cpp pin matches"
            if matches
            else "llama.cpp pin mismatch",
        )
    ]


# audit: purpose=metrics.parse,metrics.aggregate; effects=pure; role=plugin-hook
def metrics(text: str, model: str) -> dict[str, Any]:
    prefill_tokens = prometheus_sum(text, "llamacpp:prompt_tokens_total", model)
    prefill_seconds = prometheus_sum(text, "llamacpp:prompt_seconds_total", model)
    generation_tokens = prometheus_sum(text, "llamacpp:tokens_predicted_total", model)
    decode_seconds = prometheus_sum(
        text, "llamacpp:tokens_predicted_seconds_total", model
    )
    return {
        "prefill_tokens": prefill_tokens,
        "prefill_seconds": prefill_seconds,
        "generation_tokens": generation_tokens,
        "completed_requests": 0.0,
        "decode_tokens": generation_tokens,
        "decode_seconds": decode_seconds,
        "drafts": prometheus_sum(text, "llamacpp:spec_decode_num_drafts_total", model),
        "draft_tokens": prometheus_sum(
            text, "llamacpp:spec_decode_num_draft_tokens_total", model
        ),
        "accepted_tokens": prometheus_sum(
            text, "llamacpp:spec_decode_num_accepted_tokens_total", model
        ),
        "accepted_per_position": prometheus_sum_by_position(
            text, "llamacpp:spec_decode_num_accepted_tokens_per_pos_total", model
        ),
    }


# audit: purpose=state.read; effects=filesystem; role=internal
def _read_marker(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    return {
        key: value
        for line in lines
        if (key := line.partition("=")[0]) and (value := line.partition("=")[2])
    }
