"""Manage an existing ComfyUI installation and its native HTTP API."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from ...contracts import OffloadMode, RequestKind, Resources, WorkState
from .. import BackendPluginError, native_args, native_request
from .installer import install_runtime as install_runtime
from .installer import native_storage_args
from .installer import verify_runtime as verify_runtime
from .workflows import list_workflows as list_workflows
from .workflows import prepare_native_request as prepare_native_request

NAME = "comfyui"
DISPLAY_NAME = "ComfyUI"
OPENAI_API = False
MODEL_REQUIRED = False
DEFAULT_CONCURRENCY = 1
REQUIRE_EXPLICIT_BUDGET = True
OFFLOAD_MODES = ("unload-models", "free-memory")
INTERNAL_ROUTES = frozenset(
    prefix + route
    for prefix in ("", "/api")
    for route in (
        "/inference-manager/offload",
        "/inference-manager/workflows",
        "/inference-manager/workflows/prepare",
    )
)
RESERVED_ARGS = frozenset({"listen", "port", "tls-keyfile", "tls-certfile"})
SUPPORTED_OS = ("Linux", "Windows", "Darwin")
ACCELERATORS = ("cpu", "cuda", "mps", "rocm", "xpu")
PYTHON_VERSION = "3.12"
IDENTITY_EXCLUDE_DIRS = frozenset({"models", "input", "output", "temp", "user"})


# audit: purpose=path.resolve; effects=filesystem; role=plugin-hook
def identity_files(configuration):
    env = configuration.get("environment", {})
    checkout = _checkout(configuration.get("load_target") or "", env, Path.cwd())
    selected = _python_path(checkout, env)
    executable = shutil.which(selected, path=env.get("PATH")) or selected
    files = [checkout, Path(executable)]
    args = configuration.get("args") or {}
    extra = args.get("extra-model-paths-config") or ()
    files.extend(Path(value) for value in ([extra] if isinstance(extra, str) else extra))
    runtime = configuration.get("paths", {}).get("runtime") or env.get("INFERENCE_MANAGER_COMFYUI_RUNTIME_DIR")
    if runtime:
        native = native_storage_args(Path(runtime), args)
        files.extend(Path(native[index + 1]) for index, flag in enumerate(native) if flag == "--extra-model-paths-config")
    return files


# audit: purpose=environment.resolve; effects=pure; role=plugin-hook
def activate_environment(runtime: Path, source: Path, env: Mapping[str, str]) -> dict[str, str]:
    from ...runtime import python_executable

    return {**env, "INFERENCE_MANAGER_COMFYUI_PYTHON": str(python_executable(runtime)), "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": str(source)}


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def resolve_environment(env: Mapping[str, str], config_dir: Path) -> dict[str, str]:
    """Preserve venv symlinks while giving modern .env paths one common base."""
    child = dict(env)
    source = child.get("INFERENCE_MANAGER_COMFYUI_SOURCE_DIR")
    if source:
        source = os.path.abspath(config_dir / Path(source).expanduser())
        child["INFERENCE_MANAGER_COMFYUI_SOURCE_DIR"] = source
    python = child.get("INFERENCE_MANAGER_COMFYUI_PYTHON")
    if python and any(separator in python for separator in ("/", "\\")):
        path = Path(python).expanduser()
        if path.is_absolute():
            child["INFERENCE_MANAGER_COMFYUI_PYTHON"] = str(path)
        elif (config_dir / "config.yaml").is_file():
            child["INFERENCE_MANAGER_COMFYUI_PYTHON"] = os.path.abspath(config_dir / path)
        # Legacy relative Python paths depend on the record's actual checkout,
        # which can override the environment's source directory.
    return child


# audit: purpose=environment.resolve; effects=filesystem,state; role=internal
def _preserve_legacy_python(record, env, directory, target=None):
    source = target or env.get("INFERENCE_MANAGER_COMFYUI_SOURCE_DIR")
    python = env.get("INFERENCE_MANAGER_COMFYUI_PYTHON")
    if source and python and any(separator in python for separator in ("/", "\\")):
        executable = Path(python).expanduser()
        if not executable.is_absolute():
            checkout = directory / Path(source).expanduser()
            record["launch_env"] = {
                **(record.get("launch_env") or {}),
                "INFERENCE_MANAGER_COMFYUI_PYTHON": os.path.abspath(checkout / executable),
            }


# audit: purpose=path.resolve; effects=filesystem; role=plugin-hook
def resolve_record_paths(record: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """ComfyUI model-path YAML files are local, including bare filenames."""
    resolved = deepcopy(dict(record))
    legacy = (directory / "models.yaml").is_file() and not any(
        (parent / "config.yaml").is_file() for parent in (directory, *directory.parents)
    )
    if legacy:
        from ...config import config_environment

        effective_env = {**config_environment(directory), **(resolved.get("launch_env") or {})}
        source = resolved.get("load_target") or resolved.get("source_model")
        _preserve_legacy_python(resolved, effective_env, directory, source)
        for variant in (resolved.get("variants") or {}).values():
            if isinstance(variant, dict):
                _preserve_legacy_python(
                    variant, {**effective_env, **(variant.get("launch_env") or {})}, directory, source,
                )
    env = resolved.get("launch_env")
    if isinstance(env, dict):
        for key in ("INFERENCE_MANAGER_COMFYUI_SOURCE_DIR", "INFERENCE_MANAGER_COMFYUI_PYTHON"):
            value = env.get(key)
            if not isinstance(value, str) or not value:
                continue
            if key.endswith("_PYTHON") and not any(separator in value for separator in ("/", "\\")):
                continue  # Bare interpreter names retain PATH lookup.
            env[key] = os.path.abspath(directory / Path(value).expanduser())
    args = resolved.get("args") or {}
    if isinstance(args, dict) and "extra-model-paths-config" in args:
        value = args["extra-model-paths-config"]

        # audit: purpose=path.resolve; effects=filesystem; role=internal
        def native_path(path: Any) -> str:
            if not isinstance(path, str) or not path.strip():
                raise BackendPluginError("extra-model-paths-config requires a path or list of paths")
            return os.path.abspath(directory / Path(path).expanduser())

        if value is not None and value is not False:
            args["extra-model-paths-config"] = (
                [native_path(path) for path in value]
                if isinstance(value, list) else native_path(value)
            )
        resolved["args"] = args
    return resolved


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def migrate_environment(root: Path, config_dir: Path, env: Mapping[str, str]) -> dict[str, str]:
    """Preserve checkout-relative Python paths without replacing external setups."""
    del root
    source = env.get("INFERENCE_MANAGER_COMFYUI_SOURCE_DIR")
    python = env.get("INFERENCE_MANAGER_COMFYUI_PYTHON")
    if not source or not python or not any(separator in python for separator in ("/", "\\")):
        return {}
    executable = Path(python).expanduser()
    if executable.is_absolute():
        return {}
    checkout = Path(source).expanduser()
    if not checkout.is_absolute():
        checkout = config_dir / checkout
    return {"INFERENCE_MANAGER_COMFYUI_PYTHON": os.path.abspath(checkout / executable)}


# audit: purpose=config.validate; effects=pure; role=plugin-hook
def validate_record(record: Mapping[str, Any]) -> None:
    target = record.get("load_target") or ""
    if record.get("quant_variant"):
        raise BackendPluginError("ComfyUI services do not use quant_variant")
    if target and not (
        Path(target).is_absolute() or target.startswith(("./", "../", "~/"))
    ):
        raise BackendPluginError(
            "ComfyUI load_target must be a local checkout directory"
        )


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _checkout(load_target: str, env: Mapping[str, str], root: Path) -> Path:
    source = load_target or env.get("INFERENCE_MANAGER_COMFYUI_SOURCE_DIR")
    if not source:
        raise BackendPluginError(
            "set INFERENCE_MANAGER_COMFYUI_SOURCE_DIR to the existing ComfyUI checkout"
        )
    directory = Path(source).expanduser()
    if not directory.is_absolute():
        directory = Path(env.get("INFERENCE_MANAGER_CONFIG_DIR") or root) / directory
    return directory.resolve()


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _python_path(checkout: Path, env: Mapping[str, str]) -> str:
    from ...runtime import python_executable

    runtime = Path(env["INFERENCE_MANAGER_COMFYUI_RUNTIME_DIR"]) if env.get("INFERENCE_MANAGER_COMFYUI_RUNTIME_DIR") else checkout / ".venv"
    python = env.get("INFERENCE_MANAGER_COMFYUI_PYTHON", str(python_executable(runtime)))
    if any(separator in python for separator in ("/", "\\")):
        return os.path.abspath(checkout / Path(python).expanduser())
    return python


# audit: purpose=config.resolve; effects=filesystem; role=plugin-hook
def prepare_launch(
    record: Mapping[str, Any], *, parking_enabled: bool
) -> dict[str, Any]:
    del parking_enabled
    env = {**(record.get("_runtime_env") or {}), **(record.get("launch_env") or {})}
    checkout = _checkout(record.get("load_target") or "", env, Path.cwd())
    return {
        **record,
        "_plugin_launch_fingerprint": {
            "source": str(checkout),
            "python": _python_path(checkout, env),
        },
    }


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
    del served_names, api_key
    checkout = _checkout(load_target, env, root)
    script = checkout / "main.py"
    if not script.is_file():
        raise BackendPluginError(f"ComfyUI main.py not found: {script}")
    python = _python_path(checkout, env)
    executable = shutil.which(os.path.expanduser(python), path=env.get("PATH"))
    if executable is None:
        raise BackendPluginError(
            "ComfyUI Python not found; set INFERENCE_MANAGER_COMFYUI_PYTHON "
            "to the interpreter in the existing ComfyUI environment"
        )
    return [
        executable,
        "-u",
        str(script),
        "--listen",
        host,
        "--port",
        str(port),
        "--disable-auto-launch",
        *(native_storage_args(Path(runtime), args) if (runtime := env.get("INFERENCE_MANAGER_COMFYUI_RUNTIME_DIR")) else []),
        *native_args(args, reserved=RESERVED_ARGS),
    ]


# audit: purpose=model.resolve; effects=network; role=plugin-hook
def model_names(
    base_url: str, headers: Mapping[str, str], record: Mapping[str, Any]
) -> list[str]:
    payload = native_request("GET", base_url, "/system_stats", headers).json()
    if not isinstance(payload, dict) or not {"system", "devices"} <= payload.keys():
        raise ValueError("ComfyUI returned invalid system statistics")
    return [record["name"]]


# audit: purpose=process.launch; effects=filesystem; role=plugin-hook
def wrap_command(command: list[str], env: dict[str, str]) -> list[str]:
    """Load the bundled native bridge without changing the user's checkout."""
    directory = Path(env.get("INFERENCE_MANAGER_CONFIG_DIR") or Path.home() / ".inference-manager")
    path = directory / "state" / "comfy-bridge-paths.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps({"inference_manager": {"custom_nodes": str(Path(__file__).parent / "native_nodes")}})
    if not path.is_file() or path.read_text(encoding="utf-8") != contents:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as staging:
            staging.write(contents)
        os.replace(staging.name, path)
    command = [*command, "--extra-model-paths-config", str(path)]
    if "--disable-all-custom-nodes" in command:
        # Preserve the user's whitelist and allow only this required adapter in addition.
        if "--whitelist-custom-nodes" in command:
            index = command.index("--whitelist-custom-nodes") + 1
            command.insert(index, "inference_manager_bridge.py")
        else:
            command.extend(["--whitelist-custom-nodes", "inference_manager_bridge.py"])
    return command


# audit: purpose=memory.budget; effects=pure; role=plugin-hook
def offload_modes(record, status):
    args = record.get("args") or {}
    if args.get("cpu"):
        host_gib = 0.0
    else:
        # Native unload can move all GPU weights to host. Device capacity is a
        # conservative bound until a workload-specific estimate is available.
        memory = status.get("gpu_memory") or {}
        selected = memory.get("selected_uuids")
        if selected is None:
            selected = record.get("gpu_ids")
        devices = {item.get("uuid"): item for item in memory.get("devices", [])}
        capacities = [devices.get(uuid, {}).get("total_gib") for uuid in dict.fromkeys(selected or ())]
        host_gib = sum(capacities) if capacities and all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 for value in capacities
        ) else None
    return tuple(
        OffloadMode(name, Resources(host_gib=host_gib), Resources(host_gib=0.0))
        for name in OFFLOAD_MODES
    )


# audit: purpose=lifecycle.offload; effects=network,gpu; role=plugin-hook
def offload(base_url, headers, record, mode):
    del record
    if mode not in OFFLOAD_MODES:
        raise BackendPluginError(f"unsupported ComfyUI offload mode: {mode}")
    response = native_request(
        "POST", base_url, "/inference-manager/offload", headers,
        json={"mode": mode}, timeout=65,
    )
    if response.json() != {"completed": True, "mode": mode}:
        raise BackendPluginError("ComfyUI memory release was not confirmed")


# audit: purpose=lifecycle.resume; effects=network; role=plugin-hook
def resume_offload(base_url, headers, record, mode):
    if mode not in OFFLOAD_MODES:
        raise BackendPluginError(f"unsupported ComfyUI offload mode: {mode}")
    # Native execution reloads each graph's models on demand.
    model_names(base_url, headers, record)


# audit: purpose=state.observe; effects=network; role=plugin-hook
def busy(base_url: str, headers: Mapping[str, str]) -> bool:
    payload = native_request("GET", base_url, "/queue", headers).json()
    if not isinstance(payload, dict) or any(
        not isinstance(payload.get(key), list) for key in ("queue_running", "queue_pending")
    ):
        raise BackendPluginError("ComfyUI returned invalid queue state")
    return bool(payload["queue_running"] or payload["queue_pending"])


# audit: purpose=http.route; effects=pure; role=plugin-hook
def classify_request(method: str, path: str) -> RequestKind:
    route = urlsplit(path).path
    if route.startswith("/api/"):
        route = route.removeprefix("/api")
    if method.upper() == "POST" and route == "/prompt":
        return "job"
    if method.upper() in {"GET", "HEAD", "OPTIONS"}:
        return "observation"
    return "control"


# audit: purpose=request.complete; effects=pure; role=plugin-hook
def submitted_job(payload: Mapping[str, Any]) -> str | None:
    job_id = payload.get("prompt_id")
    return (
        job_id
        if isinstance(job_id, str) and job_id and not payload.get("error")
        else None
    )


# audit: purpose=request.complete; effects=network; role=plugin-hook
def job_status(base_url: str, headers: Mapping[str, str], job_id: str) -> WorkState:
    """Submission is not completion; only native history confirms the outcome."""
    try:
        queue = native_request("GET", base_url, "/queue", headers).json()
        if not isinstance(queue, dict):
            return "unknown"
        for key, state in (("queue_running", "running"), ("queue_pending", "queued")):
            items = queue.get(key)
            if not isinstance(items, list):
                return "unknown"
            if any(
                isinstance(item, (list, tuple)) and len(item) > 1 and item[1] == job_id
                for item in items
            ):
                return state
        history = native_request(
            "GET", base_url, "/history/" + quote(job_id, safe=""), headers
        ).json()
        item = history.get(job_id) if isinstance(history, dict) else None
        status = item.get("status") if isinstance(item, dict) else None
        if isinstance(status, dict):
            if status.get("status_str") == "error":
                return "failed"
            if (
                status.get("status_str") == "success"
                and status.get("completed") is True
            ):
                return "succeeded"
    except (requests.RequestException, ValueError):
        return "unknown"
    return "unknown"


# audit: purpose=runtime.verify; effects=filesystem; role=plugin-hook
def install_status(root: Path, config_dir: Path, env: Mapping[str, str]) -> str:
    from ...runtime import runtime_environment

    env = runtime_environment(sys.modules[__name__], config_dir, env)
    if not env.get("INFERENCE_MANAGER_COMFYUI_SOURCE_DIR"):
        return "not installed"
    checkout = _checkout("", env, root)
    return f"installed: {checkout}" if (checkout / "main.py").is_file() and shutil.which(_python_path(checkout, env), path=env.get("PATH")) else "incomplete"
