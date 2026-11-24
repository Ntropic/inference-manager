"""vLLM backend plugin."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import (
    BackendPluginError,
    native_args,
    native_request,
    prometheus_samples,
    prometheus_sum,
    prometheus_sum_by_position,
)
from .dependencies import RUNTIME_IMPORTS as RUNTIME_IMPORTS
from .dependencies import activate_environment as activate_environment
from .dependencies import install_runtime as install_runtime
from .dependencies import runtime_project as runtime_project
from .dependencies import verify_runtime as verify_runtime
from .migration import convert_record_patches as convert_record_patches
from .migration import migrate_assets as migrate_assets
from .migration import relocate_config_assets as relocate_config_assets
from .profiling import (
    PROFILE_COLUMNS as PROFILE_COLUMNS,
)
from .profiling import (
    PROFILE_DEFAULT_COLUMNS as PROFILE_DEFAULT_COLUMNS,
)
from .profiling import (
    profile_metadata as profile_metadata,
)
from .profiling import (
    profile_requests as profile_requests,
)
from .profiling import (
    profile_skip_reason as profile_skip_reason,
)

NAME = "vllm"
MAX_CONTEXT_ARG = "max-model-len"
PROFILE_CONCURRENCY_ARG = "max-num-seqs"
DISPLAY_NAME = "vLLM"
SUPPORTED_OS = ("Linux",)
ACCELERATORS = ("cuda", "rocm")
PYTHON_VERSION = "3.12"
RESERVED_ARGS = frozenset({"model", "host", "port", "served-model-name", "api-key"})
# Retain the obsolete key only to reject it with migration guidance, not drop it.
MODEL_KEYS = frozenset({"vision_device", "monkey_patches", "vllm_patches"})
VARIANT_KEYS = frozenset({"launch_env", "monkey_patches", "vllm_patches", "inherit_monkey_patches", "vision_device"})
SLEEP_LEVELS = frozenset({1, 2})
OFFLOAD_MODES = ("sleep-1", "sleep-2")
INTERNAL_ROUTES = frozenset(
    {
        "/abort_requests",
        "/collective_rpc",
        "/finish_weight_update",
        "/get_world_size",
        "/init_weight_transfer_engine",
        "/is_paused",
        "/is_sleeping",
        "/pause",
        "/reset_encoder_cache",
        "/reset_mm_cache",
        "/reset_prefix_cache",
        "/resume",
        "/server_info",
        "/sleep",
        "/start_draft_weight_update",
        "/start_weight_update",
        "/update_weight_version",
        "/update_weights",
        "/wake_up",
        "/weight_info",
    }
)
LAUNCH_KEY_ENV = "INFERENCE_MANAGER_LAUNCH_KEY"
DRAFT_LINEAR_BACKEND_ENV = "INFERENCE_MANAGER_VLLM_DRAFT_LINEAR_BACKEND"
RUNTIME_PACKAGES = (
    "vllm",
    "torch",
    "flashinfer-python",
    "flashinfer-cubin",
    "nvidia-cuda-runtime",
    "nvidia-cuda-nvcc",
    "nvidia-cuda-crt",
    "nvidia-cuda-cccl",
    "nvidia-nvvm",
)
CUDA_DEBUG_ENV = {
    "VLLM_LOGGING_LEVEL": "DEBUG",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "CUDA_LAUNCH_BLOCKING": "1",
}
CUDA_SANITIZER_ENV = {
    "VLLM_LOGGING_LEVEL": "DEBUG",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "INFERENCE_MANAGER_COMPUTE_SANITIZER": "1",
}
_MONITOR_RE = re.compile(
    r"INFO \S+ (?P<time>\d\d:\d\d:\d\d).*"
    r"Avg prompt throughput: (?P<prefill>[\d.]+) tokens/s, "
    r"Avg generation throughput: (?P<generation>[\d.]+) tokens/s, "
    r"Running: (?P<active>\d+) reqs, Waiting: (?P<queued>\d+) reqs, "
    r"(?:Deferred: \d+ reqs, )?"
    r"(?:Preemptions: \d+, )?"
    r"(?:Finished: \d+ reqs, )?"
    r"GPU KV cache usage: (?P<gpu_kv_usage>[\d.]+)%"
    r"(?:, Prefix cache hit rate: (?P<prefix_hit>[\d.]+)%)?"
)

SUPERVISOR_ENV = frozenset(
    {
        "INFERENCE_MANAGER_BACKEND_API_KEY",
        "INFERENCE_MANAGER_BACKEND_PORT",
        "INFERENCE_MANAGER_API_MODEL_SWITCHING",
        "INFERENCE_MANAGER_HF_CACHE_DIR",
        "INFERENCE_MANAGER_HOST",
        "INFERENCE_MANAGER_LLAMA_SERVER_BIN",
        LAUNCH_KEY_ENV,
        "INFERENCE_MANAGER_PORT",
        "INFERENCE_MANAGER_PUBLIC_API_KEY",
        "INFERENCE_MANAGER_ROOT",
        "INFERENCE_MANAGER_STATE_FILE",
        "INFERENCE_MANAGER_STATUS_FILE",
        "INFERENCE_MANAGER_PATCHES",
        DRAFT_LINEAR_BACKEND_ENV,
    }
)
ENGINE_ENV_PREFIXES = (
    "CUDA_",
    "FLASHINFER_",
    "HIP_",
    "HSA_",
    "NCCL_",
    "NVIDIA_",
    "PYTORCH_",
    "RCCL_",
    "ROCM_",
    "ROCR_",
    "TORCH_",
    "TRITON_",
    "VLLM_",
)
ENGINE_ENV_NAMES = frozenset({"CC", "CUDAHOSTCXX", "CXX", "GPU_DEVICE_ORDINAL", "LD_LIBRARY_PATH"})


# audit: purpose=path.resolve; effects=pure; role=plugin-hook
def identity_files(configuration):
    from ...runtime import python_executable

    env = configuration.get("environment", {})
    runtime = configuration.get("paths", {}).get("runtime") or env.get("INFERENCE_MANAGER_VLLM_RUNTIME_DIR")
    if not runtime:
        return []
    runtime = Path(runtime)
    return [python_executable(runtime), runtime / "adapter"]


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
    from ...runtime import python_executable

    runtime = Path(env["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"])
    entrypoint = Path(__file__).with_name("entrypoint.py")
    command = [
        str(python_executable(runtime)),
        str(entrypoint),
        "serve",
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
        command.extend(["--served-model-name", *(str(name) for name in served_names)])
    return command


# audit: purpose=runtime.verify; effects=filesystem; role=plugin-hook
def install_status(root: Path, config_dir: Path, env: Mapping[str, str]) -> str:
    del root
    from ...runtime import python_executable, runtime_environment

    runtime = Path(runtime_environment(sys.modules[__name__], config_dir, env)["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"])
    return (
        f"installed: {runtime}"
        if python_executable(runtime).is_file()
        else "not installed"
    )


# audit: purpose=config.validate; effects=filesystem; role=plugin-hook
def validate_install_env(
    root: Path, config_dir: Path, env: Mapping[str, str]
) -> list[str]:
    del root
    issues = []
    for name in ("INFERENCE_MANAGER_CC", "INFERENCE_MANAGER_CXX"):
        value = env.get(name)
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (config_dir / path).resolve()
        if not os.access(path, os.X_OK):
            issues.append(f"{name} (must be executable)")
    return issues


# audit: purpose=runtime.verify; effects=filesystem; role=plugin-hook
def doctor(
    root: Path, config_dir: Path, env: Mapping[str, str]
) -> list[tuple[str, str]]:
    status = install_status(root, config_dir, env)
    return [("warn" if status == "not installed" else "ok", status)]


# audit: purpose=config.validate; effects=filesystem,state; role=plugin-hook
def validate_record(record: dict[str, Any]) -> None:
    from ...monkey_patches import patch_files, validate_selections
    from .patches import PATCH_ROOT

    record.setdefault("vision_device", None)
    vision_device = record.get("vision_device")
    if vision_device not in {None, "cpu"}:
        raise ValueError("vision_device must be 'cpu' when provided")
    for name, item in [(None, record), *(record.get("variants") or {}).items()]:
        label = f"variant '{name}' " if name is not None else ""
        if item.get("vision_device") not in {None, "cpu"}:
            raise ValueError(f"{label}vision_device must be 'cpu' when provided")
        if "inherit_monkey_patches" in item and not isinstance(item["inherit_monkey_patches"], bool):
            raise ValueError(f"{label}inherit_monkey_patches must be a boolean")
        if "vllm_patches" in item:
            raise ValueError(f"{label}vllm_patches is obsolete; run inference-manager migrate-config")
        blocked = {
            "INFERENCE_MANAGER_LAUNCH_KEY",
            "INFERENCE_MANAGER_PATCHES",
            DRAFT_LINEAR_BACKEND_ENV,
        }.intersection(item.get("launch_env") or {})
        if blocked:
            raise ValueError(
                f"{label}launch_env cannot override manager-owned {min(blocked)}"
            )
        if "monkey_patches" in item:
            item["monkey_patches"] = validate_selections(item["monkey_patches"])
            if all(isinstance(value, str) or Path(value.get("root", PATCH_ROOT)).is_absolute() for value in item["monkey_patches"]):
                patch_files(item["monkey_patches"], PATCH_ROOT)
    if vision_device == "cpu":
        record["args"].update(
            {
                "language-model-only": False,
                "enable-mm-embeds": True,
                "limit-mm-per-prompt": {"image": 0, "video": 0},
            }
        )


# audit: purpose=config.resolve; effects=pure; role=plugin-hook
def merge_variant(
    record: Mapping[str, Any], variant: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(record)
    if "vision_device" in variant:
        merged["vision_device"] = variant["vision_device"]
    merged["launch_env"] = {
        **(record.get("launch_env") or {}),
        **(variant.get("launch_env") or {}),
    }
    if not variant.get("inherit_monkey_patches", True):
        merged["monkey_patches"] = variant.get("monkey_patches", [])
        return merged
    if "monkey_patches" in variant:
        merged["monkey_patches"] = variant["monkey_patches"]
        if variant["monkey_patches"] == []:
            return merged
    return merge_record(record, merged)


# audit: purpose=config.resolve; effects=pure; role=plugin-hook
def merge_record(
    defaults: Mapping[str, Any], record: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(record)
    if "monkey_patches" in defaults or "monkey_patches" in record:
        from ...monkey_patches import validate_selections

        merged["monkey_patches"] = validate_selections([
            *(defaults.get("monkey_patches") or []),
            *(record.get("monkey_patches") or []),
        ])
    return merged


# audit: purpose=path.resolve; effects=filesystem; role=plugin-hook
def resolve_record_paths(record: Mapping[str, Any], base: Path) -> dict[str, Any]:
    from ...monkey_patches import validate_selections

    resolved = dict(record)
    if "vllm_patches" in record:
        raise ValueError("vllm_patches is obsolete; run inference-manager migrate-config")
    if "monkey_patches" in record:
        resolved["monkey_patches"] = [
            {**bundle, "root": str((base / Path(bundle["root"]).expanduser()).resolve())}
            if isinstance(bundle, Mapping) and "root" in bundle else bundle
            for bundle in validate_selections(record["monkey_patches"])
        ]
    return resolved


# audit: purpose=config.resolve; effects=pure; role=plugin-hook
def apply_load_overrides(
    record: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    managed = {
        **record,
        "args": dict(record.get("args") or {}),
        "launch_env": dict(record.get("launch_env") or {}),
    }
    if payload.get("debug_cuda"):
        managed["launch_env"].update(CUDA_DEBUG_ENV)
        managed["args"]["enable-logging-iteration-details"] = True
    kernels = payload.get("sanitize_kernels")
    if kernels is not None and not payload.get("sanitize_cuda"):
        raise ValueError("sanitize_kernels require sanitize_cuda")
    if payload.get("sanitize_cuda"):
        if kernels is not None and (
            not isinstance(kernels, list)
            or not kernels
            or any(
                not isinstance(name, str)
                or not name.strip()
                or "," in name
                or "\0" in name
                for name in kernels
            )
        ):
            raise ValueError(
                "sanitize_kernels must be a non-empty list of kernel-name substrings"
            )
        managed["launch_env"].update(CUDA_SANITIZER_ENV)
        if kernels:
            managed["launch_env"]["INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS"] = json.dumps(
                [name.strip() for name in kernels]
            )
        managed["args"]["enable-logging-iteration-details"] = True
    return managed


# audit: purpose=cli.parse; effects=state; role=internal
def _add_load_cli_arguments(parser: argparse.ArgumentParser) -> None:
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument(
        "--debug-cuda",
        action="store_true",
        help="Enable temporary CUDA diagnostics and capture the next crash",
    )
    diagnostics.add_argument(
        "--sanitize-cuda",
        action="store_true",
        help="Run under Compute Sanitizer memcheck and capture the next crash",
    )
    parser.add_argument(
        "--sanitize-kernel",
        action="append",
        default=[],
        metavar="SUBSTRING",
        help="Check kernels containing SUBSTRING; use narrow names and repeat as needed",
    )


# audit: purpose=cli.parse; effects=terminal; role=plugin-hook
def load_cli_payload(tokens: list[str]) -> tuple[dict[str, Any], bool, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    _add_load_cli_arguments(parser)
    args, remaining = parser.parse_known_args(tokens)
    if args.sanitize_kernel and not args.sanitize_cuda:
        raise SystemExit("--sanitize-kernel requires --sanitize-cuda")
    payload: dict[str, Any] = {}
    if args.debug_cuda:
        payload["debug_cuda"] = True
    if args.sanitize_cuda:
        payload["sanitize_cuda"] = True
        if args.sanitize_kernel:
            payload["sanitize_kernels"] = args.sanitize_kernel
    return payload, bool(args.debug_cuda or args.sanitize_cuda), remaining


# audit: purpose=request.prepare; effects=filesystem,network,state; role=plugin-hook
def prepare_request(
    payload: Mapping[str, Any], record: Mapping[str, Any]
) -> dict[str, Any]:
    if record.get("vision_device") != "cpu":
        return dict(payload)
    from .vision_cpu import encode_image

    rewritten_payload = dict(payload)
    messages = []
    for raw_message in payload.get("messages", []):
        message = dict(raw_message)
        content = message.get("content")
        if isinstance(content, list):
            rewritten = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_embeds":
                    raise ValueError(
                        "client-supplied image_embeds are not allowed with CPU vision"
                    )
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    rewritten.append(part)
                    continue
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if not isinstance(url, str):
                    raise ValueError("image_url must contain a URL")  # noqa: TRY004
                encoded = {
                    "type": "image_embeds",
                    "image_embeds": encode_image(str(record["load_target"]), url),
                }
                if "uuid" in part:
                    encoded["uuid"] = part["uuid"]
                rewritten.append(encoded)
            message["content"] = rewritten
        messages.append(message)
    if "messages" in payload:
        rewritten_payload["messages"] = messages
    return rewritten_payload


# audit: purpose=data.transform; effects=pure; role=internal
def _object(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    if not isinstance(value, str):
        raise BackendPluginError("backend arguments must be a JSON object")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise BackendPluginError("backend arguments must be a JSON object") from exc
    if not isinstance(parsed, dict):
        raise BackendPluginError("backend arguments must be a JSON object")
    return parsed


# audit: purpose=config.resolve; effects=state; role=internal
def _extract_draft_linear_backend(args: dict[str, Any]) -> str | None:
    speculative = args.get("speculative-config")
    if isinstance(speculative, str):
        speculative = _object(speculative)
    if not isinstance(speculative, dict) or "linear_backend" not in speculative:
        return None
    backend = speculative["linear_backend"]
    if not isinstance(backend, str) or not backend.strip():
        raise BackendPluginError(
            "speculative-config.linear_backend must be a non-empty string"
        )
    args["speculative-config"] = {
        key: value for key, value in speculative.items() if key != "linear_backend"
    }
    return backend.strip()


# audit: purpose=identity.hash; effects=filesystem; role=internal
def _patch_fingerprints(record: Mapping[str, Any]) -> list[dict[str, str | None]]:
    from ...monkey_patches import fingerprints, patch_files
    from .patches import PATCH_ROOT

    return fingerprints(patch_files(record.get("monkey_patches") or [], PATCH_ROOT))


# audit: purpose=config.resolve; effects=filesystem; role=plugin-hook
def prepare_launch(
    record: Mapping[str, Any], *, parking_enabled: bool
) -> dict[str, Any]:
    launch_env = dict(record.get("launch_env") or {})
    runtime_env = record.get("_runtime_env") or {}
    launch_env.setdefault(
        "VLLM_ENABLE_STARTUP_PLAN",
        str(runtime_env.get("VLLM_ENABLE_STARTUP_PLAN", "1")),
    )
    effective_env = dict(runtime_env)
    effective_env.update({str(key): str(value) for key, value in launch_env.items()})
    engine_env = {
        key: value
        for key, value in effective_env.items()
        if key in ENGINE_ENV_NAMES or key.startswith(ENGINE_ENV_PREFIXES)
    }
    managed = {
        **record,
        "args": dict(_object(record.get("args"))),
        "launch_env": launch_env,
        "_plugin_launch_fingerprint": {
            "patches": _patch_fingerprints(record),
            "engine_env": engine_env,
        },
    }
    if draft_backend := _extract_draft_linear_backend(managed["args"]):
        managed["launch_env"][DRAFT_LINEAR_BACKEND_ENV] = draft_backend
        managed["_plugin_launch_fingerprint"]["draft_linear_backend"] = draft_backend
    managed.pop("_config_dir", None)
    managed.pop("_runtime_env", None)
    if "offload_modes" in record:
        levels = [_offload_level(mode) for mode in record["offload_modes"]]
    else:
        level = int(record.get("sleep_level", 0) or 0)
        levels = [level] if parking_enabled and level else []
    if any(park_ineligible_reason(record, level) is None for level in levels):
        managed["args"]["enable-sleep-mode"] = True
        managed["launch_env"]["VLLM_SERVER_DEV_MODE"] = "1"
    patches = record.get("monkey_patches") or []
    if patches:
        from .patches import PATCH_ROOT

        managed["launch_env"]["INFERENCE_MANAGER_PATCHES"] = json.dumps([
            {"root": str(PATCH_ROOT), **({"paths": [bundle]} if isinstance(bundle, str) else bundle)} for bundle in patches
        ])
    return managed


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def resolve_environment(env: Mapping[str, str], config_dir: Path) -> dict[str, str]:
    import inference_manager
    from ...config import backend_paths, resolve_path

    child = dict(env)
    default_runtime = Path(backend_paths(config_dir, NAME, env)["runtime"])
    legacy_root = resolve_path(
        config_dir,
        env.get("INFERENCE_MANAGER_ROOT") or Path(inference_manager.__file__).resolve().parent.parent,
    )
    if (
        "INFERENCE_MANAGER_VLLM_RUNTIME_DIR" not in env
        and (config_dir / "models.yaml").is_file()
        and not (config_dir / "config.yaml").is_file()
        and not (default_runtime / "current.json").exists()
        and (legacy_root / ".venv").is_dir()
    ):
        child["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"] = str(legacy_root / ".venv")
    if not child.get("INFERENCE_MANAGER_VLLM_RUNTIME_DIR"):
        child["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"] = backend_paths(config_dir, NAME, env)[
            "runtime"
        ]
    return child


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def prepare_environment(env: Mapping[str, str]) -> dict[str, str]:
    import inference_manager
    from inference_manager.config import resolve_path

    child = dict(env)
    for setting, names in (("INFERENCE_MANAGER_CC", ("CC",)), ("INFERENCE_MANAGER_CXX", ("CXX", "CUDAHOSTCXX"))):
        if value := child.get(setting):
            compiler = str(resolve_path(Path(child.get("INFERENCE_MANAGER_CONFIG_DIR") or "."), value))
            child.update({name: compiler for name in names})
    child["INFERENCE_MANAGER_PACKAGE_DIR"] = str(Path(inference_manager.__file__).resolve().parent)
    for name in SUPERVISOR_ENV:
        child.pop(name, None)
    child["PYTHONNOUSERSITE"] = "1"
    runtime = Path(child["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"])
    adapter = runtime / "adapter"
    if adapter.is_dir():
        child["PYTHONPATH"] = str(adapter)
    if child.get("INFERENCE_MANAGER_VLLM_RECIPE") == "rocm":
        for key in ("CUDA_HOME", "CUDA_PATH", "TRITON_LIBCUDA_PATH", "TORCH_CUDA_ARCH_LIST", "FLASHINFER_CUDA_ARCH_LIST"):
            child.pop(key, None)
        return child
    cuda_home = child.get(
        "INFERENCE_MANAGER_VLLM_CUDA_HOME", child.get("INFERENCE_MANAGER_CUDA_HOME")
    )
    if cuda_home:
        cuda_home = str(
            resolve_path(Path(child.get("INFERENCE_MANAGER_CONFIG_DIR") or "."), cuda_home)
        )
    else:
        cuda_home = child.get("CUDA_HOME") or child.get("CUDA_PATH")
    if not cuda_home:
        cuda_home = next(
            (
                str(toolkit)
                for toolkit in runtime.glob("lib/python*/site-packages/nvidia/cu13")
                if (toolkit / "bin/nvcc").is_file()
            ),
            None,
        )
    if cuda_home:
        child["CUDA_HOME"] = child["CUDA_PATH"] = cuda_home
        cuda_bin = str(Path(cuda_home) / "bin")
        path = child.get("PATH", os.defpath).split(os.pathsep)
        child["PATH"] = os.pathsep.join(
            [cuda_bin, *(item for item in path if item != cuda_bin)]
        )
    libraries = sorted(runtime.glob("lib/python*/site-packages/nvidia/*/lib"))
    libraries.extend(runtime.glob("lib/python*/site-packages/torch/lib"))
    if libraries:
        child["LD_LIBRARY_PATH"] = os.pathsep.join(
            dict.fromkeys(
                [
                    *(str(path) for path in libraries),
                    *(child.get("LD_LIBRARY_PATH", "").split(os.pathsep)),
                ]
            )
        ).rstrip(os.pathsep)
    if child.get("INFERENCE_MANAGER_VLLM_RECIPE", "default") == "sm120":
        child.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        child.setdefault("FLASHINFER_CUDA_ARCH_LIST", "12.0")
    return child


# audit: purpose=config.validate; effects=pure; role=internal
def park_ineligible_reason(record: Mapping[str, Any], level: int) -> str | None:
    if level == 0:
        return None
    if level not in {1, 2}:
        raise ValueError("sleep level must be 0, 1, or 2")
    args = _object(record.get("args"))
    if (
        args.get("kv-offloading-size") is not None
        and args.get("kv-offloading-backend", "native") == "native"
    ):
        return "native KV offloading is incompatible with vLLM sleep/wake"
    if level == 2 and args.get("speculative-config") is not None:
        return "speculative level 2 sleep is not safely reloadable"
    if level == 2 and args.get("load-format", "auto") not in {
        "auto",
        "hf",
        "fastsafetensors",
        "instanttensor",
        "mistral",
        "npcache",
        "pt",
        "safetensors",
    }:
        return "level 2 sleep requires a reloadable checkpoint load format"
    return None


# audit: purpose=config.resolve; effects=pure; role=plugin-hook
def legacy_offload_modes(level: int) -> tuple[str, ...]:
    """Translate the legacy setting without assigning numbered modes in core."""
    if level == 0:
        return ()
    if isinstance(level, bool) or level not in SLEEP_LEVELS:
        raise ValueError("sleep_level must be 0, 1, or 2")
    return (f"sleep-{level}",)


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def migrate_environment(
    root: Path, config_dir: Path, env: Mapping[str, str]
) -> dict[str, str]:
    """Preserve the existing shared runtime before later installers change defaults."""
    del config_dir
    runtime = root / ".venv"
    if "INFERENCE_MANAGER_VLLM_RUNTIME_DIR" not in env and runtime.is_dir():
        return {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(runtime.resolve())}
    return {}


# audit: purpose=memory.budget; effects=pure; role=plugin-hook
def offload_modes(record, status):
    from ...contracts import OffloadMode, Resources

    return tuple(
        OffloadMode(
            name=f"sleep-{level}",
            retained=Resources(host_gib=_sleep_host_gib(record, status, level)),
            resume=Resources(),
            ineligible_reason=park_ineligible_reason(record, level),
        )
        for level in sorted(SLEEP_LEVELS)
    )


# audit: purpose=memory.budget; effects=pure; role=internal
def _sleep_host_gib(record, status, level: int) -> float | None:
    """Conservative launch-log estimate, including temporary level-2 buffer copies."""
    memory = status.get("memory_profile")
    weights = memory.get("weights_gib") if isinstance(memory, Mapping) else None
    if (
        not isinstance(weights, (int, float))
        or isinstance(weights, bool)
        or not math.isfinite(weights)
        or weights < 0
    ):
        return None
    args = _object(record.get("args"))
    if level == 2 and (args.get("cpu-offload-gb") or args.get("offload-group-size")):
        return None  # GPU loading logs do not cover pre-existing CPU buffers.
    workers = (
        args.get("tensor-parallel-size", 1),
        args.get("pipeline-parallel-size", 1),
        args.get("data-parallel-size-local", args.get("data-parallel-size", 1)),
    )
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in workers
    ):
        return None
    # Weight logs describe one worker; use the full parallel world if placement is unknown.
    copies = 2 if level == 2 else 1  # Native buffer.cpu().clone() briefly holds both.
    return float(weights) * math.prod(workers) * copies + 4.0


# audit: purpose=config.validate; effects=pure; role=internal
def _offload_level(mode: str) -> int:
    if mode not in OFFLOAD_MODES:
        raise ValueError(f"unsupported vLLM offload mode: {mode}")
    return int(mode.removeprefix("sleep-"))


# audit: purpose=lifecycle.offload; effects=network,gpu; role=plugin-hook
def offload(base_url, headers, record, mode):
    level = _offload_level(mode)
    if reason := park_ineligible_reason(record, level):
        raise ValueError(reason)
    park(base_url, headers, level)


# audit: purpose=lifecycle.resume; effects=filesystem,network,gpu; role=plugin-hook
def resume_offload(base_url, headers, record, mode):
    level = _offload_level(mode)
    if reason := park_ineligible_reason(record, level):
        raise ValueError(reason)
    resume(base_url, headers, level)


# audit: purpose=state.observe,time.wait; effects=network; role=internal
def _wait_until_sleeping(
    base_url: str,
    headers: Mapping[str, str],
    expected: bool,
    deadline: float,
    poll_interval: float,
) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"timed out waiting for vllm to {'sleep' if expected else 'wake'}"
            )
        response = native_request(
            "GET", base_url, "/is_sleeping", headers, timeout=min(5.0, remaining)
        )
        payload = response.json()
        sleeping = payload.get("is_sleeping") if isinstance(payload, Mapping) else None
        if not isinstance(sleeping, bool):
            raise RuntimeError("vllm sleep state response is invalid")  # noqa: TRY004
        if sleeping is expected:
            return
        time.sleep(min(poll_interval, remaining))


# audit: purpose=time.wait; effects=pure; role=internal
def _transition_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("vLLM sleep/wake transition timed out")
    return remaining


# audit: purpose=lifecycle.offload; effects=network,gpu; role=internal
def park(
    base_url: str,
    headers: Mapping[str, str] | None,
    level: int,
    *,
    timeout: float = 300.0,
    poll_interval: float = 0.1,
) -> None:
    if isinstance(level, bool) or level not in SLEEP_LEVELS:
        raise ValueError("sleep level must be 1 or 2")
    request_headers = headers or {}
    deadline = time.monotonic() + timeout
    native_request(
        "POST",
        base_url,
        "/sleep",
        request_headers,
        timeout=_transition_timeout(deadline),
        params={"level": level, "mode": "wait"},
    )
    _wait_until_sleeping(base_url, request_headers, True, deadline, poll_interval)


# audit: purpose=lifecycle.resume; effects=filesystem,network,gpu; role=internal
def resume(
    base_url: str,
    headers: Mapping[str, str] | None,
    level: int,
    *,
    timeout: float = 300.0,
    poll_interval: float = 0.1,
) -> None:
    if isinstance(level, bool) or level not in SLEEP_LEVELS:
        raise ValueError("sleep level must be 1 or 2")
    request_headers = headers or {}
    deadline = time.monotonic() + timeout
    if level == 1:
        native_request(
            "POST", base_url, "/wake_up", request_headers, timeout=_transition_timeout(deadline)
        )
    else:
        native_request(
            "POST",
            base_url,
            "/wake_up",
            request_headers,
            timeout=_transition_timeout(deadline),
            params={"tags": ["weights"]},
        )
        remaining = _transition_timeout(deadline)
        native_request(
            "POST",
            base_url,
            "/collective_rpc",
            request_headers,
            timeout=remaining,
            json={
                "method": "reload_weights",
                "args": [],
                "kwargs": {},
                "timeout": remaining,
            },
        )
        native_request(
            "POST",
            base_url,
            "/wake_up",
            request_headers,
            timeout=_transition_timeout(deadline),
            params={"tags": ["kv_cache"]},
        )
    _wait_until_sleeping(base_url, request_headers, False, deadline, poll_interval)


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _libcuda_path() -> str:
    for path in (
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "/usr/local/nvidia/lib64",
        "/usr/local/cuda/lib64",
    ):
        if os.path.exists(os.path.join(path, "libcuda.so.1")):
            return path
    return ""


# audit: purpose=process.launch,environment.resolve; effects=filesystem,state; role=plugin-hook
def wrap_command(command: list[str], env: dict[str, str]) -> list[str]:
    if env.get("INFERENCE_MANAGER_VLLM_RECIPE") != "rocm" and not env.get("TRITON_LIBCUDA_PATH") and (path := _libcuda_path()):
        env["TRITON_LIBCUDA_PATH"] = path
    sanitizer = Path(
        env.pop("INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN", "")
        or shutil.which("compute-sanitizer", path=env.get("PATH"))
        or "compute-sanitizer"
    )
    log_dir = Path(
        env.pop(
            "INFERENCE_MANAGER_LOG_DIR",
            str(Path(env.get("INFERENCE_MANAGER_CONFIG_DIR") or Path.home() / ".inference-manager") / "state/logs"),
        )
    )
    tensor_ops = env.pop("INFERENCE_MANAGER_COMPUTE_SANITIZER_TENSOR_OPS", "") == "1"
    if env.pop("INFERENCE_MANAGER_COMPUTE_SANITIZER", "") != "1":
        return command
    skip_args = []
    if calibration := env.get('INFERENCE_MANAGER_PREFILL_CALIBRATION'):
        ready = Path(calibration + '.ready')
        if not ready.exists():
            return command
        measured = json.loads(ready.read_text())
        count = measured['launches']
        if type(count) is not int or count <= 0 or count != len(measured['calls']):
            raise RuntimeError('invalid measured sanitizer launch count')
        skip_args = ['--launch-skip', str(count)]
    if not sanitizer.is_file():
        raise RuntimeError(f"compute-sanitizer not found: {sanitizer}")
    raw_filters = env.pop("INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS", "")
    try:
        filters = json.loads(raw_filters) if raw_filters else []
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS must be a JSON list"
        ) from exc
    if not isinstance(filters, list) or any(
        not isinstance(name, str) or not name or "," in name or "\0" in name
        for name in filters
    ):
        raise RuntimeError(
            "INFERENCE_MANAGER_COMPUTE_SANITIZER_KERNELS must be a JSON list of names"
        )
    log_name = (f"compute-sanitizer.{time.time_ns()}.{os.getpid()}.log"
                if tensor_ops else "compute-sanitizer.log")
    log_path = log_dir / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not tensor_ops:
        log_path.unlink(missing_ok=True)
    filter_args = [
        item
        for name in filters
        for item in ("--kernel-name", f"kernel_substring={name}")
    ]
    return [
        str(sanitizer),
        "--tool",
        "memcheck",
        "--target-processes",
        "all",
        "--error-exitcode",
        "86",
        "--print-limit",
        "100",
        "--show-backtrace",
        "yes",
        "--log-file",
        str(log_path),
        *(["--check-tensor-ops", "yes"] if tensor_ops else []),
        *filter_args,
        *skip_args,
        *command,
    ]


# audit: purpose=data.transform; effects=pure; role=internal
def _size_to_gib(value: str, unit: str) -> float:
    size = float(value)
    return size / 1024 if unit.lower() == "mib" else size


# audit: purpose=metrics.parse; effects=pure; role=internal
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
    if match := re.search(
        r"estimated maximum model length is (?P<max_len>[0-9]+)", line
    ):
        memory["estimated_max_model_len"] = int(match.group("max_len"))
    match = re.search(
        r"Memory profiling takes (?P<seconds>[0-9.]+) seconds\. Total non KV cache memory: "
        r"(?P<non_kv>[0-9.]+)GiB; torch peak memory increase: (?P<torch_peak>[0-9.]+)GiB; "
        r"non-torch forward increase memory: (?P<non_torch>[0-9.]+)GiB; weights memory: "
        r"(?P<weights>[0-9.]+)GiB\.",
        line,
    )
    if match:
        memory.update(
            profile_seconds=float(match.group("seconds")),
            non_kv_cache_gib=float(match.group("non_kv")),
            torch_peak_gib=float(match.group("torch_peak")),
            non_torch_gib=float(match.group("non_torch")),
            weights_gib=float(match.group("weights")),
        )
    if match := re.search(r"Available KV cache memory: (?P<kv>[0-9.]+) GiB", line):
        memory["available_kv_cache_gib"] = float(match.group("kv"))
        memory["allocated_kv_cache_gib"] = float(match.group("kv"))
    if match := re.search(
        r"Graph capturing finished in (?P<seconds>[0-9.]+) secs, took (?P<graph>[0-9.]+) GiB",
        line,
    ):
        memory["cuda_graph_seconds"] = float(match.group("seconds"))
        memory["cuda_graph_gib"] = float(match.group("graph"))
    if match := re.search(
        r"CUDA graph pool memory: (?P<actual>[0-9.]+) GiB \(actual\), (?P<estimated>[0-9.]+) GiB \(estimated\)",
        line,
    ):
        memory["cuda_graph_gib"] = float(match.group("actual"))
        memory["cuda_graph_estimated_gib"] = float(match.group("estimated"))
    if match := re.search(r"Model loading took (?P<weights>[0-9.]+) GiB", line):
        memory["weights_gib"] = float(match.group("weights"))
    if match := re.search(
        r"Add (?P<layers>[0-9]+) padding layers, may waste at most (?P<percent>[0-9.]+)% KV cache memory",
        line,
    ):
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
        for key, value, unit in (
            ("failed_allocation_gib", "attempt", "attempt_unit"),
            ("free_at_oom_gib", "free", "free_unit"),
            ("process_memory_at_oom_gib", "process", "process_unit"),
            ("pytorch_allocated_gib", "allocated", "allocated_unit"),
            ("pytorch_reserved_gib", "reserved", "reserved_unit"),
        ):
            memory[key] = _size_to_gib(match.group(value), match.group(unit))
    return memory


# audit: purpose=errors.handle; effects=pure; role=internal
def fatal_error_from_log(line: str) -> str | None:
    lower = line.lower()
    if (
        "failed to load model - not enough gpu memory" in lower
        or "cuda out of memory" in lower
    ):
        return "CUDA out of memory while loading model"
    if "kv cache is needed" in lower and "available kv cache memory" in lower:
        return "not enough KV cache memory for configured context"
    if "engine core initialization failed" in lower:
        return "engine core initialization failed"
    return None


# audit: purpose=errors.handle; effects=pure; role=plugin-hook
def error_excerpt_from_lines(lines: list[str], limit: int = 80) -> str:
    cleaned = [line.rstrip() for line in lines if line.strip()]
    if not cleaned:
        return ""
    traceback_indexes = [
        index
        for index, line in enumerate(cleaned)
        if "Traceback (most recent call last)" in line
    ]
    candidates = [
        cleaned[start : traceback_indexes[position + 1]]
        if position + 1 < len(traceback_indexes)
        else cleaned[start:]
        for position, start in enumerate(traceback_indexes)
    ]
    exception_pattern = re.compile(
        r"(?:AssertionError|ImportError|KeyError|NotImplementedError|RuntimeError|"
        r"KeyboardInterrupt|TypeError|ValueError|torch\.\w*Error):"
    )
    generic = "RuntimeError: Engine core initialization failed."

    # audit: purpose=errors.handle; effects=pure; role=callback
    def score(candidate: list[str]) -> tuple[int, int]:
        text = "\n".join(candidate)
        terminal = any(
            exception_pattern.search(line) and generic not in line for line in candidate
        )
        return (100 if "EngineCore" in text else 0, 20 if terminal else 0)

    complete = [candidate for candidate in candidates if score(candidate)[1]]
    if complete:
        excerpt = max(complete, key=score)
    else:
        indexes = [
            index
            for index, line in enumerate(cleaned)
            if exception_pattern.search(line) and generic not in line
        ]
        if not indexes:
            return ""
        excerpt = cleaned[max(0, indexes[-1] - 8) :]
    while excerpt and generic in excerpt[-1]:
        excerpt.pop()
    return "\n".join(excerpt[-limit:]).strip()


# audit: purpose=metrics.parse,process.observe; effects=pure; role=internal
def stage_from_log(line: str) -> str | None:
    lower = line.lower()
    if "but not documented. make sure to add it to the docstring" in lower:
        return None
    if fatal_error_from_log(line):
        return "failed"
    patterns = (
        ("applying persisted startup plan", "compiling model"),
        ("skipped memory profiling", "allocating KV cache"),
        ("initializing a v1 llm engine", "initializing engine"),
        ("model loading took", "profiling memory"),
        ("memory profiling takes", "allocating KV cache"),
        ("available kv cache memory", "capturing CUDA graphs"),
        ("graph capturing finished", "starting API server"),
        ("loading safetensors checkpoint shards", "loading checkpoint shards"),
        ("loading weights took", "profiling memory"),
        ("torch.compile takes", "capturing CUDA graphs"),
        ("cudagraph capturing", "capturing CUDA graphs"),
        ("starting vllm api server", "starting API server"),
    )
    for pattern, stage in patterns:
        if pattern in lower:
            return stage
    if "init engine" in lower or "engine initialization" in lower:
        return "initializing engine"
    if "uvicorn running" in lower or "application startup complete" in lower:
        return "API server running"
    if " warning " not in lower and (
        re.search(r"\berror\b", lower) or "traceback (most recent call last)" in lower
    ):
        return "backend emitted an error"
    return None


# audit: purpose=metrics.parse,process.observe; effects=pure; role=plugin-hook
def parse_log(line: str) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    if memory := parse_memory_line(line):
        updates["memory_profile"] = memory
    if stage := stage_from_log(line):
        updates["stage"] = stage
    if fatal := fatal_error_from_log(line):
        updates.update(stage="failed", fatal_error=fatal)
    return updates


# audit: purpose=metrics.parse,metrics.aggregate; effects=pure; role=plugin-hook
def metrics(text: str, model: str) -> dict[str, Any]:
    prefill_tokens = prometheus_sum(
        text, "vllm:request_prefill_kv_computed_tokens_sum", model
    )
    prefill_seconds = prometheus_sum(
        text, "vllm:request_prefill_time_seconds_sum", model
    )
    generation_tokens = prometheus_sum(text, "vllm:generation_tokens_total", model)
    completed_requests = prometheus_sum(
        text, "vllm:request_decode_time_seconds_count", model
    )
    decode_seconds = prometheus_sum(text, "vllm:request_decode_time_seconds_sum", model)
    drafts = prometheus_sum(text, "vllm:spec_decode_num_drafts_total", model)
    draft_tokens = prometheus_sum(
        text, "vllm:spec_decode_num_draft_tokens_total", model
    )
    accepted_tokens = prometheus_sum(
        text, "vllm:spec_decode_num_accepted_tokens_total", model
    )
    result: dict[str, Any] = {
        "prefill_tokens": prefill_tokens,
        "prefill_seconds": prefill_seconds,
        "generation_tokens": generation_tokens,
        "completed_requests": completed_requests,
        "decode_tokens": max(0.0, generation_tokens - completed_requests),
        "decode_seconds": decode_seconds,
        "drafts": drafts,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted_tokens,
        "accepted_per_position": prometheus_sum_by_position(
            text, "vllm:spec_decode_num_accepted_tokens_per_pos_total", model
        ),
    }
    optional = {
        "kv_cache_usage": "vllm:kv_cache_usage_perc",
        "cpu_kv_busy": "vllm:kv_offload_cpu_cache_usage_perc",
        "cpu_kv_read": "vllm:kv_offload_cpu_cache_read_usage_perc",
        "cpu_kv_write": "vllm:kv_offload_cpu_cache_write_usage_perc",
        "kv_load_bytes": "vllm:kv_offload_load_bytes_total",
        "kv_store_bytes": "vllm:kv_offload_store_bytes_total",
    }
    for key, metric in optional.items():
        samples = prometheus_samples(text, metric, model)
        if samples:
            result[key] = (
                sum(value for _, value in samples)
                if key.endswith("_bytes")
                else max(value for _, value in samples)
            )
    capacities = [
        int(labels["kv_cache_size_tokens"])
        for labels, _ in prometheus_samples(text, "vllm:cache_config_info", model)
        if labels.get("kv_cache_size_tokens", "").isdigit()
    ]
    if capacities:
        result["kv_cache_tokens"] = float(max(capacities))
    return result


# audit: purpose=ui.format; effects=pure; role=plugin-hook
def info(payload: dict, text: str) -> list[str]:
    """Compact cache summary from launch measurements and native metrics."""
    launch = payload.get('backend_launch_status') or {}
    record = payload.get('record') or {}
    memory = launch.get('memory_profile') or {}
    args = launch.get('args') or record.get('args') or {}
    model = (launch.get('served_names') or [record.get('name')])[0]
    values = metrics(text, model)
    total = memory.get('allocated_kv_cache_gib') or memory.get('available_kv_cache_gib')
    usage = values.get('kv_cache_usage')
    tokens = values.get('kv_cache_tokens')
    if total is not None and usage is not None:
        line = f'GPU KV cache: {total * usage:.2f}/{total:.2f} GiB active ({usage * 100:.1f}%)'
    elif total is not None:
        line = f'GPU KV cache: {total:.2f} GiB total (live occupancy unavailable)'
    elif usage is not None:
        line = f'GPU KV cache: {usage * 100:.1f}% active (total unavailable)'
    else:
        line = 'GPU KV cache: unavailable'
    if tokens is not None:
        line += f'; capacity {int(tokens):,} tokens'
    lines = [line]
    cpu = float(args.get('kv-offloading-size') or 0)
    if cpu <= 0:
        return lines + ['CPU KV offload: disabled']
    line = f'CPU KV offload: {cpu:.2f} GiB configured (resident occupancy unavailable)'
    if tokens is not None and total and total > 0:
        line += f'; capacity ~{round(tokens * cpu / total):,} tokens'
    lines.append(line)
    busy, read, write = (values.get(key) for key in ('cpu_kv_busy', 'cpu_kv_read', 'cpu_kv_write'))
    if busy is not None:
        line = f'CPU transfer pressure: {cpu * busy:.2f} GiB pinned ({busy * 100:.1f}%'
        if read is not None and write is not None:
            line += f'; read {read * 100:.1f}%, write {write * 100:.1f}%'
        lines.append(line + ')')
    loaded, stored = values.get('kv_load_bytes'), values.get('kv_store_bytes')
    if loaded is not None or stored is not None:
        lines.append(f'KV transferred: {(stored or 0) / 2**30:.2f} GiB GPU→CPU, {(loaded or 0) / 2**30:.2f} GiB CPU→GPU')
    return lines


# audit: purpose=metrics.parse; effects=pure; role=plugin-hook
def monitor_line(line: str) -> dict[str, str | float | int | None] | None:
    match = _MONITOR_RE.search(line)
    if not match:
        return None
    values = match.groupdict()
    return {
        "time": values["time"],
        "prefill": float(values["prefill"]),
        "generation": float(values["generation"]),
        "active": int(values["active"]),
        "queued": int(values["queued"]),
        "gpu_kv_usage": float(values["gpu_kv_usage"]),
        "prefix_hit": float(values["prefix_hit"]) if values["prefix_hit"] is not None else None,
    }
