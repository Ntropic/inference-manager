from __future__ import annotations

import sys
import time
from collections.abc import Mapping
from pathlib import Path

from inference_manager.config import (
    config_candidates,
    config_path,
    config_environment,
    find_config_dir,
    huggingface_cache_dir,
    resolve_huggingface_token,
    resolve_path,
)


ROOT = Path(__file__).resolve().parents[2]
try:
    CONFIG_DIR = find_config_dir()
except FileNotFoundError:
    CONFIG_DIR = config_candidates()[0]
ENV = config_environment(CONFIG_DIR)
RUNTIME_VENV = Path(sys.prefix)
HF_CACHE_DIR = huggingface_cache_dir(CONFIG_DIR, ENV)
STATUS_FILE = resolve_path(
    CONFIG_DIR,
    ENV.get("INFERENCE_MANAGER_STATUS_FILE", "state/backend-status.json"),
)
LOG_DIR = resolve_path(CONFIG_DIR, ENV.get("INFERENCE_MANAGER_LOG_DIR", "state/logs"))


# audit: purpose=config.resolve; effects=pure; role=shared-helper
def read_control_url(env: Mapping[str, str] | None = None) -> str:
    env = ENV if env is None else env
    host = env.get("INFERENCE_MANAGER_HOST", "127.0.0.1")
    port = env.get("INFERENCE_MANAGER_PORT", "8000")
    return f"http://{host}:{port}"


# audit: purpose=auth.check; effects=pure; role=shared-helper
def public_headers(env: Mapping[str, str] | None = None) -> dict[str, str]:
    key = (ENV if env is None else env).get("INFERENCE_MANAGER_PUBLIC_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


# audit: purpose=auth.check; effects=pure; role=shared-helper
def huggingface_token() -> str | bool | None:
    return resolve_huggingface_token(ENV)


# audit: purpose=dependencies.inspect; effects=filesystem,process; role=shared-helper
def runtime_versions() -> dict[str, str] | None:
    from inference_manager.dependencies import installed_versions
    from inference_manager.runtime import python_executable

    python = python_executable(RUNTIME_VENV)
    if not python.exists():
        return None
    try:
        return installed_versions(python, expected_runtime_versions())
    except (OSError, RuntimeError):
        return None


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def expected_runtime_versions() -> dict[str, str]:
    from inference_manager.dependencies import pinned_versions

    return pinned_versions("core")


# audit: purpose=http.request; effects=network; role=shared-helper
def public_request(
    method: str, path: str, *, env=None, base_url: str | None = None,
    timeout: float = 10, **kwargs,
):
    from inference_manager.backends import native_request

    return native_request(
        method, read_control_url(env) if base_url is None else base_url, path,
        public_headers(env), timeout=timeout, **kwargs,
    )


# audit: purpose=http.request; effects=network; role=shared-helper
def send_completion(
    base_url: str, model: str, prompt: str, max_tokens: int,
    temperature: float | None, *, env=None,
) -> tuple[dict, float]:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    started = time.perf_counter()
    response = public_request(
        "POST", "/v1/completions", base_url=base_url,
        env=env, json=body, timeout=600,
    )
    elapsed = time.perf_counter() - started
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("completion endpoint returned a non-object response")
    return payload, elapsed


# audit: purpose=process.launch; effects=pure; role=shared-helper
def manager_command(*args: str, python: str | Path | None = None) -> list[str]:
    return [str(python or sys.executable), "-m", "inference_manager.cli.main", *args]


# audit: purpose=catalog.manage; effects=filesystem; role=shared-helper
def local_registry(config_dir: Path, *, env=None, cache_root=None, backends=None):
    from inference_manager.registry import Registry

    if cache_root is None:
        cache_root = huggingface_cache_dir(
            config_dir, config_environment(config_dir) if env is None else env,
        )
    return Registry(config_path(config_dir), cache_root, backends=backends)
