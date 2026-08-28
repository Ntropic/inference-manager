from __future__ import annotations

import json
import subprocess
from pathlib import Path

from llm_control.config import (
    config_environment,
    find_config_dir,
    resolve_huggingface_token,
    resolve_path,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = find_config_dir()
ENV = config_environment(CONFIG_DIR)
RUNTIME_VENV = ROOT / ".venv"
HF_CACHE_DIR = resolve_path(CONFIG_DIR, ENV.get("LLM_CONTROL_HF_CACHE_DIR", "hf-cache"))
STATUS_FILE = resolve_path(
    CONFIG_DIR,
    ENV.get("LLM_CONTROL_STATUS_FILE", "state/backend-status.json"),
)
LOG_DIR = resolve_path(CONFIG_DIR, ENV.get("LLM_CONTROL_LOG_DIR", "state/logs"))


def read_control_url() -> str:
    host = ENV.get("LLM_CONTROL_HOST", "127.0.0.1")
    port = ENV.get("LLM_CONTROL_PORT", "8000")
    return f"http://{host}:{port}"


def public_headers() -> dict[str, str]:
    key = ENV.get("LLM_CONTROL_PUBLIC_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def huggingface_token() -> str | bool | None:
    return resolve_huggingface_token(ENV)


def runtime_versions() -> dict[str, str] | None:
    python = RUNTIME_VENV / "bin" / "python"
    if not python.exists():
        return None
    names = (
        "vllm",
        "torch",
        "flashinfer-python",
        "flashinfer-cubin",
        "nvidia-cuda-runtime",
        "nvidia-cuda-nvcc",
        "nvidia-cuda-crt",
        "nvidia-cuda-cccl",
        "nvidia-nvvm",
        "huggingface-hub",
        "requests",
        "pyyaml",
        "questionary",
    )
    code = (
        "import json; from importlib.metadata import PackageNotFoundError, version; "
        f"names={names!r}; out={{}}; "
        "\nfor name in names:\n"
        " try: out[name]=version(name)\n"
        " except PackageNotFoundError: out[name]='missing'\n"
        "print(json.dumps(out))"
    )
    completed = subprocess.run(
        [str(python), "-c", code], capture_output=True, text=True, check=False
    )
    if completed.returncode:
        return None
    return json.loads(completed.stdout)


def expected_runtime_versions() -> dict[str, str]:
    from llm_control.dependencies import pinned_versions

    group = "vllm" if (RUNTIME_VENV / ".vllm-install").is_file() else "core"
    return pinned_versions(group)
