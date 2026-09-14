"""Install ComfyUI and custom-node requirements into a staged environment."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from ...runtime import checkout_source, python_executable, read_json_object
from .. import BackendPluginError

DEFAULT_REPOSITORY = "https://github.com/Comfy-Org/ComfyUI.git"
DEFAULT_REF = "master"
STATE_FILE = "comfy-install.json"
BASE_PACKAGES = "comfy-base-packages.json"


# audit: purpose=process.launch; effects=process,unknown; role=internal
def _run(command, env, *, cwd=None, capture=False):
    return subprocess.run(
        command, check=True, env=env, cwd=cwd, text=True, capture_output=capture
    )


# audit: purpose=dependencies.inspect; effects=filesystem,process; role=internal
def _freeze(uv: str, python: Path, env: dict[str, str]) -> dict[str, str]:
    result = _run([uv, "pip", "freeze", "--python", str(python)], env, capture=True)
    packages = {}
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([\w.-]+)(?:==|\s*@)", line)
        key = re.sub(r"[-_.]+", "-", match[1]).lower() if match else line
        packages[key] = line
    return packages


# audit: purpose=state.read; effects=filesystem; role=internal
def _previous_state(env: dict[str, str]) -> tuple[Path | None, Path | None, dict]:
    previous_source = (
        Path(value)
        if (value := env.get("INFERENCE_MANAGER_COMFYUI_PREVIOUS_SOURCE_DIR"))
        else None
    )
    previous_runtime = (
        Path(value)
        if (value := env.get("INFERENCE_MANAGER_COMFYUI_PREVIOUS_RUNTIME_DIR"))
        else None
    )
    state = previous_runtime / STATE_FILE if previous_runtime else None
    return (
        previous_source,
        previous_runtime,
        json.loads(state.read_text(encoding="utf-8"))
        if state and state.is_file()
        else {},
    )


# audit: purpose=config.write; effects=filesystem,process; role=internal
def _native_storage(
    runtime: Path,
    source: Path,
    env: dict[str, str],
    previous_source: Path | None,
    previous_state: dict,
) -> dict:
    if configured := env.get("INFERENCE_MANAGER_COMFYUI_DATA_DIR"):
        base = Path(configured)
    elif previous_state.get("data_directory"):
        base = Path(previous_state["data_directory"])
    elif previous_source:
        base = previous_source
    else:
        base = source.parent.parent / "data"
    base = Path(os.path.abspath(base))
    # Ask the selected version for its native model categories; no runtime import
    # or accelerator initialization takes place in the manager.
    query = "import json, folder_paths; print(json.dumps({name: paths for name, (paths, _) in folder_paths.folder_names_and_paths.items()}))"
    paths = json.loads(
        _run(
            [str(python_executable(runtime)), "-c", query],
            env,
            cwd=source,
            capture=True,
        ).stdout
    )
    model_paths = {}
    for name, directories in paths.items():
        relocated = []
        for directory in directories:
            try:
                relative = Path(directory).relative_to(source / "models")
            except ValueError:
                continue
            relocated.append(str(base / "models" / relative))
        if relocated:
            model_paths[name] = "\n".join(relocated)
    (runtime / "comfy-model-paths.yaml").write_text(
        yaml.safe_dump({"inference_manager": model_paths}, sort_keys=False), encoding="utf-8"
    )
    native_configs = list(previous_state.get("extra_model_paths") or [])
    if (
        previous_source
        and (native_config := previous_source / "extra_model_paths.yaml").is_file()
    ):
        native_configs.append(str(native_config))
    return {
        "data_directory": str(base),
        "source": str(source),
        "extra_model_paths": list(dict.fromkeys(native_configs)),
    }


# audit: purpose=runtime.install; effects=filesystem,network,process,terminal; role=plugin-hook
def install_runtime(runtime: Path, source: Path, env: dict[str, str]) -> None:
    if env.get("INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND", "").startswith("rocm") and platform.system() != "Linux":
        raise BackendPluginError("the managed ComfyUI ROCm recipe currently requires Linux")
    uv = shutil.which("uv", path=env.get("PATH"))
    if uv is None:
        raise BackendPluginError("uv is required to install ComfyUI")
    project = Path(read_json_object(runtime / 'resolution.json').get('recipe') or Path(__file__).parent)
    previous_source, previous_runtime, previous_state = _previous_state(env)
    repository = env.get("INFERENCE_MANAGER_COMFYUI_REPOSITORY") or DEFAULT_REPOSITORY
    ref = (
        env.get("INFERENCE_MANAGER_COMFYUI_COMMIT")
        or env.get("INFERENCE_MANAGER_COMFYUI_REF")
        or DEFAULT_REF
    )
    revision = checkout_source(repository, ref, source, env=env)
    if previous_source:
        custom_nodes = previous_source / "custom_nodes"
        if custom_nodes.is_dir():
            shutil.copytree(
                custom_nodes,
                source / "custom_nodes",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", ".venv"),
            )
    requirements = source / "requirements.txt"
    if not requirements.is_file():
        raise BackendPluginError(f"ComfyUI requirements.txt is missing: {source}")
    constraints = runtime / "comfy-constraints.txt"
    _run(
        [
            uv,
            "export",
            "--quiet",
            "--frozen",
            "--project",
            str(project),
            "--group",
            "comfyui",
            "--no-emit-project",
            "--no-hashes",
            "--format",
            "requirements-txt",
            "--output-file",
            str(constraints),
        ],
        env,
    )
    command = [
        uv,
        "pip",
        "install",
        "--python",
        str(python_executable(runtime)),
        "--torch-backend",
        env.get("INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND") or "auto",
        "--constraints",
        str(constraints),
        "--requirement",
        str(requirements),
    ]
    if (source / "manager_requirements.txt").is_file():
        command.extend(["--requirement", str(source / "manager_requirements.txt")])
    _run(command, env, cwd=source)
    baseline = _freeze(uv, python_executable(runtime), env)
    (runtime / BASE_PACKAGES).write_text(
        json.dumps(baseline, sort_keys=True) + "\n", encoding="utf-8"
    )
    custom_arguments = []
    for node in (
        sorted((source / "custom_nodes").iterdir())
        if (source / "custom_nodes").is_dir()
        else ()
    ):
        if (
            not node.is_dir()
            or node.name.startswith(".")
            or node.name.endswith(".disabled")
        ):
            continue
        if (node / "requirements.txt").is_file():
            custom_arguments.extend(["--requirement", str(node / "requirements.txt")])
        if (node / "pyproject.toml").is_file():
            custom_arguments.extend(["--editable", str(node)])
    previous_python = python_executable(previous_runtime) if previous_runtime else None
    if (not previous_python or not previous_python.is_file()) and env.get(
        "INFERENCE_MANAGER_COMFYUI_PYTHON"
    ):
        executable = shutil.which(
            env["INFERENCE_MANAGER_COMFYUI_PYTHON"], path=env.get("PATH")
        )
        previous_python = Path(executable) if executable else None
    if (not previous_python or not previous_python.is_file()) and previous_source:
        previous_python = python_executable(previous_source / ".venv")
    if previous_python and previous_python.is_file():
        inventory = previous_runtime / BASE_PACKAGES if previous_runtime else None
        old_baseline = (
            json.loads(inventory.read_text(encoding="utf-8"))
            if inventory and inventory.is_file()
            else {}
        )
        preserved = [
            line
            for name, line in _freeze(uv, previous_python, env).items()
            if old_baseline.get(name) != line
        ]
        if previous_source:
            preserved = [
                line.replace(
                    str(previous_source / "custom_nodes"), str(source / "custom_nodes")
                ).replace(
                    (previous_source / "custom_nodes").as_uri(),
                    (source / "custom_nodes").as_uri(),
                )
                for line in preserved
            ]
        if preserved:
            extra = runtime / "comfy-preserved-requirements.txt"
            extra.write_text("\n".join(preserved) + "\n", encoding="utf-8")
            custom_arguments.extend(["--requirement", str(extra)])
    if custom_arguments:
        # Resolve core and all custom requirements together. A conflict stops
        # this generation; the caller leaves the current installation active.
        _run([*command, *custom_arguments], env, cwd=source)
    state = _native_storage(runtime, source, env, previous_source, previous_state)
    state["commit"] = revision
    state["torch_backend"] = env.get("INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND") or "auto"
    state["cpu_only"] = (
        state["torch_backend"] == "cpu"
        or _run(
            [
                str(python_executable(runtime)),
                "-c",
                "import torch; print(not (torch.version.cuda or torch.version.hip or (hasattr(torch.backends, 'mps') and torch.backends.mps.is_built()) or (hasattr(torch, 'xpu') and getattr(torch.xpu, '_is_compiled', lambda: False)())))",
            ],
            env,
            capture=True,
        ).stdout.strip()
        == "True"
    )
    (runtime / STATE_FILE).write_text(
        json.dumps(state, sort_keys=True) + "\n", encoding="utf-8"
    )


# audit: purpose=runtime.verify; effects=filesystem,process,terminal; role=plugin-hook
def verify_runtime(runtime: Path, source: Path, env: dict[str, str]) -> None:
    from ...dependencies import verify_venv

    if not (source / "main.py").is_file():
        raise BackendPluginError(f"ComfyUI main.py is missing: {source}")
    verify_venv(
        runtime,
        {},
        imports=("torch", "torchvision", "torchaudio", "aiohttp", "safetensors", "comfy.cli_args"),
        env=env,
        cwd=source,
    )
    python = str(python_executable(runtime))
    if env.get("INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND", "").startswith("rocm"):
        _run([python, "-c", "import torch; assert torch.version.hip, 'ROCm PyTorch build required'"], env, cwd=source)
    _run(
        [
            python,
            "-c",
            "from comfy_cli.workflow_to_api import convert_ui_to_api",
        ],
        env,
        cwd=source,
    )
    _run([python, str(source / "main.py"), "--help"], env, cwd=source)


# audit: purpose=config.resolve; effects=filesystem; role=shared-helper
def native_storage_args(runtime: Path, args) -> list[str]:
    marker = runtime / STATE_FILE
    if not marker.is_file():
        return []
    state = json.loads(marker.read_text(encoding="utf-8"))
    base = Path(state["data_directory"])
    if isinstance(args, str):
        args = json.loads(args)
    declared = set(args) if isinstance(args, dict) else set()
    output = ["--cpu"] if state.get("cpu_only") and "cpu" not in declared else []
    if "base-directory" not in declared:
        for name in ("input", "output", "user", "temp"):
            if f"{name}-directory" not in declared:
                output.extend([f"--{name}-directory", str(base / name)])
        output.extend(
            ["--extra-model-paths-config", str(runtime / "comfy-model-paths.yaml")]
        )
    for path in state.get("extra_model_paths", ()):
        output.extend(["--extra-model-paths-config", path])
    return output
