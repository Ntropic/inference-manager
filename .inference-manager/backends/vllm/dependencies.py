"""Isolated vLLM recipes, adapter deployment and native import verification."""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Mapping
from pathlib import Path

RUNTIME_IMPORTS = ("vllm", "torch", "flashinfer")


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def adapter_package(runtime: Path) -> Path:
    """Keep installed adapters usable across the manager's package rename."""
    adapter = runtime / "adapter"
    current = adapter / "inference_manager"
    legacy = adapter / "llm_control"
    return legacy if not current.is_dir() and legacy.is_dir() else current


# audit: purpose=path.resolve; effects=pure; role=plugin-hook
def runtime_project(env: Mapping[str, str]) -> Path:
    recipe = env.get("INFERENCE_MANAGER_VLLM_RECIPE", "default")
    project = Path(__file__).parent
    if recipe == "default":
        return project
    if recipe in {"sm120", "rocm"}:
        if recipe == "rocm" and (platform.system() != "Linux" or platform.machine() != "x86_64"):
            raise ValueError("the vLLM ROCm recipe requires Linux x86_64")
        return project / "recipes" / recipe
    raise ValueError("INFERENCE_MANAGER_VLLM_RECIPE must be 'default', 'sm120' or 'rocm'")


# audit: purpose=dependencies.inspect; effects=filesystem; role=shared-helper
def recipe_versions(env: Mapping[str, str]) -> dict[str, str]:
    from ...dependencies import project_dependencies, requirement_versions
    from ...runtime import read_json_object

    if runtime := env.get('INFERENCE_MANAGER_VLLM_RUNTIME_DIR'):
        metadata = read_json_object(Path(runtime) / 'resolution.json')
        if metadata:
            return metadata.get('installed') or metadata['requirements']
    return requirement_versions(project_dependencies(runtime_project(env) / "pyproject.toml"))


# audit: purpose=runtime.install; effects=filesystem; role=plugin-hook
def install_runtime(runtime: Path, source: Path, env: Mapping[str, str]) -> None:
    del source
    from inference_manager.runtime import install_adapter

    install_adapter(runtime)
    if env.get("INFERENCE_MANAGER_VLLM_RECIPE", "default") != "rocm":
        for toolkit in runtime.glob("lib/python*/site-packages/nvidia/cu13"):
            links = {toolkit / "lib64": Path("lib")}
            for name in ("libcudart", "libnvrtc"):
                if (toolkit / "lib" / f"{name}.so.13").is_file():
                    links[toolkit / "lib" / f"{name}.so"] = Path(f"{name}.so.13")
            builtins = sorted((toolkit / "lib").glob("libnvrtc-builtins.so.13.*"))
            if builtins:
                links[toolkit / "lib" / "libnvrtc-builtins.so"] = Path(
                    builtins[-1].name
                )
            for link, target in links.items():
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(target, target_is_directory=link.name == "lib64")
    (runtime / ".inference-manager-vllm.json").write_text(
        json.dumps({"recipe": env.get("INFERENCE_MANAGER_VLLM_RECIPE", "default")}) + "\n",
        encoding="utf-8",
    )


# audit: purpose=environment.resolve; effects=filesystem; role=plugin-hook
def activate_environment(
    runtime: Path, source: Path, env: Mapping[str, str]
) -> dict[str, str]:
    del source
    child = dict(env)
    marker = runtime / ".inference-manager-vllm.json"
    if not marker.exists():
        marker = runtime / ".llm-control-vllm.json"
    if marker.is_file():
        child["INFERENCE_MANAGER_VLLM_RECIPE"] = json.loads(
            marker.read_text(encoding="utf-8")
        )["recipe"]
        runtime_project(child)
    return child


# audit: purpose=runtime.verify; effects=filesystem,process; role=plugin-hook
def verify_runtime(
    runtime: Path, source: Path, env: Mapping[str, str]
) -> None:
    del source
    from ...dependencies import verify_venv
    from ...runtime import python_executable

    adapter = runtime / "adapter"
    rocm = env.get("INFERENCE_MANAGER_VLLM_RECIPE") == "rocm"
    verify_venv(
        runtime,
        recipe_versions(env),
        imports=(*(RUNTIME_IMPORTS[:2] if rocm else RUNTIME_IMPORTS), *([f"{adapter_package(runtime).name}.backends.vllm"] if adapter.is_dir() else [])),
        env=env,
        cwd=runtime,
    )
    code = r"""
import importlib
import importlib.util
import os
import re
import subprocess
import tempfile
from pathlib import Path

torch = importlib.import_module("torch")
if os.environ.get("INFERENCE_MANAGER_VLLM_RECIPE") == "rocm" and not torch.version.hip:
    raise RuntimeError("ROCm recipe requires a ROCm PyTorch build")
cuda = torch.version.cuda
if cuda:
    home = os.environ.get("CUDA_HOME")
    if not home:
        raise RuntimeError("CUDA_HOME is missing; cannot verify the CUDA compiler and headers")
    nvcc = str(Path(home) / "bin/nvcc")
    output = subprocess.check_output([nvcc, "--version"], text=True)
    found = re.search(r"release (\d+)\.", output)
    if found is None or found[1] != cuda.split(".")[0]:
        raise RuntimeError(f"CUDA toolkit at {home} is incompatible with Torch CUDA {cuda}")
    flashinfer = importlib.util.find_spec("flashinfer")
    cccl = Path(flashinfer.origin).parent / "data/cccl/libcudacxx/include"
    with tempfile.TemporaryDirectory(prefix="inference-manager-cuda-") as directory:
        source = Path(directory) / "check.cu"
        source.write_text(
            '#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda/std/cmath>\n'
            '#if CUDA_VERSION / 10 != __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ || '
            'CUDART_VERSION / 10 != __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__\n'
            '#error CUDA compiler and headers must have matching major/minor versions\n#endif\n'
            '__global__ void check() {}\n', encoding="utf-8",
        )
        command = [nvcc, "-std=c++17", "--compiler-options=-fPIC", "-I" + str(Path(home) / "include"),
                   "-I" + str(cccl), "-c", str(source), "-o", str(Path(directory) / "check.o")]
        if compiler := os.environ.get("CC"):
            command.extend(["-ccbin", compiler])
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError(
                f"CUDA compiler/header verification failed at {home}:\n"
                + result.stdout + result.stderr
            )
        result = subprocess.run(
            [os.environ.get("CXX", "c++"), "-shared", str(Path(directory) / "check.o"),
             "-L" + str(Path(home) / "lib64"), "-L" + str(Path(home) / "lib64/stubs"),
             "-lcudart", "-lcuda", "-o", str(Path(directory) / "check.so")],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f"CUDA library link verification failed at {home}:\n" + result.stdout + result.stderr)
"""
    completed = subprocess.run(
        [
            str(python_executable(runtime)),
            "-c",
            code,
        ],
        env=env,
        cwd=runtime,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr.strip() or f"could not verify {runtime}")
