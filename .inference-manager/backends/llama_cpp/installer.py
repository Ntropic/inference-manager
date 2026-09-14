"""Build llama.cpp inside one staged backend runtime."""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
from pathlib import Path

from ...runtime import checkout_source, python_executable
from .. import BackendPluginError

DEFAULT_REPOSITORY = "https://github.com/ggml-org/llama.cpp.git"
DEFAULT_REF = "v0.4.0"
DEFAULT_COMMIT = "427291b5b34cd914a31b3fd3b61a68f6184f4b9f"


# audit: purpose=path.resolve; effects=pure; role=shared-helper
def server_executable(runtime: Path) -> Path:
    return runtime / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")


# audit: purpose=path.resolve; effects=pure; role=internal
def _tool(runtime: Path, name: str) -> str:
    return str(
        python_executable(runtime).parent
        / (name + ".exe" if os.name == "nt" else name)
    )


# audit: purpose=environment.resolve; effects=filesystem,process,terminal; role=internal
def build_environment(env: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    child = dict(env)
    selected = env.get("INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR", "auto").lower()
    if selected not in {"auto", "cpu", "cuda", "metal", "rocm"}:
        raise BackendPluginError(
            "INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR must be auto, cpu, cuda, metal or rocm"
        )
    toolkit = (
        env.get("INFERENCE_MANAGER_LLAMA_CPP_CUDA_HOME")
        or env.get("CUDA_HOME")
        or env.get("CUDA_PATH")
    )
    nvcc = (
        str(Path(toolkit) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc"))
        if toolkit
        else shutil.which("nvcc", path=env.get("PATH"))
    )
    if selected == "auto":
        selected = (
            "metal" if platform.system() == "Darwin" else "cuda" if nvcc else
            "rocm" if shutil.which("hipconfig", path=env.get("PATH")) else "cpu"
        )
    if selected == "metal" and platform.system() != "Darwin":
        raise BackendPluginError("llama.cpp Metal builds require macOS")
    flags = [
        f"-DGGML_CUDA={'ON' if selected == 'cuda' else 'OFF'}",
        f"-DGGML_METAL={'ON' if selected == 'metal' else 'OFF'}",
        f"-DGGML_HIP={'ON' if selected == 'rocm' else 'OFF'}",
    ]
    if selected == "cuda":
        if not nvcc or not Path(nvcc).is_file():
            raise BackendPluginError(
                "CUDA build requested but nvcc is missing; set INFERENCE_MANAGER_LLAMA_CPP_CUDA_HOME or use the cpu accelerator"
            )
        subprocess.run([nvcc, "--version"], check=True, env=child)
        flags.extend(
            [
                f"-DCMAKE_CUDA_COMPILER={nvcc}",
                f"-DCMAKE_CUDA_ARCHITECTURES={env.get('INFERENCE_MANAGER_LLAMA_CPP_CUDA_ARCHITECTURES') or 'native'}",
            ]
        )
        if toolkit:
            child["CUDA_HOME"] = toolkit
            flags.append(f"-DCUDAToolkit_ROOT={toolkit}")
    if selected == "rocm":
        if platform.system() != "Linux":
            raise BackendPluginError("the managed llama.cpp ROCm recipe currently requires Linux")
        hip = env.get("INFERENCE_MANAGER_LLAMA_CPP_ROCM_DIR") or env.get("HIP_PATH") or env.get("ROCM_PATH")
        hipconfig = str(Path(hip) / "bin/hipconfig") if hip else shutil.which("hipconfig", path=env.get("PATH"))
        if not hipconfig or not Path(hipconfig).is_file():
            raise BackendPluginError("ROCm build requires hipconfig; set INFERENCE_MANAGER_LLAMA_CPP_ROCM_DIR")
        for key, flag in (("HIP_PATH", "-R"), ("HIPCXX", "-l")):
            value = subprocess.check_output([hipconfig, flag], env=child, text=True).strip()
            child[key] = str(Path(value) / "clang") if key == "HIPCXX" else value
        if targets := env.get("INFERENCE_MANAGER_LLAMA_CPP_GPU_TARGETS"):
            flags.append(f"-DGPU_TARGETS={targets}")
    for variable, definition in (
        ("INFERENCE_MANAGER_CC", "CMAKE_C_COMPILER"),
        ("INFERENCE_MANAGER_CXX", "CMAKE_CXX_COMPILER"),
    ):
        if compiler := env.get(variable):
            flags.append(f"-D{definition}={compiler}")
    flags.extend(shlex.split(env.get("INFERENCE_MANAGER_LLAMA_CPP_CMAKE_ARGS", "")))
    return child, flags


# audit: purpose=runtime.install; effects=filesystem,network,process,terminal; role=plugin-hook
def install_runtime(runtime: Path, source: Path, env: dict[str, str]) -> None:
    repository = env.get("INFERENCE_MANAGER_LLAMA_CPP_REPOSITORY") or DEFAULT_REPOSITORY
    ref = env.get("INFERENCE_MANAGER_LLAMA_CPP_REF") or DEFAULT_REF
    commit = env.get("INFERENCE_MANAGER_LLAMA_CPP_COMMIT") or (
        DEFAULT_COMMIT
        if repository == DEFAULT_REPOSITORY and ref == DEFAULT_REF
        else ""
    )
    if commit and not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise BackendPluginError(
            "INFERENCE_MANAGER_LLAMA_CPP_COMMIT must contain 40 hexadecimal characters"
        )
    child, native_flags = build_environment(env)
    revision = checkout_source(repository, commit or ref, source, env=child)
    if commit and revision.lower() != commit.lower():
        raise BackendPluginError(
            "llama.cpp source does not match the configured commit"
        )
    build = source / "build"
    command = [
        _tool(runtime, "cmake"),
        "-S",
        str(source),
        "-B",
        str(build),
        "-G",
        "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={_tool(runtime, 'ninja')}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={runtime / 'bin'}",
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={runtime / 'bin'}",
        *native_flags,
    ]
    subprocess.run(command, check=True, env=child)
    jobs = env.get("INFERENCE_MANAGER_BUILD_JOBS") or str(os.cpu_count() or 1)
    if not jobs.isdecimal() or int(jobs) < 1:
        raise BackendPluginError("INFERENCE_MANAGER_BUILD_JOBS must be a positive integer")
    subprocess.run(
        [
            _tool(runtime, "cmake"),
            "--build",
            str(build),
            "--target",
            "llama-server",
            "--parallel",
            jobs,
        ],
        check=True,
        env=child,
    )
    (runtime / "llama-build.json").write_text(
        json.dumps(
            {
                "repository": repository,
                "ref": ref,
                "commit": revision,
                "cmake_args": command[1:],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# audit: purpose=runtime.verify; effects=filesystem,process,terminal; role=plugin-hook
def verify_runtime(runtime: Path, source: Path, env: dict[str, str]) -> None:
    del source
    server = server_executable(runtime)
    if not server.is_file():
        raise BackendPluginError(f"llama.cpp server is missing: {server}")
    subprocess.run([str(server), "--version"], check=True, env=env, timeout=60)
