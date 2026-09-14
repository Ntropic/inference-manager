from __future__ import annotations

import json
import os
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inference_manager import dependencies, runtime
from inference_manager.backends import BackendPluginError, comfyui, llama_cpp
from inference_manager.backends.comfyui import installer as comfy_install
from inference_manager.backends.llama_cpp import installer as llama_install


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "plugin,expected",
    [
        (llama_cpp, {"cmake", "ninja"}),
        (comfyui, {"torch", "torchvision", "comfyui-frontend-package", "comfy-aimdo"}),
    ],
)
def test_backend_lock_contains_resolved_packages_and_real_artifacts(plugin, expected):
    root = Path(plugin.__file__).parent
    project = tomllib.loads((root / "pyproject.toml").read_text())
    lock = tomllib.loads((root / "uv.lock").read_text())
    packages = {item["name"]: item for item in lock["package"]}
    assert expected <= packages.keys()
    for name in expected:
        package = packages[name]
        assert package["source"]["registry"] == "https://pypi.org/simple"
        assert package["wheels"] or package["sdist"]
    assert "vllm" not in str(project)
    assert "sm120" not in str(project)
    if plugin is comfyui:
        # PyTorch's published wheel matrix pairs these three native builds.
        assert (
            packages["torch"]["version"]
            == packages["torchaudio"]["version"]
            == "2.11.0"
        )
        assert packages["torchvision"]["version"] == "0.26.0"


@pytest.mark.parametrize(
    "system,selection,cuda,metal",
    [
        ("Linux", "cpu", "OFF", "OFF"),
        ("Windows", "cpu", "OFF", "OFF"),
        ("Darwin", "auto", "OFF", "ON"),
    ],
)
def test_llama_cpu_and_metal_selection_does_not_require_cuda(
    monkeypatch, system, selection, cuda, metal
):
    monkeypatch.setattr(llama_install.platform, "system", lambda: system)
    monkeypatch.setattr(llama_install.shutil, "which", lambda *args, **kwargs: None)
    env = {"INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR": selection, "PATH": "native-tools"}
    child, flags = llama_install.build_environment(env)
    assert f"-DGGML_CUDA={cuda}" in flags
    assert f"-DGGML_METAL={metal}" in flags
    assert not any("CUDA_ARCHITECTURES" in flag for flag in flags)
    assert child == env


def test_llama_cuda_uses_native_toolkit_and_explicit_native_args(tmp_path, monkeypatch):
    toolkit = tmp_path / "CUDA toolkit"
    compiler = write(toolkit / "bin/nvcc")
    calls = []
    monkeypatch.setattr(
        llama_install.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )
    original = {
        "INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR": "cuda",
        "INFERENCE_MANAGER_LLAMA_CPP_CUDA_HOME": str(toolkit),
        "INFERENCE_MANAGER_LLAMA_CPP_CUDA_ARCHITECTURES": "86;89",
        "INFERENCE_MANAGER_CXX": str(tmp_path / "compiler tools/c++"),
        "INFERENCE_MANAGER_LLAMA_CPP_CMAKE_ARGS": '-DGGML_NATIVE=OFF "-DEXAMPLE_PATH=/some path"',
    }
    child, flags = llama_install.build_environment(original)
    assert calls[0][0] == [str(compiler), "--version"]
    assert "-DCMAKE_CUDA_ARCHITECTURES=86;89" in flags
    assert f"-DCMAKE_CXX_COMPILER={tmp_path / 'compiler tools/c++'}" in flags
    assert "-DEXAMPLE_PATH=/some path" in flags
    assert child["CUDA_HOME"] == str(toolkit)
    assert "CUDA_HOME" not in original
    with pytest.raises(BackendPluginError, match="nvcc is missing"):
        llama_install.build_environment(
            {
                "INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR": "cuda",
                "INFERENCE_MANAGER_LLAMA_CPP_CUDA_HOME": str(tmp_path / "absent"),
            }
        )


@pytest.mark.parametrize("commit_matches", [True, False])
def test_llama_build_and_launch_use_only_staged_tools_and_output(tmp_path, monkeypatch, commit_matches):
    target = tmp_path / "runtime with spaces"
    source = tmp_path / "source with spaces"
    target.mkdir()
    calls = []
    commit = "a" * 40

    def run(command, **kwargs):
        calls.append(command)
        if command[:2] == ["git", "clone"]:
            source.mkdir()
        return SimpleNamespace(stdout=(commit if commit_matches else "b" * 40) + "\n")

    monkeypatch.setattr(llama_install.subprocess, "run", run)
    env = {
        "INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR": "cpu",
        "INFERENCE_MANAGER_LLAMA_CPP_COMMIT": commit,
        "INFERENCE_MANAGER_LLAMA_CPP_REF": "selected-ref",
        "INFERENCE_MANAGER_BUILD_JOBS": "2",
    }
    if not commit_matches:
        with pytest.raises(BackendPluginError, match="does not match the configured commit"):
            llama_install.install_runtime(target, source, env)
        assert not any("-S" in command for command in calls)
        assert not (target / "llama-build.json").exists()
        return
    llama_install.install_runtime(target, source, env)
    assert calls[:3] == [
        ["git", "clone", "--no-checkout", "--", llama_install.DEFAULT_REPOSITORY, str(source)],
        ["git", "-C", str(source), "checkout", "--detach", commit],
        ["git", "-C", str(source), "rev-parse", "HEAD"],
    ]
    configure = next(command for command in calls if "-S" in command)
    assert str(target) in configure[0]
    assert f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={target / 'bin'}" in configure
    assert configure[configure.index("-S") + 1] == str(source)
    assert calls[-1][-2:] == ["--parallel", "2"]
    activated = llama_cpp.activate_environment(
        target, source, {"INFERENCE_MANAGER_LLAMA_SERVER_BIN": "/old/server"}
    )
    command = llama_cpp.build_command(
        "/models/test.gguf",
        {},
        [],
        host="127.0.0.1",
        port=1234,
        api_key="",
        root=tmp_path / "unrelated",
        env=activated,
    )
    assert command[0] == str(llama_install.server_executable(target))
    assert json.loads((target / "llama-build.json").read_text())["commit"] == commit


@pytest.fixture
def comfy_commands(monkeypatch):
    calls = []
    new_core = {"torch": "torch==2.14.0", "core": "core==2"}
    previous = {
        "torch": "torch==2.14.0",
        "core": "core==1",
        "custom-package": "custom-package==7",
    }

    def run(command, env, *, cwd=None, capture=False):
        calls.append((command, dict(env), cwd))
        output = ""
        if command[:2] == ["git", "clone"]:
            source = Path(command[-1])
            write(source / "requirements.txt", "torch\ncore>=1\n")
            write(source / "main.py", "pass\n")
            (source / "custom_nodes").mkdir()
        elif command[:2] == ['git', 'ls-remote']:
            output = 'b' * 40 + '\trefs/tags/v0.1.0\n'
        elif "freeze" in command:
            packages = previous if "previous" in command[-1] else new_core
            output = "\n".join(packages.values()) + "\n"
        elif "-c" in command and "folder_paths" in command[-1]:
            output = json.dumps(
                {
                    "checkpoints": [str(cwd / "models/checkpoints")],
                    "diffusion_models": [
                        str(cwd / "models/diffusion_models"),
                        str(cwd / "models/unet"),
                    ],
                    "custom_nodes": [str(cwd / "custom_nodes")],
                }
            )
        elif "-c" in command and "torch.version.cuda" in command[-1]:
            output = "False\n" if env.get("INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND", "").startswith("rocm") else "True\n"
        elif command[-2:] == ["rev-parse", "HEAD"]:
            output = "b" * 40
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(comfy_install, "_run", run)
    monkeypatch.setattr(
        runtime.subprocess, "run",
        lambda command, **kwargs: run(command, kwargs["env"], cwd=kwargs.get("cwd")),
    )
    monkeypatch.setattr(dependencies, "installed_versions", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        comfy_install.shutil, "which", lambda *args, **kwargs: "/tools/uv"
    )
    return calls


@pytest.mark.parametrize("torch_backend", ["cpu", "rocm7.2"])
def test_comfy_upgrade_preserves_nodes_packages_and_data_without_touching_previous(
    tmp_path, comfy_commands, monkeypatch, torch_backend
):
    monkeypatch.setattr(comfy_install.platform, "system", lambda: "Linux")
    previous_source = tmp_path / "previous source"
    previous_runtime = tmp_path / "previous runtime"
    write(runtime.python_executable(previous_runtime))
    write(
        previous_runtime / comfy_install.BASE_PACKAGES,
        json.dumps({"torch": "torch==2.14.0", "core": "core==1"}),
    )
    requirement = write(
        previous_source / "custom_nodes/example/requirements.txt", "custom-package==7\n"
    )
    node = write(
        previous_source / "custom_nodes/example/__init__.py", "# custom code\n"
    )
    native = write(
        previous_source / "extra_model_paths.yaml", "external: {checkpoints: /models}\n"
    )
    weights = write(
        previous_source / "models/checkpoints/weights.bin", "weights remain in place"
    )
    originals = {
        path: path.read_bytes() for path in (requirement, node, native, weights)
    }
    target, source = tmp_path / "new runtime", tmp_path / "new source"
    target.mkdir()
    env = {
        "INFERENCE_MANAGER_COMFYUI_PREVIOUS_RUNTIME_DIR": str(previous_runtime),
        "INFERENCE_MANAGER_COMFYUI_PREVIOUS_SOURCE_DIR": str(previous_source),
        "INFERENCE_MANAGER_COMFYUI_TORCH_BACKEND": torch_backend,
        "INFERENCE_MANAGER_COMFYUI_REPOSITORY": "https://example.invalid/Comfy fork.git",
        "INFERENCE_MANAGER_COMFYUI_REF": "selected-ref",
    }

    comfy_install.install_runtime(target, source, env)

    assert [command for command, _, _ in comfy_commands[:3]] == [
        ["git", "clone", "--no-checkout", "--", env["INFERENCE_MANAGER_COMFYUI_REPOSITORY"], str(source)],
        ["git", "-C", str(source), "checkout", "--detach", "selected-ref"],
        ["git", "-C", str(source), "rev-parse", "HEAD"],
    ]
    assert {path: path.read_bytes() for path in originals} == originals
    assert (source / "custom_nodes/example/__init__.py").read_bytes() == originals[node]
    assert not (source / "extra_model_paths.yaml").exists()
    assert not (source / "models/checkpoints/weights.bin").exists()
    preserved = (target / "comfy-preserved-requirements.txt").read_text()
    assert preserved == "custom-package==7\n"
    installs = [
        command
        for command, _, _ in comfy_commands
        if command[1:3] == ["pip", "install"]
    ]
    assert len(installs) == 2
    assert str(source / "requirements.txt") in installs[-1]
    assert str(source / "custom_nodes/example/requirements.txt") in installs[-1]
    assert str(runtime.python_executable(target)) in installs[-1]
    assert installs[-1][installs[-1].index("--torch-backend") + 1] == torch_backend
    state = json.loads((target / comfy_install.STATE_FILE).read_text())
    assert state["commit"] == "b" * 40
    assert state["data_directory"] == str(previous_source)
    flags = comfy_install.native_storage_args(
        target, {"output-directory": "/chosen/output"}
    )
    assert "--output-directory" not in flags
    assert flags[flags.index("--user-directory") + 1] == str(previous_source / "user")
    assert ("--cpu" in flags) == (torch_backend == "cpu")
    assert yaml.safe_load((target / "comfy-model-paths.yaml").read_text())[
        "inference_manager"
    ]["checkpoints"] == str(previous_source / "models/checkpoints")
    assert comfy_install.native_storage_args(
        target, {"base-directory": "/custom/base", "cpu": False}
    ) == ["--extra-model-paths-config", str(native)]


def test_comfy_dependency_conflict_stops_before_runtime_verification(
    tmp_path, comfy_commands, monkeypatch
):
    target, source = tmp_path / "new runtime", tmp_path / "new source"
    target.mkdir()
    previous = tmp_path / "previous source"
    write(previous / "custom_nodes/conflict/requirements.txt", "core<1\n")
    run = comfy_install._run

    def conflict(command, env, **kwargs):
        if (
            command[1:3] == ["pip", "install"]
            and str(source / "custom_nodes/conflict/requirements.txt") in command
        ):
            raise subprocess.CalledProcessError(
                1, command, stderr="conflicting requirements"
            )
        return run(command, env, **kwargs)

    monkeypatch.setattr(comfy_install, "_run", conflict)
    with pytest.raises(subprocess.CalledProcessError):
        comfy_install.install_runtime(
            target, source, {"INFERENCE_MANAGER_COMFYUI_PREVIOUS_SOURCE_DIR": str(previous)}
        )
    assert not (target / comfy_install.STATE_FILE).exists()
    assert (
        previous / "custom_nodes/conflict/requirements.txt"
    ).read_text() == "core<1\n"


def test_comfy_external_adoption_inspects_implicit_checkout_environment(
    tmp_path, comfy_commands
):
    previous = tmp_path / "previous source"
    write(runtime.python_executable(previous / ".venv"))
    target, source = tmp_path / "new runtime", tmp_path / "new source"
    target.mkdir()
    comfy_install.install_runtime(
        target, source, {"INFERENCE_MANAGER_COMFYUI_PREVIOUS_SOURCE_DIR": str(previous)}
    )
    preserved = (target / "comfy-preserved-requirements.txt").read_text()
    assert "custom-package==7" in preserved
    assert any(
        command[-1] == str(runtime.python_executable(previous / ".venv"))
        for command, _, _ in comfy_commands
        if "freeze" in command
    )


def test_comfy_dependency_conflict_keeps_managed_generation_active(
    tmp_path, comfy_commands, monkeypatch
):
    def bootstrap(command, *, env, cwd):
        if command[1] == "sync":
            write(runtime.python_executable(Path(env["UV_PROJECT_ENVIRONMENT"])))

    monkeypatch.setattr(runtime, "_run", bootstrap)
    env = {"INFERENCE_MANAGER_DATA_DIR": str(tmp_path / "managed"), "PATH": os.defpath}
    first = runtime.install_backend(comfyui, tmp_path, env)
    old_source = Path(first["source"])
    write(old_source / "custom_nodes/conflict/requirements.txt", "core<1\n")
    marker = tmp_path / "managed/runtimes/comfyui/current.json"
    original = marker.read_bytes()
    run = comfy_install._run

    def reject(command, child, **kwargs):
        if command[1:3] == ["pip", "install"] and any(
            value.endswith("custom_nodes/conflict/requirements.txt")
            for value in command
        ):
            raise subprocess.CalledProcessError(1, command)
        return run(command, child, **kwargs)

    monkeypatch.setattr(comfy_install, "_run", reject)
    with pytest.raises(subprocess.CalledProcessError):
        runtime.install_backend(comfyui, tmp_path, env)
    assert marker.read_bytes() == original
    assert (
        runtime.runtime_environment(comfyui, tmp_path, env)[
            "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR"
        ]
        == first["source"]
    )


def test_managed_comfy_launch_uses_new_runtime_and_native_storage(
    tmp_path, monkeypatch
):
    target, source = tmp_path / "runtime", tmp_path / "source"
    write(source / "main.py", "pass\n")
    write(
        target / comfy_install.STATE_FILE,
        json.dumps({"data_directory": str(tmp_path / "data"), "cpu_only": True}),
    )
    executable = write(runtime.python_executable(target))
    executable.chmod(0o755)
    env = comfyui.activate_environment(
        target,
        source,
        {
            "INFERENCE_MANAGER_COMFYUI_PYTHON": "/old/python",
            "INFERENCE_MANAGER_COMFYUI_RUNTIME_DIR": str(target),
        },
    )
    command = comfyui.build_command(
        "",
        {"output-directory": "/explicit/output"},
        [],
        host="127.0.0.1",
        port=2345,
        api_key="",
        root=tmp_path / "unrelated",
        env=env,
    )
    assert command[0] == str(executable)
    assert command[command.index("--output-directory") + 1] == "/explicit/output"
    assert command[command.index("--input-directory") + 1] == str(
        tmp_path / "data/input"
    )
    assert "--cpu" in command


def test_llama_rocm_build_uses_hip_toolkit_and_preserves_target_overrides(tmp_path, monkeypatch):
    toolkit = tmp_path / 'ROCm toolkit'
    config = write(toolkit / 'bin/hipconfig')
    monkeypatch.setattr(llama_install.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(llama_install.subprocess, 'check_output',
                        lambda command, **_: str(toolkit / 'llvm/bin' if command[-1] == '-l' else toolkit))
    child, flags = llama_install.build_environment({
        'INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR': 'rocm',
        'INFERENCE_MANAGER_LLAMA_CPP_ROCM_DIR': str(toolkit),
        'INFERENCE_MANAGER_LLAMA_CPP_GPU_TARGETS': 'gfx1100;gfx1201',
    })
    assert '-DGGML_HIP=ON' in flags and '-DGGML_CUDA=OFF' in flags
    assert '-DGPU_TARGETS=gfx1100;gfx1201' in flags
    assert child['HIP_PATH'] == str(toolkit)
    assert child['HIPCXX'] == str(toolkit / 'llvm/bin/clang')
    config.unlink()
    with pytest.raises(BackendPluginError, match='hipconfig'):
        llama_install.build_environment({'INFERENCE_MANAGER_LLAMA_CPP_ACCELERATOR': 'rocm',
                                         'INFERENCE_MANAGER_LLAMA_CPP_ROCM_DIR': str(toolkit)})
