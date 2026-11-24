from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager.backends import vllm
from inference_manager.backends.vllm import dependencies
from inference_manager import runtime as runtime_manager
from inference_manager.runtime import launch_environment, python_executable


def test_sanitizer_uses_only_measured_skip(tmp_path):
    measured = tmp_path / 'counts'
    env = {'INFERENCE_MANAGER_COMPUTE_SANITIZER': '1',
           'INFERENCE_MANAGER_COMPUTE_SANITIZER_BIN': '/bin/true',
           'INFERENCE_MANAGER_PREFILL_CALIBRATION': str(measured),
           'INFERENCE_MANAGER_LOG_DIR': str(tmp_path)}
    assert vllm.wrap_command(['python'], dict(env)) == ['python']
    ready = Path(str(measured) + '.ready')
    ready.write_text(json.dumps({'launches': 2, 'calls': [[], []]}))
    command = vllm.wrap_command(['python'], dict(env))
    assert command[command.index('--launch-skip') + 1] == '2'
    ready.write_text(json.dumps({'launches': -1, 'calls': []}))
    with pytest.raises(RuntimeError, match='invalid measured'):
        vllm.wrap_command(['python'], dict(env))


def test_recipes_have_real_locks_and_keep_sm120_optional():
    default = dependencies.runtime_project({})
    specialized = dependencies.runtime_project({"INFERENCE_MANAGER_VLLM_RECIPE": "sm120"})
    for project in (default, specialized):
        manifest = tomllib.loads((project / "pyproject.toml").read_text())
        lock = tomllib.loads((project / "uv.lock").read_text())
        assert manifest["tool"]["uv"]["package"] is False
        packages = {package["name"]: package for package in lock["package"]}
        assert packages["vllm"]["version"] == "0.34.0rc1.dev1205+g8d5e012ab"
        assert packages['flashinfer-python']['version'] == '0.7.4'
        assert packages["vllm"]["wheels"][0]["hash"].startswith("sha256:")
        assert len(packages) > 100
    assert "nvidia-cuda-nvcc" not in dependencies.recipe_versions({})
    for project in (default, specialized):
        lock = tomllib.loads((project / "uv.lock").read_text())
        packages = {item["name"]: item["version"] for item in lock["package"]}
        assert packages["nvidia-cuda-nvcc"] == "13.0.88"
        assert packages["nvidia-cuda-crt"] == "13.0.88"
        assert packages["nvidia-cuda-runtime"] == "13.0.96"
        assert packages["nvidia-cuda-cccl"] == "13.0.85"
    assert (
        dependencies.recipe_versions({"INFERENCE_MANAGER_VLLM_RECIPE": "sm120"})["torch"]
        == "2.14.0+cu130"
    )
    with pytest.raises(ValueError, match="RECIPE"):
        dependencies.runtime_project({"INFERENCE_MANAGER_VLLM_RECIPE": "typo"})


def test_explicit_external_runtime_uses_its_python_and_scoped_adapter(tmp_path):
    runtime = tmp_path / "external runtime"
    interpreter = python_executable(runtime)
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    env = {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(runtime)}
    command = vllm.build_command(
        "org/model",
        {},
        ["model"],
        host="127.0.0.1",
        port=1234,
        api_key="",
        root=tmp_path,
        env=env,
    )
    assert command[0] == str(interpreter)
    assert command[1] == str(Path(vllm.__file__).with_name("entrypoint.py"))
    assert vllm.install_status(tmp_path, tmp_path, env).startswith("installed:")

    legacy = runtime / "adapter/llm_control/backends/vllm/entrypoint.py"
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    env.update(INFERENCE_MANAGER_PATCHES='[{"paths":["sm120/"]}]', INFERENCE_MANAGER_LAUNCH_KEY="key")
    command = vllm.build_command(
        "org/model", {}, ["model"], host="127.0.0.1", port=1234,
        api_key="", root=tmp_path, env=env,
    )
    assert command[1] == str(Path(vllm.__file__).with_name("entrypoint.py"))
    child = dict(env)
    vllm.wrap_command(command, child)
    assert "LLM_CONTROL_PATCHES" not in child
    current = runtime / "adapter/inference_manager/backends/vllm/entrypoint.py"
    current.parent.mkdir(parents=True)
    current.touch()
    command = vllm.build_command(
        "org/model", {}, ["model"], host="127.0.0.1", port=1234,
        api_key="", root=tmp_path, env=env,
    )
    assert command[1] == str(Path(vllm.__file__).with_name("entrypoint.py"))
    vllm.wrap_command(command, env)
    assert "LLM_CONTROL_PATCHES" not in env


def test_vllm_environment_contains_only_its_runtime_paths(tmp_path):
    runtime = tmp_path / "runtime with spaces"
    interpreter = python_executable(runtime)
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    adapter = runtime / "adapter"
    adapter.mkdir()
    toolkit = runtime / "lib/python3.12/site-packages/nvidia/cu13"
    (toolkit / "bin").mkdir(parents=True)
    (toolkit / "bin/nvcc").touch()
    (toolkit / "lib").mkdir()
    original = {
        "INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(runtime),
        "PATH": "/manager/bin:/usr/bin",
        "VIRTUAL_ENV": "/manager",
        "PYTHONPATH": "/manager/site-packages",
        "PYTHONHOME": "/other/python",
    }
    prepared = launch_environment(vllm, tmp_path, original)
    assert prepared["PYTHONPATH"] == str(adapter)
    assert "PYTHONHOME" not in prepared
    assert prepared["VIRTUAL_ENV"] == str(runtime)
    assert "/manager/bin" not in prepared["PATH"].split(os.pathsep)
    assert prepared["CUDA_HOME"] == str(toolkit)
    assert prepared["LD_LIBRARY_PATH"] == str(toolkit / "lib")
    assert "TORCH_CUDA_ARCH_LIST" not in prepared
    assert "FLASHINFER_CUDA_ARCH_LIST" not in prepared
    assert launch_environment(vllm, tmp_path, prepared) == prepared
    assert original["PYTHONPATH"] == "/manager/site-packages"
    sm120 = launch_environment(vllm, tmp_path, {**original, "INFERENCE_MANAGER_VLLM_RECIPE": "sm120"})
    assert sm120["TORCH_CUDA_ARCH_LIST"] == "12.0"
    configured = launch_environment(vllm, tmp_path, {
        **original, "INFERENCE_MANAGER_CC": "toolchain/gcc",
        "INFERENCE_MANAGER_CXX": "toolchain/g++", "CC": "/old/gcc",
    })
    assert configured["CC"] == str(tmp_path / "toolchain/gcc")
    assert configured["CXX"] == configured["CUDAHOSTCXX"] == str(tmp_path / "toolchain/g++")


@pytest.mark.parametrize("recipe", ["default", "sm120"])
def test_adapter_install_copies_only_package_and_records_recipe(tmp_path, monkeypatch, recipe):
    from inference_manager import runtime as runtime_module

    package = tmp_path / "manager-site-packages" / "inference_manager"
    plugin = package / "backends/vllm/dependencies.py"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("# adapter\n")
    (package.parent / "torch.py").write_text("raise AssertionError('manager torch')\n")
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "generated.pyc").touch()
    monkeypatch.setattr(runtime_module, "__file__", str(package / "runtime.py"))
    runtime = tmp_path / "runtime"
    toolkit = runtime / "lib/python3.12/site-packages/nvidia/cu13"
    (toolkit / "lib").mkdir(parents=True)
    for name in ("libcudart.so.13", "libnvrtc.so.13", "libnvrtc-builtins.so.13.0"):
        (toolkit / "lib" / name).touch()
    dependencies.install_runtime(runtime, tmp_path / "source", {"INFERENCE_MANAGER_VLLM_RECIPE": recipe})
    assert (toolkit / "lib64").resolve() == toolkit / "lib"
    for name in ("libcudart.so", "libnvrtc.so", "libnvrtc-builtins.so"):
        assert (toolkit / "lib64" / name).is_file()
    assert (runtime / "adapter/inference_manager/backends/vllm/dependencies.py").is_file()
    assert not (runtime / "adapter/torch.py").exists()
    assert not (runtime / "adapter/inference_manager/__pycache__").exists()
    assert json.loads((runtime / ".inference-manager-vllm.json").read_text()) == {
        "recipe": recipe
    }


@pytest.mark.parametrize("package", ["inference_manager", "llm_control"])
def test_verification_uses_backend_python_and_never_manager_import_path(
    tmp_path, monkeypatch, package
):
    runtime = tmp_path / "runtime"
    (runtime / "adapter" / package).mkdir(parents=True)
    captured = []

    def run(command, **kwargs):
        captured.append(dict(command=command, **kwargs))
        return SimpleNamespace(
            returncode=0, stderr="", stdout=json.dumps(dependencies.recipe_versions({}))
        )

    monkeypatch.setattr(dependencies.subprocess, "run", run)
    runtime_manager._verify(
        vllm,
        runtime,
        tmp_path / "source",
        {"PYTHONPATH": "/manager/site-packages", "PYTHONHOME": "/manager/python"},
    )
    assert len(captured) == 2
    for call in captured:
        assert call["command"][0] == str(python_executable(runtime))
        assert call["env"]["PYTHONPATH"] == str(runtime / "adapter")
        assert "PYTHONHOME" not in call["env"]
    assert "vllm" in json.loads(captured[0]["command"][-2])
    assert "torch" in json.loads(captured[0]["command"][-1])
    assert f"{package}.backends.vllm" in json.loads(captured[0]["command"][-1])


@pytest.mark.parametrize("cuda,home,compile_fails,link_fails", [("13.0", True, False, False), ("13.0", True, True, False), ("13.0", True, False, True), ("13.0", False, False, False), (None, False, False, False)])
def test_cuda_verification_compiles_headers_and_rejects_broken_toolkits(tmp_path, monkeypatch, cuda, home, compile_fails, link_fails):
    import importlib

    code = next(value for value in dependencies.verify_runtime.__code__.co_consts
                if isinstance(value, str) and "import importlib" in value)
    monkeypatch.setattr(importlib, "import_module", lambda _: SimpleNamespace(version=SimpleNamespace(cuda=cuda, hip="7.0")))
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: SimpleNamespace(origin=str(tmp_path / "flashinfer/__init__.py")))
    monkeypatch.delenv("INFERENCE_MANAGER_VLLM_RECIPE", raising=False)
    if home:
        monkeypatch.setenv("CUDA_HOME", str(tmp_path / "toolkit"))
    else:
        monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setenv("CC", "/test/compiler")
    monkeypatch.setattr(subprocess, "check_output", lambda *_args, **_kwargs: "Cuda compilation tools, release 13.0, V13.0.88")
    calls = []

    def compile(command, **kwargs):
        calls.append(command)
        if "-shared" in command:
            assert "-lcudart" in command and "-lcuda" in command
            return SimpleNamespace(returncode=int(link_fails), stdout="", stderr="missing CUDA library")
        source = Path(command[command.index("-c") + 1]).read_text()
        assert "CUDART_VERSION / 10" in source and "CUDA_VERSION / 10" in source
        assert "#include <cuda/std/cmath>" in source
        assert "-I" + str(tmp_path / "flashinfer/data/cccl/libcudacxx/include") in command
        assert command[-2:] == ["-ccbin", "/test/compiler"]
        assert kwargs["timeout"] == 60
        return SimpleNamespace(returncode=int(compile_fails), stdout="", stderr="mismatched headers")

    monkeypatch.setattr(subprocess, "run", compile)
    if cuda and (not home or compile_fails or link_fails):
        with pytest.raises(RuntimeError, match="missing|mismatched headers"):
            exec(code, {})
    else:
        exec(code, {})
    assert bool(calls) == bool(cuda and home)
    if cuda and home and not compile_fails:
        assert len(calls) == 2


def test_generation_activation_restores_installed_recipe(tmp_path):
    (tmp_path / ".llm-control-vllm.json").write_text('{"recipe":"sm120"}')
    legacy = dependencies.activate_environment(
        tmp_path, tmp_path, {"INFERENCE_MANAGER_VLLM_RECIPE": "default"}
    )
    assert legacy["INFERENCE_MANAGER_VLLM_RECIPE"] == "sm120"
    (tmp_path / ".inference-manager-vllm.json").write_text('{"recipe":"default"}')
    result = dependencies.activate_environment(
        tmp_path, tmp_path, {"INFERENCE_MANAGER_VLLM_RECIPE": "sm120"}
    )
    assert result["INFERENCE_MANAGER_VLLM_RECIPE"] == "default"


def test_empty_runtime_override_uses_configured_storage(tmp_path):
    env = vllm.resolve_environment(
        {"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": "", "INFERENCE_MANAGER_DATA_DIR": str(tmp_path)},
        tmp_path,
    )
    assert env["INFERENCE_MANAGER_VLLM_RUNTIME_DIR"] == str(tmp_path / "runtimes/vllm")


def test_only_unconfigured_legacy_catalog_reuses_checkout_runtime(tmp_path):
    root = tmp_path / "old checkout"
    (root / ".venv").mkdir(parents=True)
    config = tmp_path / "config"
    config.mkdir()
    (config / "models.yaml").write_text("models: {}\n")
    storage = tmp_path / "data"
    env = {
        "INFERENCE_MANAGER_CONFIG_DIR": str(config),
        "INFERENCE_MANAGER_ROOT": str(root),
        "INFERENCE_MANAGER_DATA_DIR": str(storage),
    }

    def interpreter(overrides=None):
        return vllm.build_command(
            "org/model",
            {},
            [],
            host="127.0.0.1",
            port=1234,
            api_key="",
            root=root,
            env=launch_environment(vllm, config, {**env, **(overrides or {})}),
        )[0]

    assert interpreter() == str(python_executable(root / ".venv"))
    (config / "config.yaml").write_text("{}\n")
    managed = storage / "runtimes/vllm"
    assert interpreter() == str(python_executable(managed))
    (config / "config.yaml").unlink()
    external = tmp_path / "explicit runtime"
    assert interpreter({"INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(external)}) == str(
        python_executable(external)
    )
    managed.mkdir(parents=True)
    active = managed / "versions/active"
    (managed / "current.json").write_text(
        json.dumps(
            {
                "format": 1,
                "backend": "vllm",
                "previous": None,
                "active": {"runtime": str(active), "source": str(tmp_path / "source")},
            }
        )
    )
    assert interpreter() == str(python_executable(active))


@pytest.mark.skipif(os.name == "nt", reason="managed vLLM recipe supports Linux")
@pytest.mark.parametrize("toolkit_version", ["13.0", "12.8"])
def test_native_verification_rejects_incompatible_system_toolkit(
    tmp_path, monkeypatch, toolkit_version
):
    runtime = tmp_path / "runtime"
    python = python_executable(runtime)
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    adapter = runtime / "adapter"
    plugin = adapter / "inference_manager/backends/vllm"
    plugin.mkdir(parents=True)
    for directory in (adapter / "inference_manager", plugin.parent, plugin):
        (directory / "__init__.py").touch()
    (adapter / "vllm.py").touch()
    (adapter / "flashinfer.py").touch()
    (adapter / "torch.py").write_text(
        "from types import SimpleNamespace\nversion = SimpleNamespace(cuda='13.0')\n"
    )
    metadata = adapter / "vllm-0.28.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: vllm\nVersion: 0.28.0\n")
    toolkit = tmp_path / "system toolkit"
    compiler = toolkit / "bin/nvcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text(
        f"#!/bin/sh\nprintf '%s\\n' 'Cuda compilation tools, release {toolkit_version}, V{toolkit_version}'\n"
    )
    compiler.chmod(0o755)
    monkeypatch.setattr(
        dependencies, "recipe_versions", lambda _env: {"vllm": "0.28.0"}
    )
    env = {"CUDA_HOME": str(toolkit), "CXX": str(compiler), "INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path)}

    if toolkit_version == "13.0":
        runtime_manager._verify(vllm, runtime, tmp_path, env)
    else:
        with pytest.raises(RuntimeError, match="incompatible with Torch CUDA 13.0"):
            runtime_manager._verify(vllm, runtime, tmp_path, env)


def test_absolute_entrypoint_bootstraps_only_adapter_package(tmp_path):
    package = tmp_path / "manager site-packages" / "inference_manager"
    backend = tmp_path / "active config/backends/vllm"
    backend.mkdir(parents=True)
    (package / "backends").mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "backends/__init__.py").write_text(f"__path__ = [{str(backend.parent)!r}]\n")
    (backend / "__init__.py").write_text("LAUNCH_KEY_ENV = 'TEST_LAUNCH_KEY'\n")
    (backend / "patches.py").write_text("def apply_patches(names): pass\n")
    entrypoint = backend / "entrypoint.py"
    shutil.copy2(Path(vllm.__file__).with_name("entrypoint.py"), entrypoint)
    stale = tmp_path / "old adapter"
    (stale / "inference_manager").mkdir(parents=True)
    (stale / "inference_manager/__init__.py").write_text("raise RuntimeError('stale adapter loaded')\n")
    native = tmp_path / "native"
    cli = native / "vllm/entrypoints/cli"
    cli.mkdir(parents=True)
    (cli / "main.py").write_text(
        "import sys\ndef main():\n"
        f"    assert {str(package.parent)!r} not in sys.path\n"
        "    print('native runtime reached')\n"
    )
    result = subprocess.run(
        [sys.executable, "-S", str(entrypoint), "serve", "fake-model"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(stale), str(native))), "INFERENCE_MANAGER_PATCHES": "[]", "INFERENCE_MANAGER_PACKAGE_DIR": str(package)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "native runtime reached"


def test_rocm_recipe_uses_matching_wheels_and_skips_cuda_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(dependencies.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(dependencies.platform, 'machine', lambda: 'x86_64')
    env = {'INFERENCE_MANAGER_VLLM_RECIPE': 'rocm', 'INFERENCE_MANAGER_VLLM_RUNTIME_DIR': str(tmp_path),
           'CUDA_HOME': '/inherited/cuda', 'TRITON_LIBCUDA_PATH': '/inherited/nvidia'}
    project = dependencies.runtime_project(env)
    lock = tomllib.loads((project / 'uv.lock').read_text())
    packages = {item['name']: item for item in lock['package']}
    assert packages['vllm']['version'] == '0.18.0+rocm700'
    for name in ('vllm', 'torch', 'triton'):
        assert packages[name]['source']['registry'] == 'https://wheels.vllm.ai/rocm/0.18.0/rocm700'
    assert not any(name.startswith(('nvidia-', 'flashinfer')) for name in packages)
    prepared = vllm.prepare_environment(env)
    assert not {'CUDA_HOME', 'CUDA_PATH', 'TRITON_LIBCUDA_PATH', 'TORCH_CUDA_ARCH_LIST'} & prepared.keys()
    native_env = {'HSA_OVERRIDE_GFX_VERSION': '11.0.0', 'HIP_VISIBLE_DEVICES': '0', 'RCCL_MSCCL_ENABLE': '0'}
    launch = vllm.prepare_launch({'_runtime_env': native_env}, parking_enabled=False)
    assert launch['_plugin_launch_fingerprint']['engine_env'].items() >= native_env.items()
    checks = []
    monkeypatch.setattr('inference_manager.dependencies.verify_venv', lambda *_, **kwargs: checks.append(kwargs))
    monkeypatch.setattr(dependencies.subprocess, 'run', lambda *_args, **_kwargs: SimpleNamespace(returncode=0))
    dependencies.verify_runtime(tmp_path, tmp_path, env)
    assert checks[0]['imports'] == ('vllm', 'torch')
