from __future__ import annotations

import os
import runpy
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VLLM_BACKEND = ROOT / ".inference-manager" / "backends" / "vllm"


def test_pytorch_index_is_scoped_to_pytorch_packages() -> None:
    project = tomllib.loads(
        (VLLM_BACKEND / "recipes/sm120/pyproject.toml").read_text()
    )
    index = project["tool"]["uv"]["index"][0]
    assert index["explicit"] is True
    assert project["tool"]["uv"]["sources"]["torch"] == {"index": index["name"]}


def test_vllm_installer_pins_cuda_build_toolchain() -> None:
    project = (VLLM_BACKEND / "recipes/sm120/pyproject.toml").read_text(
        encoding="utf-8"
    )

    assert '"cuda-toolkit[nvcc,cccl]==13.0.3.0"' in project
    assert '"cuda-toolkit[nvcc,cccl]==13.0.3.0"' in (VLLM_BACKEND / "pyproject.toml").read_text()
    assert "nvidia-cuda-nvcc" not in (VLLM_BACKEND / "pyproject.toml").read_text()


def test_systemd_template_has_only_renderable_paths() -> None:
    template = (ROOT / "systemd" / "inference-manager.service").read_text(encoding="utf-8")
    values = {
        "root": "/tmp/checkout",
        "python": "/tmp/checkout/.venv/bin/python",
        "config_dir": "/tmp/config",
        "status_file": "/tmp/state/backend-status.json",
        "hf_cache_dir": "/tmp/cache/huggingface",
        "cuda_home": "/tmp/cuda",
        "cc": "/usr/bin/gcc",
        "cxx": "/usr/bin/g++",
    }
    rendered = template.format(**values)

    assert "{" not in rendered
    assert "/home/" not in template
    assert ".venv" + "-pr" not in template
    assert "WorkingDirectory=/tmp/config" in rendered
    assert "EnvironmentFile=/tmp/config/.env" in rendered
    assert 'ExecStart="/tmp/checkout/.venv/bin/python" -m inference_manager.app' in rendered
    assert "CUDA_HOME" not in rendered
    assert "CUDA_PATH" not in rendered
    assert "/tmp/cuda" not in rendered


def test_vllm_toolkit_is_backend_specific_and_respects_overrides(
    tmp_path: Path, monkeypatch
) -> None:
    from inference_manager.backends import vllm
    from inference_manager.start_vllm import child_env_for_backend

    runtime = tmp_path / "vllm runtime"
    env = {"PATH": "/usr/bin", "INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(runtime)}
    assert "CUDA_HOME" not in vllm.prepare_environment(env)
    bundled = runtime / "lib/python3.12/site-packages/nvidia/cu13"
    (bundled / "bin").mkdir(parents=True)
    (bundled / "bin/nvcc").touch()

    generic = child_env_for_backend(env)
    assert "CUDA_HOME" not in generic
    prepared = vllm.prepare_environment(generic)
    assert prepared["CUDA_HOME"] == prepared["CUDA_PATH"] == str(bundled)
    assert prepared["PATH"] == f"{bundled}/bin:/usr/bin"
    assert vllm.prepare_environment(prepared)["PATH"] == prepared["PATH"]

    custom = vllm.prepare_environment({**env, "CUDA_HOME": "/custom/cuda"})
    assert custom["CUDA_HOME"] == "/custom/cuda"
    configured = vllm.prepare_environment(
        {
            **env,
            "INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path),
            "INFERENCE_MANAGER_CUDA_HOME": "toolkit",
            "CUDA_HOME": "/inherited/cuda",
        }
    )
    assert configured["CUDA_HOME"] == str(tmp_path / "toolkit")


def test_checkout_bootstrap_uses_an_isolated_uv_tool(monkeypatch) -> None:
    import builtins

    launcher = runpy.run_path(str(ROOT / "inference-manager"))
    globals_ = launcher["run"].__globals__
    calls = []
    original_import = builtins.__import__

    def import_without_dependencies(name, *args, **kwargs):
        if name == "inference_manager.cli.main":
            raise ModuleNotFoundError(name="yaml")
        return original_import(name, *args, **kwargs)

    def execute(_program, command, _env):
        calls.append(command)
        raise SystemExit(0)

    monkeypatch.setattr(builtins, "__import__", import_without_dependencies)
    monkeypatch.setattr(globals_["shutil"], "which", lambda _: "/usr/bin/uv")
    monkeypatch.setattr(globals_["os"], "execvpe", execute)
    monkeypatch.setattr(globals_["sys"], "argv", ["inference-manager", "--help"])
    with pytest.raises(SystemExit) as result:
        launcher["run"]()
    assert result.value.code == 0
    assert calls == [["/usr/bin/uv", "tool", "run", "--python", "3.12", "--from", str(ROOT), "inference-manager", "--help"]]


@pytest.mark.parametrize("failure", [False, True])
def test_install_bootstraps_permanent_manager_then_forwards_arguments(monkeypatch, tmp_path, failure):
    launcher = runpy.run_path(str(ROOT / "inference-manager"))
    globals_ = launcher["run"].__globals__
    calls = []
    arguments = ["install", "--service"]
    monkeypatch.setattr(globals_["sys"], "argv", ["inference-manager", *arguments])
    monkeypatch.setattr(globals_["shutil"], "which", lambda _: "/usr/bin/uv")

    def install(command, *, check):
        assert check
        calls.append(command)
        if failure:
            raise subprocess.CalledProcessError(7, command)

    def directory(command, *, text):
        assert text and command == ["/usr/bin/uv", "tool", "dir", "--bin"]
        return str(tmp_path / "tool bin") + "\n"

    def execute(program, command):
        expected = str(tmp_path / "tool bin" / ("inference-manager.exe" if os.name == "nt" else "inference-manager"))
        assert program == expected and command == [expected, *arguments]
        calls.append(command)
        raise SystemExit(0)

    monkeypatch.setattr(globals_["subprocess"], "run", install)
    monkeypatch.setattr(globals_["subprocess"], "check_output", directory)
    monkeypatch.setattr(globals_["os"], "execv", execute)
    with pytest.raises(SystemExit) as result:
        launcher["run"]()
    assert result.value.code == (7 if failure else 0)
    assert calls[0] == ["/usr/bin/uv", "tool", "install", "--python", "3.12", "--force", str(ROOT)]
    assert len(calls) == (1 if failure else 2)
