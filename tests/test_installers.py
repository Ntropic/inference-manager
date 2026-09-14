from __future__ import annotations

import os
import runpy
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = (
    ROOT / ".inference-manager" / "backends" / "vllm" / "install.sh",
    ROOT / ".inference-manager" / "backends" / "llama_cpp" / "install.sh",
)


@pytest.mark.parametrize("script", SCRIPTS)
def test_installer_shell_syntax_and_help(script: Path) -> None:
    subprocess.run(["bash", "-n", script], check=True)
    completed = subprocess.run(
        [script, "--help"],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "--rebuild" in completed.stdout
    assert "--no-start" not in completed.stdout


def test_pytorch_index_is_scoped_to_pytorch_packages() -> None:
    project = tomllib.loads(
        (SCRIPTS[0].parent / "recipes/sm120/pyproject.toml").read_text()
    )
    index = project["tool"]["uv"]["index"][0]
    assert index["explicit"] is True
    assert project["tool"]["uv"]["sources"]["torch"] == {"index": index["name"]}


def test_vllm_installer_pins_cuda_build_toolchain() -> None:
    installer = SCRIPTS[0].read_text(encoding="utf-8")
    project = (SCRIPTS[0].parent / "recipes/sm120/pyproject.toml").read_text(
        encoding="utf-8"
    )
    env = (ROOT / ".inference-manager" / ".env.example").read_text(encoding="utf-8")

    for package in (
        "nvidia-cuda-runtime",
        "nvidia-cuda-nvcc",
        "nvidia-cuda-crt",
        "nvidia-cuda-cccl",
        "nvidia-nvvm",
    ):
        assert f'"{package}==13.0.' in project
        assert package.upper().replace("-", "_") not in env
    assert "INFERENCE_MANAGER_VLLM_RECIPE=sm120" in installer
    assert "nvidia-cuda-nvcc" not in (SCRIPTS[0].parent / "pyproject.toml").read_text()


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
    assert "WorkingDirectory=/tmp/checkout" in rendered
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
    monkeypatch.setattr(globals_["sys"], "argv", ["inference-manager", "install", "vllm"])
    with pytest.raises(SystemExit) as result:
        launcher["run"]()
    assert result.value.code == 0
    assert calls == [["/usr/bin/uv", "tool", "run", "--python", "3.12", "--from", str(ROOT), "inference-manager", "install", "vllm"]]


@pytest.mark.parametrize(
    "arguments,action",
    [([], "install"), (["--rebuild"], "install"), (["--rollback"], "rollback")],
)
@pytest.mark.parametrize("script,backend", list(zip(SCRIPTS, ("vllm", "llama.cpp"))))
def test_legacy_installers_delegate_without_touching_shared_runtime(
    tmp_path, arguments, action, script, backend
):
    command = [action, backend, *(["--rebuild"] if arguments == ["--rebuild"] else [])]
    interpreter = tmp_path / "fake python"
    interpreter.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    interpreter.chmod(0o755)
    previous = tmp_path / ".venv.previous"
    previous.mkdir()
    sentinel = previous / "keep"
    sentinel.write_text("existing runtime", encoding="utf-8")
    result = subprocess.run(
        [script, *arguments],
        env={**os.environ, "INFERENCE_MANAGER_PYTHON": str(interpreter)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == ["-m", "inference_manager.cli.main", *command]
    assert sentinel.read_text() == "existing runtime"
    assert not (tmp_path / ".venv").exists()


def test_obsolete_vllm_accept_flag_keeps_previous_runtimes(tmp_path):
    backup = tmp_path / ".venv.previous"
    backup.mkdir()
    result = subprocess.run(
        [SCRIPTS[0], "--accept-upgrade"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "retained" in result.stdout
    assert backup.is_dir()
