from __future__ import annotations

import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = (ROOT / "install-vllm", ROOT / "install-llama-cpp")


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
    installer = (ROOT / "install-vllm").read_text(encoding="utf-8")

    assert "--torch-backend" in installer
    assert "--extra-index-url" not in installer


def test_vllm_installer_pins_cuda_build_toolchain() -> None:
    installer = (ROOT / "install-vllm").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    env = (ROOT / ".llm-control" / ".env.example").read_text(encoding="utf-8")

    for package in (
        "nvidia-cuda-runtime",
        "nvidia-cuda-nvcc",
        "nvidia-cuda-crt",
        "nvidia-cuda-cccl",
        "nvidia-nvvm",
    ):
        assert f'"{package}==13.0.' in project
        assert package.upper().replace("-", "_") not in env
    assert "--group vllm" in installer
    assert "vllm-cuda-version" in installer


def test_llama_installer_validates_release_cuda_recipe() -> None:
    installer = (ROOT / "install-llama-cpp").read_text(encoding="utf-8")
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert 'vllm-cuda-version = "13.0"' in project
    assert 'llama-cpp-cuda-version = "13.3"' in project
    assert 'cuda-architecture = "120"' in project
    assert '[[ "$NVCC_VERSION" == "$CUDA_VERSION" ]]' in installer
    assert "LLM_CONTROL_LLAMA_CPP_CUDA_ARCHITECTURES" not in installer


@pytest.mark.parametrize("script", SCRIPTS)
def test_backend_rebuilds_install_dependency_group(script: Path) -> None:
    text = script.read_text(encoding="utf-8")

    assert "--group " in text


def test_systemd_template_has_only_renderable_paths() -> None:
    template = (ROOT / "systemd" / "llm-control.service").read_text(encoding="utf-8")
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
    assert 'ExecStart="/tmp/checkout/.venv/bin/python" -m llm_control.app' in rendered


@pytest.mark.parametrize("venv_exists", [False, True])
def test_install_bootstrap_uses_managed_venv(
    tmp_path, monkeypatch, venv_exists
) -> None:
    launcher = runpy.run_path(str(ROOT / "llm-control"))
    globals_ = launcher["bootstrap_installer"].__globals__
    runtime = tmp_path / ".venv"
    python = runtime / "bin" / "python"
    if venv_exists:
        python.parent.mkdir(parents=True)
        python.touch()
    config = tmp_path / ".llm-control"
    config.mkdir()
    (config / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (config / ".env").write_text("LLM_CONTROL_HOST=127.0.0.1\n", encoding="utf-8")
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        is_probe = command[0] == str(python)
        return SimpleNamespace(returncode=0 if is_probe and venv_exists else 1)

    monkeypatch.setenv("LLM_CONTROL_CONFIG_DIR", str(config))
    monkeypatch.setitem(globals_, "RUNTIME_VENV", runtime)
    monkeypatch.setitem(globals_, "RUNTIME_PYTHON", python)
    monkeypatch.setattr(globals_["shutil"], "which", lambda _: "/usr/bin/uv")
    monkeypatch.setattr(globals_["subprocess"], "run", fake_run)

    launcher["bootstrap_installer"]()

    uv_calls = [command for command in calls if command[0] == "/usr/bin/uv"]
    if not venv_exists:
        assert uv_calls[0][:2] == ["/usr/bin/uv", "venv"]
    install_call = uv_calls[-1]
    assert install_call[:4] == ["/usr/bin/uv", "pip", "install", "--python"]
    assert install_call[-2:] == ["--group", "core"]
    assert all("run" not in command[:2] for command in uv_calls)
