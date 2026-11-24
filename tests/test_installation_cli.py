import argparse
import errno
from types import SimpleNamespace

import pytest

from inference_manager import gpu
from inference_manager.cli import main
from inference_manager.config import read_env, remove_unused_cache


@pytest.mark.parametrize('argv', [
    ['--version', '0.29.0'], ['vllm', 'llama.cpp', '--version', '0.29.0'],
    ['vllm', '--version', '>=0.28'], ['vllm', '--version', ''],
])
def test_install_version_rejects_invalid_arguments_before_changes(monkeypatch, argv):
    monkeypatch.setattr(main, 'install_config_dir', lambda: pytest.fail('must validate before changes'))
    with pytest.raises(SystemExit) as exc:
        main.cmd_install(argv)
    assert exc.value.code == 2


def test_install_version_overrides_saved_pin_without_persisting(tmp_path, monkeypatch):
    from inference_manager import runtime
    env = {'INFERENCE_MANAGER_VLLM_VERSION': '0.28.0',
           'INFERENCE_MANAGER_BACKEND_API_KEY': 'secret', 'INFERENCE_MANAGER_HOST': '127.0.0.1'}
    env_file = tmp_path / '.env'
    env_file.write_text('\n'.join(f'{k}={v}' for k,v in env.items())+'\n')
    before = env_file.read_bytes()
    backend = SimpleNamespace(NAME='vllm', install_runtime=lambda: None)
    monkeypatch.setattr(main, 'install_config_dir', lambda **_: tmp_path)
    monkeypatch.setattr(main, 'load_backends', lambda **_: {'vllm': backend})
    monkeypatch.setattr(main, 'validate_install_env', lambda *_: dict(env))
    monkeypatch.setattr(main, 'validate_models_file', lambda _: None)
    monkeypatch.setattr(main, 'configure_installation', lambda *_: dict(env))
    monkeypatch.setattr(main, 'config_environment', lambda _: read_env(env_file))
    calls = []
    def install(plugin, config_dir, child, **kwargs):
        assert kwargs['choose_version']([child['INFERENCE_MANAGER_VLLM_VERSION']]) == '0.29.0'
        calls.append(child['INFERENCE_MANAGER_VLLM_VERSION'])
        return {'version': child['INFERENCE_MANAGER_VLLM_VERSION']}
    monkeypatch.setattr(runtime, 'install_backend', install)
    assert main.cmd_install(['vllm', '--version', '0.29.0', '--yes']) == 0
    assert calls == ['0.29.0']
    assert env_file.read_bytes() == before
    assert main.completion_candidates(['install', '--ver']) == ['--version']


def test_install_confirmation(monkeypatch):
    import questionary
    versions = ['0.29.0', '0.28.0']
    monkeypatch.setattr(main.sys.stdin, 'isatty', lambda: False)
    with pytest.raises(SystemExit, match='confirmation requires a terminal'):
        main.confirm_install_version('vllm', versions)
    assert main.confirm_install_version('vllm', versions, yes=True) == '0.29.0'
    monkeypatch.setattr(main.sys.stdin, 'isatty', lambda: True)
    def select(message, *, choices, default):
        assert default == '0.29.0'
        assert [choice.value for choice in choices] == [*versions, False]
        return SimpleNamespace(ask=lambda: '0.28.0')
    monkeypatch.setattr(questionary, 'select', select)
    assert main.confirm_install_version('vllm', versions) == '0.28.0'
    for cancelled in (False, None):
        monkeypatch.setattr(questionary, 'select', lambda *a, **kw: SimpleNamespace(ask=lambda: cancelled))
        with pytest.raises(SystemExit, match='cancelled'):
            main.confirm_install_version('vllm', versions)


def test_service_only_install_repairs_paths_without_installing_backends(tmp_path, monkeypatch):
    config = tmp_path / "config"
    config.mkdir()
    (config / "config.yaml").write_text("default_model: chat\nautoload: true\n")
    (config / ".env").write_text("INFERENCE_MANAGER_BACKEND_API_KEY=secret\n")
    original = (config / "config.yaml").read_bytes()
    service = tmp_path / "inference-manager.service"
    service.write_text("ExecStart=/old/checkout/python\n")
    monkeypatch.setattr(main, "install_config_dir", lambda **_: config)
    monkeypatch.setattr(main, "user_service_path", lambda: service)
    monkeypatch.setattr(main, "ROOT", tmp_path / "installed/site-packages")
    monkeypatch.setattr(main.sys, "executable", str(tmp_path / "installed/bin/python"))
    monkeypatch.setattr(main.sys, "platform", "linux")
    monkeypatch.setattr(main.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(main, "load_backends", lambda **_: {"unused": object()})
    monkeypatch.setattr(main, "validate_install_env", lambda *_: read_env(config / ".env"))
    monkeypatch.setattr(main, "validate_models_file", lambda _: None)
    monkeypatch.setattr(main, "configure_installation", lambda *_: pytest.fail("must not configure a backend"))
    calls = []
    monkeypatch.setattr(main.subprocess, "run", lambda command, **_: calls.append(command))
    assert main.cmd_install(["--service", "--yes"]) == 0
    unit = service.read_text()
    assert "/old/checkout" not in unit
    assert f'ExecStart="{main.sys.executable}" -m inference_manager.app' in unit
    assert f"WorkingDirectory={config}" in unit
    assert calls == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "inference-manager.service"],
        ["systemctl", "--user", "restart", "inference-manager.service"],
    ]
    assert (config / "config.yaml").read_bytes() == original


@pytest.mark.parametrize("stop_fails", [False, True])
def test_uninstall_preserves_data_and_unrelated_shell_content(tmp_path, monkeypatch, stop_fails):
    from pathlib import Path
    import subprocess

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(main, "ROOT", tmp_path / "checkout")
    service = main.user_service_path()
    service.parent.mkdir(parents=True)
    service.write_text("service")
    command = tmp_path / ".local/bin/inference-manager"
    command.parent.mkdir(parents=True)
    command.symlink_to(main.ROOT / "inference-manager")
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text("# user settings\nexport KEEP=1\n")
    main.configure_bashrc(bashrc)
    original = bashrc.read_bytes()
    data = tmp_path / ".inference-manager/models/weights"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"preserve")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["check"]
        if stop_fails:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(main.subprocess, "run", run)
    if stop_fails:
        with pytest.raises(subprocess.CalledProcessError):
            main.cmd_uninstall(argparse.Namespace())
        assert service.exists() and command.is_symlink()
        assert bashrc.read_bytes() == original
    else:
        assert main.main(["uninstall"]) == 0
        assert not service.exists() and not command.is_symlink()
        assert main.BASHRC_START not in bashrc.read_text()
        assert "# user settings\nexport KEEP=1\n" in bashrc.read_text()
        assert calls[0] == ["systemctl", "--user", "disable", "--now", "inference-manager.service"]
        # A package-manager-owned executable must survive integration removal.
        command.write_text("package entrypoint")
        assert main.cmd_uninstall(argparse.Namespace()) == 0
        assert command.read_text() == "package entrypoint"
    assert data.read_bytes() == b"preserve"


def test_install_selects_free_ports_and_stable_gpu_without_replacing_choices(tmp_path, monkeypatch):
    env = {"INFERENCE_MANAGER_PORT": "9000", "INFERENCE_MANAGER_FIRST_PORT": "9002", "TOKEN": ""}
    path = tmp_path / ".env"
    path.write_text("\n".join(f"{key}={value}" for key, value in env.items()) + "\n")
    plugins = {name: SimpleNamespace(NAME=name) for name in ("first", "second")}
    probes = []

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def bind(self, address):
            probes.append(address[1])
            if address[1] == 9001:
                raise OSError(errno.EADDRINUSE, "occupied")

    monkeypatch.setattr(main.socket, "socket", lambda *_args: Socket())
    monkeypatch.setattr(main, "load_backends", lambda: plugins)
    monkeypatch.setattr(gpu, "gpu_memory_snapshot", lambda: {"devices": [{"uuid": "GPU-stable", "name": "example"}]})
    args = argparse.Namespace(manager_port=None, port=None, gpu=None, interactive=False)
    main.configure_installation(tmp_path, plugins, env, args)
    saved = read_env(path)
    assert saved["INFERENCE_MANAGER_FIRST_PORT"] == "9002"
    assert saved["INFERENCE_MANAGER_SECOND_PORT"] == "9003"
    assert saved["INFERENCE_MANAGER_GPU_IDS"] == "GPU-stable"
    assert saved["TOKEN"] == ""
    assert 9001 in probes and 9002 not in probes

    original = path.read_bytes()
    args.port = 9000
    with pytest.raises(ValueError, match="conflicts"):
        main.configure_installation(tmp_path, {"second": plugins["second"]}, saved, args)
    assert path.read_bytes() == original


def test_cache_cleanup_preserves_data_and_explicit_storage(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n")
    cache = tmp_path / "hf-cache"
    cache.mkdir()
    remove_unused_cache(tmp_path, {"INFERENCE_MANAGER_HF_CACHE_DIR": str(cache)})
    assert cache.is_dir()
    (cache / "weights").touch()
    remove_unused_cache(tmp_path, {})
    assert (cache / "weights").is_file()
    (cache / "weights").unlink()
    remove_unused_cache(tmp_path, {})
    assert not cache.exists()


@pytest.mark.parametrize("fails", [False, True])
def test_managed_install_persists_only_verified_selection(tmp_path, monkeypatch, fails):
    from inference_manager import runtime

    path = tmp_path / ".env"
    original = (
        "# existing user settings\n"
        "INFERENCE_MANAGER_HOST=127.0.0.1\n"
        "INFERENCE_MANAGER_BACKEND_API_KEY=secret\n"
        "INFERENCE_MANAGER_MANAGED_RUNTIME_DIR=/previous/runtime\n"
        "INFERENCE_MANAGER_LLAMA_CPP_REF=my-explicit-pin\n"
    )
    path.write_text(original)
    backend = SimpleNamespace(NAME="managed", install_runtime=lambda *_: None, verify_runtime=lambda *_: None)
    monkeypatch.setattr(main, "install_config_dir", lambda **_: tmp_path)
    monkeypatch.setattr(main, "load_backends", lambda **_: {backend.NAME: backend})
    monkeypatch.setattr(main, "validate_models_file", lambda _: None)
    monkeypatch.setattr(main, "validate_install_env", lambda *_: read_env(path))
    monkeypatch.setattr(main, "configure_installation", lambda _config, _backends, env, _args: env)
    called = []

    def install(plugin, config, env, **kwargs):
        called.append((plugin, config, env, kwargs))
        assert path.read_text() == original
        if fails:
            raise runtime.RuntimeInstallError("verification failed")
        return {"environment_updates": {"INFERENCE_MANAGER_MANAGED_RUNTIME_DIR": "/verified/runtime"}}

    monkeypatch.setattr(runtime, "install_backend", install)
    if fails:
        with pytest.raises(runtime.RuntimeInstallError, match="verification failed"):
            main.cmd_install(["managed", "--rebuild", "--yes"])
        assert path.read_text() == original
    else:
        assert main.cmd_install(["managed", "--rebuild", "--yes"]) == 0
        assert read_env(path)["INFERENCE_MANAGER_MANAGED_RUNTIME_DIR"] == "/verified/runtime"
        assert read_env(path)["INFERENCE_MANAGER_LLAMA_CPP_REF"] == "my-explicit-pin"
    assert len(called) == 1
    assert called[0][0] is backend
    assert callable(called[0][3].pop('choose_version'))
    assert called[0][3] == {"rebuild": True, "no_python_env": False}
