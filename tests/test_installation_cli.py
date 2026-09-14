import argparse
import errno
from types import SimpleNamespace

import pytest

from inference_manager import gpu
from inference_manager.cli import main
from inference_manager.config import read_env, remove_unused_cache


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
    monkeypatch.setattr(main, "install_config_dir", lambda: tmp_path)
    monkeypatch.setattr(main, "load_backends", lambda: {backend.NAME: backend})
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
            main.cmd_install(["managed", "--rebuild"])
        assert path.read_text() == original
    else:
        assert main.cmd_install(["managed", "--rebuild"]) == 0
        assert read_env(path)["INFERENCE_MANAGER_MANAGED_RUNTIME_DIR"] == "/verified/runtime"
        assert read_env(path)["INFERENCE_MANAGER_LLAMA_CPP_REF"] == "my-explicit-pin"
    assert len(called) == 1
    assert called[0][0] is backend
    assert called[0][3] == {"rebuild": True, "no_python_env": False}
