"""Stage 1 contracts and current manager integration without GPU runtimes."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest

from inference_manager.backend import BackendManager
from inference_manager.backends import load_backends
from inference_manager.contracts import (
    ConfigurationIdentity,
    RequestBinding,
    ResidentSnapshot,
    Resources,
)
from inference_manager.start_vllm import build_args


def configuration():
    return {
        "name": "example",
        "backend": "custom",
        "load_target": None,
        "args": {"nested": {"values": [1, 2]}},
        "paths": {},
        "environment": {"CUSTOM_OPTION": "initial"},
        "gpu_ids": ("GPU-example",),
        "offload_modes": ("release",),
        "memory": {
            "estimates": {"active": {"GPU-example": None}},
            "sharing_margin_gib": 2.0,
            "calibration_operations": 3,
            "exclusivity": "none",
            "concurrency": 1,
        },
    }


def identity():
    return ConfigurationIdentity("config", ("weights",), "install", ("gpu",), "patch")


def test_request_and_resident_own_deep_configuration_snapshots():
    original = configuration()
    binding = RequestBinding("request", "instance", original, identity(), kind="job")
    resident = ResidentSnapshot(
        "instance",
        original,
        identity(),
        "offloaded",
        Resources(),
        offload_mode="release",
    )

    original["args"]["nested"]["values"].append(3)
    original["environment"]["CUSTOM_OPTION"] = "changed"
    original["memory"]["estimates"]["active"]["GPU-example"] = 12.0

    for owned in (binding, resident):
        assert owned.configuration["args"]["nested"]["values"] == (1, 2)
        assert owned.configuration["environment"]["CUSTOM_OPTION"] == "initial"
        assert (
            owned.configuration["memory"]["estimates"]["active"]["GPU-example"] is None
        )
        with pytest.raises(TypeError):
            owned.configuration["args"]["nested"]["values"] = ()


def test_discovered_fake_backend_uses_existing_manager_lifecycle(tmp_path, monkeypatch):
    package = tmp_path / "contract_backends"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "custom.py").write_text(
        dedent("""\
        NAME = 'custom'
        DISPLAY_NAME = 'Custom test backend'
        RESERVED_ARGS = frozenset()
        from inference_manager.contracts import OffloadMode, Resources
        OFFLOAD_MODES = ("release",)
        INTERNAL_ROUTES = frozenset({'/release', '/restore'})
        calls = []
        def install_status(root, config_dir, env):
            return 'installed' if (root / 'installed').exists() else 'missing'
        def install(root, config_dir, env, *, rebuild=False):
            (root / 'installed').touch()
            return 0
        def build_command(target, args, names, **kwargs):
            calls.append(('build', target))
            return ['fake-server', target]
        def model_names(url, headers, record):
            calls.append(('ready', url))
            return [record['name']]
        def offload_modes(record, status):
            return (OffloadMode('release', Resources(host_gib=0), Resources()),)
        def offload(url, headers, record, mode): calls.append(('offload', url))
        def resume_offload(url, headers, record, mode): calls.append(('resume', url))
        def after_stop(record): calls.append(('stop', record['name']))
        """),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    plugins = load_backends("contract_backends")
    plugin = plugins["custom"]
    assert plugin.install_status(tmp_path, tmp_path, {}) == "missing"
    assert plugin.install(tmp_path, tmp_path, {}) == 0
    assert plugin.install_status(tmp_path, tmp_path, {}) == "installed"

    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode
    commands = []

    def launch(config, backend):
        commands.append(build_args(config, config["launch_env"], backend))
        return child

    manager = BackendManager(
        tmp_path,
        "http://127.0.0.1:8001",
        runtime_env={},
        parked_model_limit=1,
        backends=plugins,
    )
    monkeypatch.setattr("inference_manager.backend.launch_child", launch)
    monkeypatch.setattr(
        "inference_manager.backend.stop_child", lambda child: setattr(child, "returncode", 0)
    )
    monkeypatch.setattr(manager, "_next_port_locked", lambda: 19001)
    monkeypatch.setattr("inference_manager.backend.gpu_memory_snapshot", dict)
    monkeypatch.setattr(
        "inference_manager.backend.stream_child_logs", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "inference_manager.memory.MemoryCalibration._event", lambda *_args: None
    )
    monkeypatch.setattr(manager, "_watch_entry", lambda *args: None)
    record = {
        **configuration(),
        "load_target": "custom-model",
        "gpu_ids": (),
        "args": {},
    }
    try:
        instance = manager.start_instance(record)
        manager.select_instance(instance)
        assert manager.ready_instance(instance)
        manager.offload_instance(instance, "release")
        assert child.returncode is None
        manager.resume_instance(instance)
        assert manager.ready_instance(instance)
        assert manager.launch_status()["pid"] == child.pid
    finally:
        manager.close()
        sys.modules.pop("contract_backends.custom", None)
        sys.modules.pop("contract_backends", None)

    assert commands == [["fake-server", "custom-model"]]
    assert [name for name, _ in plugin.calls] == [
        "build",
        "ready",
        "offload",
        "resume",
        "ready",
        "ready",
        "stop",
    ]
    assert child.returncode == 0


def test_manager_starts_without_backend_runtime_imports(tmp_path):
    config_dir = tmp_path / "isolated config"
    config_dir.mkdir()
    (config_dir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (config_dir / ".env").write_text(
        "INFERENCE_MANAGER_BACKEND_API_KEY=test-only\n", encoding="utf-8"
    )
    code = dedent("""\
        import importlib.abc
        import sys

        blocked = {'torch', 'vllm', 'flashinfer', 'flashinfer_cubin'}
        class NoRuntimeImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition('.')[0] in blocked:
                    raise AssertionError('core imported backend runtime: ' + fullname)
                return None
        sys.meta_path.insert(0, NoRuntimeImports())

        from inference_manager import backend
        from inference_manager.app import ControlService
        from inference_manager.cli import main, profile
        backend.gpu_memory_snapshot = lambda: {}
        service = ControlService()
        service.start()
        try:
            assert service.list_models()['active_model'] is None
            assert not blocked.intersection(sys.modules)
            print('lightweight manager ready')
        finally:
            service.close()
        """)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("INFERENCE_MANAGER_")
    }
    env["INFERENCE_MANAGER_CONFIG_DIR"] = str(config_dir)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "lightweight manager ready" in completed.stdout
