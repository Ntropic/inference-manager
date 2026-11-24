from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inference_manager.config import (
    CONFIG_DIR_ENV,
    backend_paths,
    config_environment,
    config_path,
    find_config_dir,
    gateway_ports,
    huggingface_cache_dir,
    install_config_dir,
    resolve_path,
)


def write_config(path: Path, env: str = "") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    if env:
        (path / ".env").write_text(env, encoding="utf-8")


def test_config_resolution_order(tmp_path: Path) -> None:
    home = tmp_path / "home"
    package_dir = tmp_path / "install" / "inference_manager"
    configured = tmp_path / "explicit"
    package_dir.mkdir(parents=True)
    write_config(package_dir.parent / ".inference-manager")
    write_config(home / ".inference-manager")
    write_config(configured)

    assert (
        find_config_dir(package_dir, home, {CONFIG_DIR_ENV: str(configured)})
        == configured
    )
    assert find_config_dir(package_dir, home, {}) == (home / ".inference-manager").resolve()


def test_explicit_selection_never_falls_back_to_another_env(tmp_path):
    home = tmp_path / "home"
    write_config(home / ".inference-manager", "VALUE=other\n")
    with pytest.raises(FileNotFoundError):
        find_config_dir(home=home, environ={CONFIG_DIR_ENV: str(tmp_path / "absent")})


def test_rename_migrates_legacy_config_and_storage(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    legacy = home / ".llm-control"
    write_config(legacy, f'LLM_CONTROL_VLLM_SOURCE_DIR="source with spaces"\nINFERENCE_MANAGER_ROOT={tmp_path}/external\n')
    (legacy / "source with spaces").mkdir()
    (legacy / "source with spaces/model.bin").write_bytes(b"weights")
    canonical = home / ".inference-manager"
    assert install_config_dir(home=home, environ={}) == canonical
    assert not legacy.exists()
    assert find_config_dir(home=home, environ={}) == canonical
    paths = backend_paths(canonical, "vllm", config_environment(canonical, {}))
    assert paths == {"runtime": str(canonical / "runtimes/vllm"), "source": str(canonical / "source with spaces")}
    assert (canonical / "source with spaces/model.bin").read_bytes() == b"weights"
    assert install_config_dir(home=home, environ={}) == canonical
    explicit = tmp_path / "external"
    write_config(explicit)
    assert find_config_dir(home=home, environ={"LLM_CONTROL_CONFIG_DIR": str(explicit)}) == explicit


def test_legacy_env_is_normalized_before_precedence_and_secret_filtering(tmp_path):
    write_config(tmp_path, 'LLM_CONTROL_PORT=9100\nLLM_CONTROL_PUBLIC_API_KEY=old\nINFERENCE_MANAGER_PUBLIC_API_KEY=\nLLM_CONTROL_CONFIG_DIR=/ignored\n')
    merged = config_environment(tmp_path, {"INFERENCE_MANAGER_PORT": "8000", "LLM_CONTROL_BACKEND_API_KEY": "inherited"})
    assert merged["INFERENCE_MANAGER_PORT"] == "9100"
    assert merged["INFERENCE_MANAGER_PUBLIC_API_KEY"] == ""
    assert merged["INFERENCE_MANAGER_BACKEND_API_KEY"] == "inherited"
    assert CONFIG_DIR_ENV not in merged
    assert not any(key.startswith("LLM_CONTROL_") for key in merged)


def test_modern_cache_uses_native_locations_and_legacy_preserves_previous_default(tmp_path):
    (tmp_path / "config.yaml").write_text("{}\n")
    assert config_path(tmp_path).name == "config.yaml"
    assert huggingface_cache_dir(tmp_path, {"HF_HOME": "native"}) == tmp_path / "native/hub"
    assert huggingface_cache_dir(tmp_path, {"HF_HOME": "ignored", "HF_HUB_CACHE": "hub"}) == tmp_path / "hub"
    assert huggingface_cache_dir(tmp_path, {"HF_HOME": ""}) == tmp_path / "hub"
    assert huggingface_cache_dir(tmp_path, {"XDG_CACHE_HOME": ""}) == tmp_path / "huggingface/hub"
    (tmp_path / "config.yaml").unlink()
    write_config(tmp_path)
    assert huggingface_cache_dir(tmp_path, {}) == tmp_path / "hf-cache"


def test_gateway_settings_validate_ranges_and_collisions():
    assert gateway_ports({"INFERENCE_MANAGER_PORT": "9100", "INFERENCE_MANAGER_LLAMA_CPP_PORT": "9102"}, ["llama.cpp"]) == {"manager": 9100, "llama.cpp": 9102}
    for value in ("", "0", "65536", "abc", "-1"):
        with pytest.raises(ValueError, match="between"):
            gateway_ports({"INFERENCE_MANAGER_PORT": value})
    with pytest.raises(ValueError, match="conflicts"):
        gateway_ports({"INFERENCE_MANAGER_VLLM_PORT": "8000"}, ["vllm"])


def test_selected_env_precedes_huggingface_import_and_does_not_leak(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    write_config(first, 'HF_HOME="native cache"\nHF_TOKEN=\nONLY_FIRST=present\nLLM_CONTROL_PUBLIC_API_KEY=\n')
    write_config(second)
    code = """
import json, os, sys
from pathlib import Path
from inference_manager.app import ControlService
from inference_manager.config import config_environment
from huggingface_hub.constants import HF_HOME
first, second = map(Path, sys.argv[1:])
assert Path(HF_HOME) == first / 'native cache'
assert os.environ['HF_TOKEN'] == ''
assert os.environ['INFERENCE_MANAGER_PUBLIC_API_KEY'] == ''
assert not any(key.startswith('LLM_CONTROL_') for key in os.environ)
other = config_environment(second)
assert 'ONLY_FIRST' not in other
assert other['HF_TOKEN'] == 'inherited-test-value'
assert other['INFERENCE_MANAGER_PUBLIC_API_KEY'] == 'inherited-key'
print('environment checked')
"""
    env = {key: value for key, value in os.environ.items() if not key.startswith(('INFERENCE_MANAGER_', 'LLM_CONTROL_', 'HF_', 'HUGGINGFACE_', 'HUGGING_FACE_'))}
    env.update(LLM_CONTROL_CONFIG_DIR=str(first), LLM_CONTROL_PUBLIC_API_KEY="inherited-key", HF_TOKEN="inherited-test-value")
    result = subprocess.run([sys.executable, "-c", code, str(first), str(second)], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "environment checked" in result.stdout


def test_native_adapter_import_retains_already_resolved_child_environment(tmp_path):
    write_config(tmp_path, "CUDA_VISIBLE_DEVICES=GPU-global\n")
    env = {
        **os.environ,
        "INFERENCE_MANAGER_CONFIG_DIR": str(tmp_path),
        "INFERENCE_MANAGER_CHILD_ENV_RESOLVED": "1",
        "CUDA_VISIBLE_DEVICES": "GPU-entry",
    }
    result = subprocess.run(
        [sys.executable, "-c", "import inference_manager, os; assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-entry'"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_migration_env_quoting_preserves_spaces_and_backslashes(tmp_path):
    from inference_manager.config import read_env
    from inference_manager.migration import _env_text

    values = {"PATH_VALUE": r'C:\Directory With Spaces\python.exe', "EMPTY": "", "QUOTE": 'a"b'}
    path = tmp_path / ".env"
    path.write_text(_env_text("# keep\nEMPTY=old\n", values))
    assert read_env(path) == values
    assert json.loads(json.dumps(read_env(path))) == values


def test_env_file_wins_by_presence_including_empty(tmp_path: Path) -> None:
    config = tmp_path / ".inference-manager"
    write_config(config, "FROM_FILE=yes\nEMPTY=\nQUOTED='value'\n")

    merged = config_environment(
        config,
        {"FROM_FILE": "no", "EMPTY": "process", "PROCESS_ONLY": "kept"},
    )

    assert merged["FROM_FILE"] == "yes"
    assert merged["EMPTY"] == ""
    assert merged["QUOTED"] == "value"
    assert merged["PROCESS_ONLY"] == "kept"


def test_config_selector_is_process_only(tmp_path: Path) -> None:
    config = tmp_path / ".inference-manager"
    write_config(config, f"{CONFIG_DIR_ENV}=/from-file\n")

    assert (
        config_environment(config, {CONFIG_DIR_ENV: "/from-process"})[CONFIG_DIR_ENV]
        == "/from-process"
    )
    assert CONFIG_DIR_ENV not in config_environment(config, {})


def test_relative_paths_resolve_from_config(tmp_path: Path) -> None:
    config = tmp_path / ".inference-manager"
    assert resolve_path(config, "models/cache") == (config / "models/cache").resolve()
    assert (
        resolve_path(config, tmp_path / "absolute") == (tmp_path / "absolute").resolve()
    )


def test_install_copies_shipped_defaults(tmp_path: Path) -> None:
    package_dir = tmp_path / "install" / "inference_manager"
    source = package_dir.parent / ".inference-manager"
    home = tmp_path / "home"
    package_dir.mkdir(parents=True)
    write_config(source)
    (source / ".env.example").write_text("PORT=8000\n", encoding="utf-8")
    (source / ".env").write_text("SECRET=do-not-copy\n", encoding="utf-8")
    (source / "models.yaml.bak").write_text("secret backup\n", encoding="utf-8")
    (source / "bugfixes").mkdir()
    (source / "VLLM_UPSTREAM_TRACKER.md").write_text(
        "tracker\n", encoding="utf-8"
    )

    target = install_config_dir(package_dir, home, {})

    assert target == (home / ".inference-manager").resolve()
    assert (target / "config.yaml").is_file()
    assert not (target / "models.yaml").exists()
    assert (target / "bugfixes").is_dir()
    assert (target / "VLLM_UPSTREAM_TRACKER.md").read_text(encoding="utf-8") == (
        "tracker\n"
    )
    assert (target / ".env").read_text(encoding="utf-8") == "PORT=8000\n"
    assert (target / ".env").stat().st_mode & 0o777 == 0o600
    assert not (target / "models.yaml.bak").exists()


def test_install_preserves_existing_catalog_and_backend_edits(tmp_path):
    package_dir = tmp_path / "install/inference_manager"
    package_dir.mkdir(parents=True)
    source = package_dir.parent / ".inference-manager"
    write_config(source)
    (source / "backends/custom").mkdir(parents=True)
    (source / "backends/custom/plugin.py").write_text("shipped")
    (source / "backends/custom/new.py").write_text("new")
    live = tmp_path / "home/.inference-manager"
    live.mkdir(parents=True)
    (live / "config.yaml").write_text("# local settings\n{}\n")
    (live / "backends/custom").mkdir(parents=True)
    (live / "backends/custom/plugin.py").write_text("local edits")
    install_config_dir(package_dir, tmp_path / "home", {})
    assert (live / "config.yaml").read_text() == "# local settings\n{}\n"
    assert (live / "backends/custom/plugin.py").read_text() == "local edits"
    assert (live / "backends/custom/new.py").read_text() == "new"
    assert (live / "models/models.yaml").is_file()
    assert (live / "models").is_dir()
    assert (live / "monkey_patches").is_dir()
    assert not (live / "models.yaml").exists()


def test_first_install_copies_modular_model_fragments(tmp_path):
    package_dir = tmp_path / "install/inference_manager"
    package_dir.mkdir(parents=True)
    source = package_dir.parent / ".inference-manager"
    (source / "models/nested").mkdir(parents=True)
    (source / "config.yaml").write_text("autoload: false\n")
    (source / "models/nested.yaml").write_text("backend_defaults: {vllm: {}}\n")
    model = source / "models/nested/chat.yaml"
    model.write_text("models: {chat: {backend: vllm, load_target: org/model}}\n")
    target = install_config_dir(package_dir, tmp_path / "home", {})
    assert (target / "models/nested/chat.yaml").read_text() == model.read_text()
    assert not (target / "models.yaml").exists()
    assert not (target / "models.portable.yaml").exists()


def test_install_rejects_nested_seed_destination(tmp_path):
    package = tmp_path / "inference_manager"
    package.mkdir()
    source = tmp_path / ".inference-manager"
    write_config(source)
    target = source / "local-config"
    with pytest.raises(ValueError, match="nested"):
        install_config_dir(package, tmp_path / "home", {CONFIG_DIR_ENV: str(target)})
    assert not target.exists()


def test_bundled_inkling_profiles_resolve_local_checkpoint_and_offload():
    from inference_manager.registry import Registry

    config = Path(__file__).resolve().parents[1] / '.inference-manager'
    registry = Registry(config, Path('/tmp/inkling-cache-test'))
    official = registry.get_model('inkling2:mini-nvfp4')
    pruned = registry.get_model('inkling2:mini-nvfp4-pruned')
    assert pruned['load_target'] == '/models/pruned/Inkling-2-Mini-latin-all'
    assert pruned['args'] == official['args']
    for name in ('inkling2:mini-nvfp4', 'inkling2:mini-nvfp4-pruned'):
        offload = registry.get_model(name + '@offload')
        assert offload['args']['kv-offloading-size'] == 16
        assert offload['args']['kv-cache-dtype'] == 'fp8'
        assert offload['args']['max-model-len'] == 262144
        assert offload['monkey_patches']


def test_inkling_dspark_offload_combines_both_modes():
    from inference_manager.registry import Registry

    config = Path(__file__).resolve().parents[1] / '.inference-manager'
    registry = Registry(config, Path('/tmp/inkling-cache-test'))
    for name in ('inkling2:mini-nvfp4', 'inkling2:mini-nvfp4-pruned'):
        model = registry.get_model(name + '@dspark-offload')
        assert model['args']['kv-offloading-size'] == 16
        assert model['args']['speculative-config'] == {
            'method': 'dspark', 'num_speculative_tokens': 7,
            'draft_sample_method': 'probabilistic',
        }
        assert model['monkey_patches']
