from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from inference_manager.backends import BackendPluginError, comfyui, llama_cpp
from inference_manager.catalog import resolve_record_paths
from inference_manager.registry import Registry
from inference_manager.runtime import launch_environment
from inference_manager.start_vllm import launch_child


def test_shared_path_walker_calls_plugin_once_per_record_without_mutation(tmp_path):
    record = {
        "name": "root",
        "variants": {
            "child": {
                "name": "child",
                "variants": {"nested": {"name": "nested", "load_target": "./model"}},
            }
        },
    }
    original = deepcopy(record)
    visited = []

    def native_paths(value, directory):
        visited.append(value["name"])
        value["paths"] = {"native": "native-file"}
        return value

    resolved = resolve_record_paths(
        record, tmp_path, SimpleNamespace(resolve_record_paths=native_paths)
    )
    assert visited == ["root", "child", "nested"]
    nested = resolved["variants"]["child"]["variants"]["nested"]
    assert nested["load_target"] == str(tmp_path / "model")
    assert nested["paths"]["native"] == str(tmp_path / "native-file")
    assert record == original


def test_llama_native_cache_and_modern_executable_share_config_base(tmp_path) -> None:
    config = tmp_path / "config"
    config.mkdir()
    (config / "config.yaml").write_text("{}\n")
    env = {
        "INFERENCE_MANAGER_CONFIG_DIR": str(config),
        "LLAMA_CACHE": "storage/gguf",
        "INFERENCE_MANAGER_LLAMA_SERVER_BIN": "bin/llama-server",
        "INFERENCE_MANAGER_ROOT": str(tmp_path / "unrelated"),
        "CUDA_HOME": "",
        "PATH": "inherited-path",
    }
    original = dict(env)
    resolved = llama_cpp.resolve_environment(env, config)
    assert resolved["LLAMA_CACHE"] == str(config / "storage/gguf")
    assert resolved["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] == str(config / "bin/llama-server")
    assert resolved["CUDA_HOME"] == ""
    assert resolved["PATH"] == "inherited-path"
    assert launch_environment(llama_cpp, config, env) == resolved
    assert env == original
    (config / "config.yaml").unlink()
    assert llama_cpp.resolve_environment(env, config)[
        "INFERENCE_MANAGER_LLAMA_SERVER_BIN"
    ] == str(tmp_path / "unrelated/bin/llama-server")
    assert (
        llama_cpp.resolve_environment({"LLAMA_CACHE": ""}, config)["LLAMA_CACHE"] == ""
    )


def test_comfy_interpreter_resolution_preserves_venv_and_legacy_base(tmp_path) -> None:
    config = tmp_path / "config"
    config.mkdir()
    (config / "config.yaml").write_text("{}\n")
    python = config / "env/bin/python"
    python.parent.mkdir(parents=True)
    target = tmp_path / "system-python"
    target.touch()
    python.symlink_to(target)
    env = {
        "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": "source",
        "INFERENCE_MANAGER_COMFYUI_PYTHON": "env/bin/python",
    }
    resolved = comfyui.resolve_environment(env, config)
    assert resolved["INFERENCE_MANAGER_COMFYUI_SOURCE_DIR"] == str(config / "source")
    assert resolved["INFERENCE_MANAGER_COMFYUI_PYTHON"] == str(python)
    assert (
        comfyui.resolve_environment({"INFERENCE_MANAGER_COMFYUI_PYTHON": "python3"}, config)[
            "INFERENCE_MANAGER_COMFYUI_PYTHON"
        ]
        == "python3"
    )
    assert (
        comfyui.resolve_environment({"INFERENCE_MANAGER_COMFYUI_PYTHON": ""}, config)[
            "INFERENCE_MANAGER_COMFYUI_PYTHON"
        ]
        == ""
    )
    (config / "config.yaml").unlink()
    assert (
        comfyui.resolve_environment(env, config)["INFERENCE_MANAGER_COMFYUI_PYTHON"]
        == "env/bin/python"
    )  # The legacy record chooses its actual checkout.


def test_comfy_native_model_paths_are_relative_to_each_fragment(tmp_path) -> None:
    (tmp_path / "config.yaml").write_text("{}\n")
    directory = tmp_path / "backends/comfyui/nested"
    directory.mkdir(parents=True)
    (directory / "images.yaml").write_text(
        "models:\n  images:\n    args:\n      extra-model-paths-config: models.yaml\n"
        "    variants:\n      alternate:\n        args:\n          extra-model-paths-config: [other.yaml, ../shared.yaml]\n"
    )
    registry = Registry(tmp_path / "config.yaml", tmp_path / "cache")
    assert registry.get_resolved_configuration("images")["args"][
        "extra-model-paths-config"
    ] == str(directory / "models.yaml")
    assert registry.get_resolved_configuration("images@alternate")["args"][
        "extra-model-paths-config"
    ] == [
        str(directory / "other.yaml"),
        str(directory.parent / "shared.yaml"),
    ]
    assert (
        "extra-model-paths-config: models.yaml"
        in (directory / "images.yaml").read_text()
    )


@pytest.mark.parametrize("value", [1, True, ["file.yaml", {}]])
def test_comfy_native_paths_reject_invalid_values(value, tmp_path) -> None:
    record = {"args": {"extra-model-paths-config": value}}
    original = deepcopy(record)
    with pytest.raises(BackendPluginError, match="extra-model-paths-config"):
        comfyui.resolve_record_paths(record, tmp_path)
    assert record == original


def test_native_model_paths_can_be_disabled_by_a_variant(tmp_path) -> None:
    record = {
        "args": {"extra-model-paths-config": "models.yaml"},
        "variants": {
            "plain": {"args": {"extra-model-paths-config": None}},
        },
    }
    resolved = resolve_record_paths(record, tmp_path, comfyui)
    assert resolved["variants"]["plain"]["args"]["extra-model-paths-config"] is None


def test_resolved_configuration_and_child_use_same_native_environment(
    tmp_path, monkeypatch
) -> None:
    from inference_manager.backend import BackendManager

    (tmp_path / "config.yaml").write_text("{}\n")
    (tmp_path / ".env").write_text("LLAMA_CACHE=cache/base\n")
    directory = tmp_path / "backends/llama_cpp"
    directory.mkdir(parents=True)
    (directory / "models.yaml").write_text(
        "models:\n  local:\n    load_target: /models/local.gguf\n"
        "    gpu_ids: [GPU-A, GPU-B]\n"
        "    launch_env:\n      LLAMA_CACHE: cache/entry\n"
        "      EMPTY_NATIVE_SETTING: ''\n      INFERENCE_MANAGER_PUBLIC_API_KEY: secret\n"
    )
    calls = []
    native_resolve = llama_cpp.resolve_environment

    def resolve(env, base):
        calls.append("resolve")
        return native_resolve(env, base)

    def prepare(env):
        calls.append("prepare")
        return {**env, "NATIVE_PREPARED": "1"}

    monkeypatch.setattr(llama_cpp, "resolve_environment", resolve)
    monkeypatch.setattr(llama_cpp, "prepare_environment", prepare, raising=False)
    registry = Registry(tmp_path / "config.yaml", tmp_path / "cache")
    resolved = registry.get_resolved_configuration("local")
    manager = BackendManager(tmp_path, "http://127.0.0.1:8001", backends=registry.backends)
    config = manager._launch_config(
        manager._managed_record(manager._record(resolved)), 8001
    )
    seen = {}
    monkeypatch.setattr(
        "inference_manager.start_vllm.subprocess.Popen",
        lambda *_args, **kwargs: seen.update(kwargs) or SimpleNamespace(pid=123),
    )
    monkeypatch.setenv("LLAMA_CACHE", "wrong")
    monkeypatch.setenv("EMPTY_NATIVE_SETTING", "wrong")
    launch_child(config, llama_cpp)
    assert calls == ["resolve", "prepare"]
    assert (
        seen["env"]["LLAMA_CACHE"]
        == resolved["environment"]["LLAMA_CACHE"]
        == str(directory / "cache/entry")
    )
    assert seen["env"]["NATIVE_PREPARED"] == "1"
    assert seen["env"]["EMPTY_NATIVE_SETTING"] == ""
    assert "INFERENCE_MANAGER_PUBLIC_API_KEY" not in seen["env"]
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-A,GPU-B"
    assert config["device_env"]["CUDA_VISIBLE_DEVICES"] == "GPU-A,GPU-B"


def test_native_launch_environment_paths_follow_the_declaring_yaml(tmp_path) -> None:
    fragment = tmp_path / "nested"
    record = {
        "launch_env": {
            "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": "comfy",
            "INFERENCE_MANAGER_COMFYUI_PYTHON": "env/bin/python",
        },
        "variants": {"alt": {"launch_env": {"INFERENCE_MANAGER_COMFYUI_PYTHON": "python3"}}},
    }
    resolved = resolve_record_paths(record, fragment, comfyui)
    assert resolved["launch_env"] == {
        "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": str(fragment / "comfy"),
        "INFERENCE_MANAGER_COMFYUI_PYTHON": str(fragment / "env/bin/python"),
    }
    assert (
        resolved["variants"]["alt"]["launch_env"]["INFERENCE_MANAGER_COMFYUI_PYTHON"]
        == "python3"
    )
    assert record["launch_env"]["INFERENCE_MANAGER_COMFYUI_PYTHON"] == "env/bin/python"
