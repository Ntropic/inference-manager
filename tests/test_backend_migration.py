from __future__ import annotations

import pytest
import yaml

from inference_manager.backends import comfyui, llama_cpp, vllm
from inference_manager.config import config_environment
from inference_manager.migration import migrate_config
from inference_manager.registry import Registry


def test_runtime_migration_pins_only_existing_paths(tmp_path) -> None:
    root = tmp_path / "package"
    config = tmp_path / "config"
    assert vllm.migrate_environment(root, config, {}) == {}
    assert llama_cpp.migrate_environment(root, config, {}) == {}
    (root / ".venv").mkdir(parents=True)
    runtime = root / "run/backends/llama.cpp"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "bin/llama-server").touch()
    source = root / "run/builds/llama.cpp-b123"
    source.mkdir(parents=True)

    assert vllm.migrate_environment(root, config, {}) == {
        "INFERENCE_MANAGER_VLLM_RUNTIME_DIR": str(root / ".venv"),
    }
    assert llama_cpp.migrate_environment(
        root, config, {"INFERENCE_MANAGER_LLAMA_CPP_REF": "b123"}
    ) == {
        "INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR": str(runtime),
        "INFERENCE_MANAGER_LLAMA_CPP_SOURCE_DIR": str(source),
        "INFERENCE_MANAGER_LLAMA_SERVER_BIN": str(runtime / "bin/llama-server"),
    }


def test_runtime_migration_preserves_external_paths_and_present_empty_values(
    tmp_path,
) -> None:
    (tmp_path / ".venv").mkdir()
    (tmp_path / "run/backends/llama.cpp").mkdir(parents=True)
    env = {
        "INFERENCE_MANAGER_VLLM_RUNTIME_DIR": "",
        "INFERENCE_MANAGER_LLAMA_CPP_RUNTIME_DIR": "/external/runtime",
        "INFERENCE_MANAGER_LLAMA_CPP_SOURCE_DIR": "",
        "INFERENCE_MANAGER_LLAMA_SERVER_BIN": "",
        "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": "/external/comfy",
        "INFERENCE_MANAGER_COMFYUI_PYTHON": "",
    }
    for plugin in (vllm, llama_cpp, comfyui):
        assert plugin.migrate_environment(tmp_path, tmp_path / "config", env) == {}


def test_legacy_binary_and_python_relative_paths_keep_their_original_base(
    tmp_path,
) -> None:
    root = tmp_path / "package"
    config = tmp_path / "config"
    assert llama_cpp.migrate_environment(
        root, config, {"INFERENCE_MANAGER_LLAMA_SERVER_BIN": "bin/custom-server"}
    ) == {
        "INFERENCE_MANAGER_LLAMA_SERVER_BIN": str(root / "bin/custom-server"),
    }
    assert comfyui.migrate_environment(
        root,
        config,
        {
            "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": "../comfy",
            "INFERENCE_MANAGER_COMFYUI_PYTHON": ".venv/bin/python",
        },
    ) == {"INFERENCE_MANAGER_COMFYUI_PYTHON": str(tmp_path / "comfy/.venv/bin/python")}
    assert (
        comfyui.migrate_environment(
            root,
            config,
            {
                "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": "../comfy",
                "INFERENCE_MANAGER_COMFYUI_PYTHON": "python3",
            },
        )
        == {}
    )


def test_migration_does_not_rewrite_symlinked_llama_executable_to_build_target(
    tmp_path,
) -> None:
    runtime = tmp_path / "run/backends/llama.cpp/bin"
    runtime.mkdir(parents=True)
    target = tmp_path / "run/builds/llama-server"
    target.parent.mkdir(parents=True)
    target.touch()
    (runtime / "llama-server").symlink_to(target)
    updates = llama_cpp.migrate_environment(tmp_path, tmp_path / "config", {})
    assert updates["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] == str(runtime / "llama-server")
    updates = llama_cpp.migrate_environment(
        tmp_path,
        tmp_path / "config",
        {
            "INFERENCE_MANAGER_LLAMA_SERVER_BIN": "run/backends/llama.cpp/bin/llama-server",
        },
    )
    assert updates["INFERENCE_MANAGER_LLAMA_SERVER_BIN"] == str(runtime / "llama-server")


def test_comfy_migration_preserves_venv_python_symlink(tmp_path) -> None:
    checkout = tmp_path / "comfy"
    executable = checkout / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    base_python = tmp_path / "python3"
    base_python.touch()
    executable.symlink_to(base_python)
    updates = comfyui.migrate_environment(
        tmp_path,
        tmp_path / "config",
        {
            "INFERENCE_MANAGER_COMFYUI_SOURCE_DIR": str(checkout),
            "INFERENCE_MANAGER_COMFYUI_PYTHON": ".venv/bin/python",
        },
    )
    assert updates["INFERENCE_MANAGER_COMFYUI_PYTHON"] == str(executable)


@pytest.mark.parametrize("environment_checkout", ["", "another-checkout"])
def test_comfy_migration_preserves_interpreter_under_catalog_checkout(
    tmp_path,
    monkeypatch,
    environment_checkout,
) -> None:
    config = tmp_path / "config"
    config.mkdir()
    checkout = tmp_path / "catalog-checkout"
    checkout.mkdir()
    (checkout / "main.py").touch()
    (config / ".env").write_text(
        "INFERENCE_MANAGER_COMFYUI_PYTHON=.venv/bin/python\n"
        f"INFERENCE_MANAGER_COMFYUI_SOURCE_DIR={environment_checkout}\n"
    )
    (config / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "models": {
                    "images": {
                        "backend": "comfyui",
                        "load_target": str(checkout),
                        "variants": {
                            "alternate": {
                                "launch_env": {
                                    "INFERENCE_MANAGER_COMFYUI_PYTHON": ".alternate/bin/python"
                                }
                            }
                        },
                    }
                }
            }
        )
    )
    monkeypatch.setattr(
        "inference_manager.migration.load_backends", lambda: {"comfyui": comfyui}
    )
    monkeypatch.setattr(comfyui.shutil, "which", lambda command, **_kwargs: command)

    def command(registry, selector):
        record = registry.get_model(selector)
        env = {
            **config_environment(config, {}),
            **record["launch_env"],
            "INFERENCE_MANAGER_CONFIG_DIR": str(config),
        }
        return comfyui.build_command(
            record["load_target"],
            record["args"],
            [],
            host="127.0.0.1",
            port=8001,
            api_key="",
            root=tmp_path,
            env=env,
        )

    before = Registry(
        config / "models.yaml", tmp_path / "cache", backends={"comfyui": comfyui}
    )
    original = {
        selector: command(before, selector)
        for selector in ("images", "images@alternate")
    }
    assert original["images"][0] == str(checkout / ".venv/bin/python")
    assert original["images@alternate"][0] == str(checkout / ".alternate/bin/python")
    migrate_config(config, environment={})
    after = Registry(
        config / "config.yaml", tmp_path / "cache", backends={"comfyui": comfyui}
    )
    assert {selector: command(after, selector) for selector in original} == original
