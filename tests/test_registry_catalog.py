from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager.catalog import load_yaml
from inference_manager.registry import Registry


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def plugin():
    return SimpleNamespace(
        __name__="plugins.custom",
        NAME="custom",
        RESERVED_ARGS=frozenset(),
        OFFLOAD_MODES=frozenset({"sleep"}),
    )


def test_modular_paths_and_dependencies_follow_declaring_yaml(tmp_path, plugin):
    root = write(
        tmp_path / "config.yaml",
        "paths: {source: ./source}\nlaunch_env: {SHARED: root}\n",
    )
    write(
        tmp_path / "backends/custom/models.yaml",
        "defaults:\n  args: {tokenizer: ./tokenizer}\n  paths: {runtime: runtime}\n  dependencies: {base: ./base}\nmodels: {}\n",
    )
    source = write(
        tmp_path / "backends/custom/family/models.yaml",
        "models:\n  local:\n    load_target: ./weights\n    dependencies: {draft: ../draft}\n    paths: {storage: local-models}\n    variants:\n      alternate:\n        args: {draft: '${dependency:variant}'}\n        dependencies: {variant: ./variant}\n        paths: {workflows: ./graphs}\n",
    )
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    record = registry.get_model("local@alternate")
    assert record["load_target"] == str(source.parent / "weights")
    assert record["args"]["tokenizer"] == str(tmp_path / "backends/custom/tokenizer")
    assert record["resolved_dependencies"]["base"] == str(
        tmp_path / "backends/custom/base"
    )
    assert record["resolved_dependencies"]["draft"] == str(
        tmp_path / "backends/custom/draft"
    )
    assert record["args"]["draft"] == str(source.parent / "variant")
    assert registry.source_path("local@alternate") == source
    resolved = registry.get_resolved_configuration("local@alternate")
    assert resolved["paths"] == {
        "source": str(tmp_path / "source"),
        "runtime": str(tmp_path / "backends/custom/runtime"),
        "storage": str(source.parent / "local-models"),
        "workflows": str(source.parent / "graphs"),
    }
    assert resolved["environment"]["SHARED"] == "root"
    assert load_yaml(source)["models"]["local"]["load_target"] == "./weights"


def test_registry_save_and_remove_preserve_unrelated_files(tmp_path, plugin):
    root = write(
        tmp_path / "config.yaml",
        "# manager comments\nmemory: {sharing_margin_gib: 3}\n",
    )
    first = write(
        tmp_path / "backends/custom/one.yaml", "models: {one: {load_target: org/one}}\n"
    )
    second = write(
        tmp_path / "backends/custom/two.yaml",
        "# local notes\nmodels: {two: {load_target: org/two}}\n",
    )
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    originals = {path: path.read_bytes() for path in (root, first, second)}
    registry.save(registry.load())
    assert {path: path.read_bytes() for path in originals} == originals
    data = registry.load()
    data["models"]["one"]["args"] = {"batch": 2}
    registry.save(data)
    assert load_yaml(first)["models"]["one"]["args"] == {"batch": 2}
    assert root.read_bytes() == originals[root]
    assert second.read_bytes() == originals[second]
    registry.remove_model("one")
    assert load_yaml(first)["models"] == {}
    assert second.read_bytes() == originals[second]
    assert root.read_bytes() == originals[root]


def test_removing_default_variant_updates_only_root_and_owner(tmp_path, plugin):
    root = write(tmp_path / "config.yaml", "default_model: one@fast\n")
    first = write(
        tmp_path / "backends/custom/one.yaml",
        "models: {one: {load_target: org/one, variants: {fast: {}}}}\n",
    )
    second = write(
        tmp_path / "backends/custom/two.yaml", "models: {two: {load_target: org/two}}\n"
    )
    original = second.read_bytes()
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    assert registry.get_model("one@fast")["variant"] == "fast"
    registry.remove_model("one")
    assert load_yaml(root)["default_model"] is None
    assert load_yaml(first)["models"] == {}
    assert second.read_bytes() == original


def test_policy_resolves_global_backend_entry_and_variant_once(tmp_path, plugin):
    root = write(
        tmp_path / "config.yaml",
        "gpu_ids: [GPU-root]\noffload_modes: [sleep]\nmemory:\n  sharing_margin_gib: 2\n  estimates: {active: {GPU-a: 8, GPU-b: 4}}\n",
    )
    write(
        tmp_path / ".env",
        "INFERENCE_MANAGER_GPU_IDS=GPU-env\nINFERENCE_MANAGER_CUSTOM_GPU_IDS=GPU-backend-env\n",
    )
    write(
        tmp_path / "backends/custom/models.yaml",
        "defaults:\n  memory: {calibration_operations: 4}\nmodels: {}\n",
    )
    write(
        tmp_path / "backends/custom/entry.yaml",
        "models:\n  one:\n    load_target: org/one\n    memory: {estimates: {active: {GPU-a: 10}}}\n    variants:\n      fast:\n        gpu_ids: []\n        memory: {sharing_margin_gib: 3, estimates: {active: {GPU-b: null}}}\n",
    )
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    base = registry.get_resolved_configuration("one")
    assert base["gpu_ids"] == ("GPU-backend-env",)
    assert base["offload_modes"] == ("sleep",)
    assert base["memory"]["calibration_operations"] == 4
    variant = registry.get_resolved_configuration("one@fast")
    assert variant["gpu_ids"] == ()
    assert variant["memory"]["estimates"]["active"] == {"GPU-a": 10, "GPU-b": None}
    assert variant["memory"]["sharing_margin_gib"] == 3
    assert variant["scheduling_policy"] == "fair"


def test_root_unknown_settings_and_unused_backend_defaults_are_rejected(
    tmp_path, plugin
):
    root = write(tmp_path / "config.yaml", "api_model_swiching: true\n")
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    with pytest.raises(ValueError, match="unknown manager settings"):
        registry.load()
    root.write_text("{}\n", encoding="utf-8")
    write(
        tmp_path / "backends/custom/models.yaml",
        "defaults: {memory: {sharing_margin_gib: -1}}\nmodels: {}\n",
    )
    with pytest.raises(ValueError, match="non-negative"):
        registry.load()


def test_legacy_config_rejects_duplicate_keys_and_resolves_local_dependency(
    tmp_path, plugin
):
    root = write(
        tmp_path / "models.yaml",
        "models:\n  one:\n    backend: custom\n    load_target: org/one\n    dependencies: {draft: ./draft}\n",
    )
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    assert registry.get_model("one")["resolved_dependencies"]["draft"] == str(
        tmp_path / "draft"
    )
    assert registry.load()["autoload"] is True
    root.write_text("models: {}\nmodels: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate YAML key"):
        registry.load()


def test_save_validates_settings_before_writing_and_can_clear_an_override(
    tmp_path, plugin
):
    root = write(tmp_path / "config.yaml", "gpu_ids: [GPU-one]\n")
    fragment = write(
        tmp_path / "backends/custom/models.yaml",
        "models: {one: {load_target: org/one}}\n",
    )
    registry = Registry(root, tmp_path / "cache", backends={"custom": plugin})
    original = {path: path.read_bytes() for path in (root, fragment)}
    data = registry.load()
    data["api_model_swiching"] = True
    with pytest.raises(ValueError, match="unknown manager settings"):
        registry.save(data)
    assert {path: path.read_bytes() for path in original} == original
    data = registry.load()
    data.pop("gpu_ids")
    registry.save(data)
    assert "gpu_ids" not in load_yaml(root)
    assert fragment.read_bytes() == original[fragment]


def test_monkey_patch_layers_resolve_their_own_sources_and_append(tmp_path):
    root = write(tmp_path / "config.yaml", "monkey_patches: [{root: ./global-patches, paths: ['./']}]\n")
    write(tmp_path / "global-patches/patch_global.py", "def apply(): pass\n")
    write(
        tmp_path / "backends/vllm/models.yaml",
        "defaults: {monkey_patches: [{root: ./monkey_patches, paths: ['./']}]}\nmodels: {}\n",
    )
    write(
        tmp_path / "backends/vllm/monkey_patches/patch_backend.py",
        "def apply(): pass\n",
    )
    source = write(
        tmp_path / "backends/vllm/family/entry.yaml",
        "models:\n  one:\n    load_target: org/one\n"
        "    monkey_patches: [{root: ./monkey_patches, paths: [entry/patch_entry.py]}]\n"
        "    variants:\n      extra:\n"
        "        monkey_patches: [{root: ./monkey_patches, paths: [variant/patch_variant.py]}]\n",
    )
    write(source.parent / "monkey_patches/entry/patch_entry.py", "def apply(): pass\n")
    write(source.parent / "monkey_patches/variant/patch_variant.py", "def apply(): pass\n")
    registry = Registry(root, tmp_path / "cache")
    record = registry.get_model("one@extra")
    assert record["monkey_patches"] == [
        {"root": str(tmp_path / "global-patches"), "paths": ["./"]},
        {"root": str(tmp_path / "backends/vllm/monkey_patches"), "paths": ["./"]},
        {"root": str(source.parent / "monkey_patches"), "paths": ["entry/patch_entry.py"]},
        {"root": str(source.parent / "monkey_patches"), "paths": ["variant/patch_variant.py"]},
    ]
    assert load_yaml(source)["models"]["one"]["monkey_patches"] == [
        {"root": "./monkey_patches", "paths": ["entry/patch_entry.py"]}
    ]
