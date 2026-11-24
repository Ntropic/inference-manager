from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inference_manager import migration
from inference_manager.catalog import load_yaml
from inference_manager.checkpoint_manifest import write_checkpoint_manifest
from inference_manager.config import config_environment, huggingface_cache_dir, read_env
from inference_manager.registry import Registry
from inference_manager.monkey_patches import load_module, patch_files


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def fake_backends(monkeypatch):
    plugins = {
        "custom": SimpleNamespace(
            __name__="plugins.custom",
            NAME="custom",
            RESERVED_ARGS=frozenset(),
            OFFLOAD_MODES=frozenset({"sleep"}),
        )
    }
    monkeypatch.setattr(migration, "load_backends", lambda: plugins)
    return plugins


def test_migration_preserves_effective_configuration_and_originals(
    tmp_path, fake_backends, capsys
):
    source = {
        "default_model": "one@fast",
        "api_model_switching": True,
        "autoload": False,
        "pull_on_load": False,
        "parked_model_limit": 2,
        "gpu_ids": ["GPU-a"],
        "paths": {"storage": "./shared"},
        "backend_defaults": {
            "custom": {
                "args": {"batch": 4, "tokenizer": "./tokenizer"},
                "dependencies": {"draft": "./draft"},
                "memory": {"sharing_margin_gib": 4},
                "offload_modes": ["sleep"],
            }
        },
        "models": {
            "one": {
                "backend": "custom",
                "load_target": "./checkpoint",
                "source_model": "org/source",
                "args": {"draft": "${dependency:draft}"},
                "launch_env": {"UNCHANGED": ""},
                "request_profile": {"parameters": {"temperature": 0.2}},
                "request_profiles": {"brief": {"max_tokens": 42}},
                "variants": {
                    "fast": {
                        "args": {"batch": 8},
                        "dependencies": {"draft": "./other-draft"},
                        "paths": {"runtime": "./other-runtime"},
                    }
                },
            }
        },
    }
    legacy = write(tmp_path / "models.yaml", yaml.safe_dump(source, sort_keys=False))
    env_file = write(
        tmp_path / ".env",
        '# keep this comment\nAUTH_TOKEN="not-for-output"\nCUDA_HOME=\n'
        'INFERENCE_MANAGER_HF_CACHE_DIR="./storage/cache"\nINFERENCE_MANAGER_STATE_FILE=./saved/state.json\n',
    )
    originals = {path: path.read_bytes() for path in (legacy, env_file)}
    before_registry = Registry(
        legacy, tmp_path / "storage/cache", backends=fake_backends
    )
    before = before_registry.get_resolved_configuration("one@fast")
    before_record = before_registry.get_model("one@fast")

    result = migration.migrate_config(tmp_path, keep_backup=True)

    assert result["migrated"] is True
    backup = Path(result["backup"])
    assert not legacy.exists()
    assert (backup / "models.yaml").read_bytes() == originals[legacy]
    assert (backup / ".env").read_bytes() == originals[env_file]
    assert not list(tmp_path.glob(".migration-*"))
    env = config_environment(tmp_path)
    assert huggingface_cache_dir(tmp_path, env) == tmp_path / "storage/cache"
    assert env["INFERENCE_MANAGER_STATE_FILE"] == str(tmp_path / "saved/state.json")
    assert env["AUTH_TOKEN"] == "not-for-output"
    assert env["CUDA_HOME"] == ""
    after_registry = Registry(
        tmp_path / "config.yaml", tmp_path / "storage/cache", backends=fake_backends
    )
    after = after_registry.get_resolved_configuration("one@fast")
    for key in (
        "name",
        "backend",
        "load_target",
        "args",
        "paths",
        "gpu_ids",
        "offload_modes",
        "memory",
        "scheduling_policy",
    ):
        assert after[key] == before[key], key
    after_record = after_registry.get_model("one@fast")
    for key in (
        "request_profile",
        "request_profiles",
        "source_model",
        "resolved_dependencies",
    ):
        assert after_record[key] == before_record[key]
    root = load_yaml(tmp_path / "config.yaml")
    for key in (
        "default_model",
        "api_model_switching",
        "autoload",
        "pull_on_load",
        "parked_model_limit",
    ):
        assert root[key] == source[key]
    catalog = load_yaml(tmp_path / "models/models.yaml")
    assert catalog["models"]["one"]["load_target"] == str(tmp_path / "checkpoint")
    assert catalog["backend_defaults"]["custom"]["args"]["tokenizer"] == str(tmp_path / "tokenizer")
    assert catalog["models"]["one"]["variants"]["fast"]["dependencies"]["draft"] == str(
        tmp_path / "other-draft"
    )
    assert "not-for-output" not in repr(result) + capsys.readouterr().out
    migrated_files = {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    }
    second = migration.migrate_config(tmp_path)
    assert second == {
        "migrated": False,
        "config": str(tmp_path / "config.yaml"),
        "backup": None,
    }
    assert {
        path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()
    } == migrated_files


@pytest.mark.parametrize(
    "fresh,expected", [(False, (False, True)), (True, (True, False))]
)
def test_migration_pins_startup_preferences_and_ignores_legacy_runtime_state(
    tmp_path, fake_backends, fresh, expected
):
    legacy = write(tmp_path / "models.yaml", "active_model: stale\nmodels: {}\n")
    migration.migrate_config(tmp_path, fresh=fresh)
    data = load_yaml(tmp_path / "config.yaml")
    assert (data["api_model_switching"], data["autoload"]) == expected
    assert "active_model" not in data
    assert not legacy.exists()


def test_null_catalog_sections_migrate_as_empty(tmp_path, fake_backends):
    write(tmp_path / "models.yaml", "backend_defaults: null\nmodels: null\n")
    assert migration.migrate_config(tmp_path)["migrated"] is True


@pytest.mark.parametrize("section", ["models", "backend_defaults"])
def test_migration_rejects_non_mapping_sections_without_writing(
    tmp_path, fake_backends, section
):
    legacy = write(tmp_path / "models.yaml", f"{section}: []\n")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        migration.migrate_config(tmp_path)
    assert list(tmp_path.iterdir()) == [legacy]


def test_failed_staged_validation_leaves_live_configuration_untouched(
    tmp_path, fake_backends, monkeypatch
):
    legacy = write(tmp_path / "models.yaml", "models: {}\n")
    env = write(tmp_path / ".env", "TOKEN=secret\n")
    originals = {path: path.read_bytes() for path in (legacy, env)}
    validate = migration.validate_config

    def reject_stage(path, **kwargs):
        if path.name == "config.yaml":
            raise ValueError("staged validation failed")
        return validate(path, **kwargs)

    monkeypatch.setattr(migration, "validate_config", reject_stage)
    with pytest.raises(ValueError, match="staged validation failed"):
        migration.migrate_config(tmp_path)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == originals


def test_failed_activation_restores_overwritten_files(
    tmp_path, fake_backends, monkeypatch
):
    legacy = write(
        tmp_path / "models.yaml",
        "models: {one: {backend: custom, load_target: org/one}}\n",
    )
    env = write(tmp_path / ".env", "TOKEN=secret\n")
    catalog = write(
        tmp_path / "backends/custom/models.yaml", "# old content\nmodels: {}\n"
    )
    originals = {path: path.read_bytes() for path in (legacy, env, catalog)}
    replace = Path.replace

    def fail_activation(source, target):
        if Path(target) == tmp_path / "config.yaml":
            raise OSError("activation failed")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_activation)
    with pytest.raises(OSError, match="activation failed"):
        migration.migrate_config(tmp_path)
    assert {path: path.read_bytes() for path in originals} == originals
    assert not (tmp_path / "config.yaml").exists()
    assert not list(tmp_path.glob(".migration-*"))
    assert not (tmp_path / "backups").exists()


@pytest.mark.parametrize("relative", ["backups", "models", "models/models.yaml"])
def test_migration_rejects_symlink_ancestors_before_external_writes(
    tmp_path, fake_backends, relative
):
    config = tmp_path / "config"
    write(
        config / "models.yaml",
        "models: {one: {backend: custom, load_target: org/one}}\n",
    )
    external = tmp_path / "external"
    external.mkdir()
    link = config / relative
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="symlink"):
        migration.migrate_config(config, keep_backup=True)
    assert not list(external.iterdir())
    assert not (config / "config.yaml").exists()
    assert not list(config.glob(".migration-*"))


def test_migration_preserves_custom_patch_assets(tmp_path):
    legacy = write(
        tmp_path / "models.yaml",
        "backend_defaults:\n  vllm:\n    vllm_patches: [custom]\nmodels:\n  one:\n    backend: vllm\n    load_target: org/one\n    variants:\n      extra:\n        vllm_patches: [other]\n",
    )
    custom = write(
        tmp_path / "bugfixes/custom.py",
        "from .helper import VALUE\ndef apply(): return VALUE\n",
    )
    helper = write(tmp_path / "bugfixes/helper.py", "VALUE = 7\n")
    other = write(
        tmp_path / "bugfixes/other.py", "APPLY_LAST = True\ndef apply(): pass\n"
    )
    asset = write(tmp_path / "bugfixes/data/table.yaml", "custom: preserved\n")
    originals = {
        path: path.read_bytes() for path in (legacy, custom, helper, other, asset)
    }

    migration.migrate_config(tmp_path)

    assert {path: path.read_bytes() for path in originals if path != legacy} == {path: value for path, value in originals.items() if path != legacy}
    assert not legacy.exists()
    assert not (tmp_path / "backends/vllm/monkey_patches").exists()
    catalog = load_yaml(tmp_path / "models/models.yaml")
    assert "vllm_patches" not in catalog["backend_defaults"]["vllm"]
    record = Registry(tmp_path / "config.yaml", tmp_path / "hf-cache").get_model(
        "one@extra"
    )
    selected = patch_files(record["monkey_patches"], tmp_path)
    assert selected == {custom: custom.parent, other: other.parent}
    assert load_module(custom, selected[custom]).apply() == 7


def test_migration_resolves_global_patch_selections_before_staged_validation(tmp_path):
    write(
        tmp_path / "models.yaml",
        "monkey_patches: [./custom-patches]\nmodels: {one: {backend: vllm, load_target: org/one}}\n",
    )
    write(tmp_path / "custom-patches/patch_custom.py", "def apply(): pass\n")
    migration.migrate_config(tmp_path)
    assert load_yaml(tmp_path / "config.yaml")["monkey_patches"] == [
        {"root": str(tmp_path / "custom-patches"), "paths": ["./"]}
    ]


@pytest.mark.parametrize(
    "entry",
    [
        "null",
        "[]",
        "{backend: missing}",
        "{backend: custom, variants: []}",
        "{backend: custom, variants: {bad: null}}",
    ],
)
def test_invalid_entries_fail_validation_before_migration(
    tmp_path, fake_backends, entry
):
    legacy = write(tmp_path / "models.yaml", f"models: {{one: {entry}}}\n")
    with pytest.raises(ValueError):
        migration.migrate_config(tmp_path)
    assert list(tmp_path.iterdir()) == [legacy]


def test_migration_keeps_hub_identity_and_existing_managed_snapshot(
    tmp_path, fake_backends
):
    write(
        tmp_path / "models.yaml",
        "models: {one: {backend: custom, load_target: org/one, variants: null}}\n",
    )
    repository = tmp_path / "hf-cache/models--org--one"
    snapshot = repository / "snapshots/version"
    write(snapshot / "model.safetensors", "weights")
    write_checkpoint_manifest(repository, model="org/one", snapshot_path=snapshot)
    before = Registry(
        tmp_path / "models.yaml", tmp_path / "hf-cache", backends=fake_backends
    ).get_model("one")
    assert before["load_target"] == str(snapshot)

    migration.migrate_config(tmp_path)

    env = config_environment(tmp_path)
    cache = huggingface_cache_dir(tmp_path, env)
    assert cache == tmp_path / "hf-cache"
    after = Registry(tmp_path / "config.yaml", cache, backends=fake_backends).get_model(
        "one"
    )
    assert after["load_target"] == before["load_target"]
    assert after["_managed_artifact"] is True
    assert (
        load_yaml(tmp_path / "models/models.yaml")["models"]["one"][
            "load_target"
        ]
        == "org/one"
    )


def test_migration_retains_present_empty_path_values(tmp_path, fake_backends):
    write(tmp_path / "models.yaml", "models: {}\n")
    write(
        tmp_path / ".env",
        "INFERENCE_MANAGER_HF_CACHE_DIR=\nINFERENCE_MANAGER_STATE_FILE=\nCUDA_HOME=\nINFERENCE_MANAGER_CUSTOM_RUNTIME_DIR=\n",
    )
    before = read_env(tmp_path / ".env")
    assert huggingface_cache_dir(tmp_path, config_environment(tmp_path)) == tmp_path
    migration.migrate_config(tmp_path)
    assert read_env(tmp_path / ".env") == before
    assert huggingface_cache_dir(tmp_path, config_environment(tmp_path)) == tmp_path


def test_port_collision_fails_validation_before_migration(tmp_path, fake_backends):
    legacy = write(tmp_path / "models.yaml", "models: {}\n")
    env = write(
        tmp_path / ".env", "INFERENCE_MANAGER_PORT=8100\nINFERENCE_MANAGER_CUSTOM_PORT=8100\n"
    )
    with pytest.raises(ValueError, match="port"):
        migration.migrate_config(tmp_path)
    assert set(tmp_path.iterdir()) == {legacy, env}


def test_vllm_migration_accepts_null_variants_and_legacy_patches(tmp_path):
    legacy = write(
        tmp_path / "models.yaml",
        "models:\n  one:\n    backend: vllm\n    load_target: org/one\n"
        "    variants: null\n    vllm_patches: null\n",
    )
    assert migration.migrate_config(tmp_path)["migrated"] is True

    record = Registry(tmp_path / "config.yaml", tmp_path / "hf-cache").get_model("one")
    assert not record.get("variants")
    assert record["monkey_patches"] == []
    catalog = load_yaml(tmp_path / "models/models.yaml")
    assert "vllm_patches" not in catalog["models"]["one"]
    assert not legacy.exists()


@pytest.mark.parametrize(
    "body",
    ["from .helper import apply\n", "apply = lambda: None\n", "def apply(:\n"],
)
def test_migration_preserves_nonstandard_user_patch_over_bundled_copy(
    tmp_path, monkeypatch, body
):
    from inference_manager.backends.vllm import patches as patch_loader

    write(
        tmp_path / "models.yaml",
        "models: {one: {backend: vllm, load_target: org/one, "
        "vllm_patches: [nvfp4_kv_sm120]}}\n",
    )
    user_patch = write(
        tmp_path / "bugfixes/nvfp4_kv_sm120.py",
        "TARGET_PACKAGES = {'test-package': '1'}\n" + body,
    )
    helper = write(tmp_path / "bugfixes/helper.py", "def apply(): pass\n")
    original = user_patch.read_bytes()

    migration.migrate_config(tmp_path)

    record = Registry(tmp_path / "config.yaml", tmp_path / "hf-cache").get_model("one")
    selected = next(iter(patch_files(record["monkey_patches"], tmp_path)))
    assert selected == user_patch
    assert selected.read_bytes() == original
    assert selected.with_name("helper.py").read_bytes() == helper.read_bytes()
    assert not selected.with_name("patch_helper.py").exists()
    assert user_patch.read_bytes() == original
    monkeypatch.setattr("inference_manager.monkey_patches.package_version", lambda _name: "1")
    if body == "def apply(:\n":
        with pytest.raises(SyntaxError):
            patch_loader.apply_patches(record["monkey_patches"])
    else:
        patch_loader.apply_patches(record["monkey_patches"])


@pytest.mark.parametrize("fail_promotion", [False, True])
def test_modular_patch_migration_preserves_fragment_ownership_and_rollback(
    tmp_path, monkeypatch, fail_promotion
):
    root = write(tmp_path / "config.yaml", "# manager\ndefault_model: one@extra\n")
    defaults = write(tmp_path / "models/vllm/models.yaml", "backend_defaults: {vllm: {vllm_patches: [nvfp4_kv_sm120]}}\n")
    fragment = write(
        tmp_path / "models/vllm/catalog/one.yaml",
        "models: {one: {backend: vllm, load_target: ./checkpoint, variants: {extra: {monkey_patches: [./local]}}}}\n",
    )
    untouched = write(tmp_path / "models/vllm/other.yaml", "# preserve formatting\nmodels: {}\n")
    custom = write(fragment.parent / "local/patch_custom.py", "def apply(): pass\n")
    env = tmp_path / ".env"
    env.write_bytes(b"# preserve CRLF and no final newline\r\nINFERENCE_MANAGER_STATE_FILE=./state.json\r\nHF_HOME=")
    originals = {path: path.read_bytes() for path in (root, defaults, fragment, untouched, custom, env)}
    if fail_promotion:
        replace = Path.replace

        def fail_last(source, target):
            if Path(target) == defaults:
                raise OSError("promotion failed")
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", fail_last)
        with pytest.raises(OSError, match="promotion failed"):
            migration.migrate_config(tmp_path)
        assert {path: path.read_bytes() for path in originals} == originals
        return
    result = migration.migrate_config(tmp_path, keep_backup=True)
    assert result["migrated"]
    for path in (root, untouched, custom, env):
        assert path.read_bytes() == originals[path]
    for path in (defaults, fragment):
        assert (Path(result["backup"]) / path.relative_to(tmp_path)).read_bytes() == originals[path]
    assert load_yaml(defaults)["backend_defaults"]["vllm"]["monkey_patches"] == ["sm120/vllm_pr_59791/patch_vllm_pr_59791.py"]
    registry = Registry(root, tmp_path / "cache")
    record = registry.get_model("one@extra")
    assert record["load_target"] == str(fragment.parent / "checkpoint")
    assert record["monkey_patches"][-1] == {"root": str(custom.parent), "paths": ["./"]}
    after = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert not migration.migrate_config(tmp_path)["migrated"]
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == after


def test_legacy_overlapping_selections_keep_one_shared_import_root(tmp_path):
    patch = write(
        tmp_path / "custom/nested/patch_first.py",
        "from ..helper import VALUE\ndef apply(): return VALUE\n",
    )
    write(tmp_path / "custom/helper.py", "VALUE = 9\n")
    write(tmp_path / "models.yaml", yaml.safe_dump({
        "models": {"one": {"backend": "vllm", "load_target": "org/one", "monkey_patches": [
            str(patch), str(tmp_path / "custom"),
        ]}},
    }))
    migration.migrate_config(tmp_path)
    record = Registry(tmp_path / "config.yaml", tmp_path / "cache").get_model("one")
    selected = patch_files(record["monkey_patches"], tmp_path)
    assert selected == {patch: tmp_path / "custom"}
    assert load_module(patch, selected[patch]).apply() == 9


@pytest.mark.parametrize("layer", ["model", "variant"])
def test_patch_migration_rejects_inherited_order_changes_without_writes(tmp_path, layer):
    ancestor = {"monkey_patches": ["./custom"]}
    aliases = {"vllm_patches": ["nvfp4_kv_sm120"]}
    entry = {"backend": "vllm", "load_target": "org/one"}
    config = {"models": {"one": entry}}
    if layer == "model":
        config["backend_defaults"] = {"vllm": ancestor}
        entry.update(aliases)
    else:
        entry.update(ancestor, variants={"extra": aliases})
    write(tmp_path / "models.yaml", yaml.safe_dump(config))
    write(tmp_path / "custom/patch_custom.py", "def apply(): pass\n")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="review patch ordering"):
        migration.migrate_config(tmp_path)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    assert not list(tmp_path.glob(".migration-*"))
    assert not (tmp_path / "backups").exists()


def test_home_relocation_preserves_files_paths_and_target_choices(tmp_path, fake_backends):
    source, target = tmp_path / ".llm-control", tmp_path / ".inference-manager"
    write(source / "models.yaml", "default_model: old\nmodels: {old: {backend: custom, load_target: ./weights}}\n")
    write(source / ".env", "KEEP=old\nOVERRIDE=old\nINFERENCE_MANAGER_CUSTOM_SOURCE_DIR=./sources\n")
    write(source / "weights/model.bin", "weights")
    write(source / "state/control-state.json", '{"active_model": "old"}')
    write(target / "config.yaml", "# keep target comments\ndefault_model: new\nautoload: false\n")
    write(target / "backends/custom/models/new.yaml", "models: {new: {load_target: org/new}}\n")
    write(target / ".env", "# preserve target bytes\r\nOVERRIDE=\r\n")
    originals = {path.relative_to(target): path.read_bytes() for path in (
        target / ".env", target / "config.yaml", target / "backends/custom/models/new.yaml",
    )}
    result = migration.migrate_config(source, destination=target, environment={}, keep_backup=True)
    recovery = Path(result["backup"]) / "previous-target"
    assert {path: (recovery / path).read_bytes() for path in originals} == originals
    assert not source.exists()
    assert (target / "weights/model.bin").read_text() == "weights"
    assert read_env(target / ".env")["KEEP"] == "old"
    assert read_env(target / ".env")["OVERRIDE"] == ""
    assert read_env(target / ".env")["INFERENCE_MANAGER_CUSTOM_SOURCE_DIR"] == str(target / "sources")
    registry = migration.validate_config(target / "config.yaml", backends=fake_backends, environment={})
    assert registry.default()[0] == "new"
    assert registry.get_model("old")["load_target"] == str(target / "weights")
    assert (Path(result["backup"]) / "models.yaml").is_file()
    assert not migration.migrate_config(source, destination=target, environment={})["migrated"]


def test_home_relocation_rolls_back_and_rejects_nonportable_venvs(tmp_path, fake_backends, monkeypatch):
    source, target = tmp_path / ".llm-control", tmp_path / ".inference-manager"
    original = write(source / "models.yaml", "models: {}\n").read_bytes()
    write(target / "config.yaml", "{}\n")
    validate = migration.validate_config

    def fail_activation(path, **kwargs):
        if path == target / "config.yaml":
            raise ValueError("activation failed")
        return validate(path, **kwargs)

    monkeypatch.setattr(migration, "validate_config", fail_activation)
    with pytest.raises(ValueError, match="activation failed"):
        migration.migrate_config(source, destination=target, environment={})
    assert (source / "models.yaml").read_bytes() == original
    assert (target / "config.yaml").read_text() == "{}\n"
    assert not list(tmp_path.glob(".inference-manager-migration-*"))
    write(source / "runtimes/custom/pyvenv.cfg", "home = old\n")
    with pytest.raises(ValueError, match="Python environment"):
        migration.migrate_config(source, destination=target, environment={})


def test_home_relocation_moves_legacy_custom_patches_with_helpers(tmp_path):
    source, target = tmp_path / ".llm-control", tmp_path / ".inference-manager"
    write(source / "models.yaml", "models: {one: {backend: vllm, load_target: org/one, vllm_patches: [custom]}}\n")
    write(source / "bugfixes/custom.py", "from .helper import VALUE\ndef apply(): return VALUE\n")
    write(source / "bugfixes/helper.py", "VALUE = 7\n")
    write(source / "bugfixes/asset.yaml", "- do not rewrite native assets\n")
    migration.migrate_config(source, destination=target, environment={})
    registry = migration.validate_config(target / "config.yaml", environment={})
    record = registry.get_model("one")
    files = patch_files(record["monkey_patches"], target)
    path, root = next(iter(files.items()))
    assert root == target / "monkey_patches/custom"
    assert load_module(path, root).apply() == 7
    assert (root / "asset.yaml").read_text() == "- do not rewrite native assets\n"
    assert not (target / "bugfixes").exists()
    assert not source.exists()


def test_failed_relocation_never_writes_through_config_symlinks(tmp_path):
    source, target = tmp_path / ".llm-control", tmp_path / ".inference-manager"
    write(source / "models.yaml", "models: {one: {backend: vllm, load_target: org/one, args: 123}}\n")
    external = write(tmp_path / "external.env", "KEY='value'\r\n")
    try:
        (source / ".env").symlink_to(external)
    except OSError:
        pytest.skip("creating symlinks is unavailable")
    before = external.read_bytes()
    with pytest.raises((ValueError, AttributeError)):
        migration.migrate_config(source, destination=target, environment={})
    assert external.read_bytes() == before
    assert (source / ".env").is_symlink()
    assert not target.exists()


def test_relocation_preserves_incoming_internal_links(tmp_path, fake_backends):
    source, target = tmp_path / ".llm-control", tmp_path / ".inference-manager"
    write(source / "models.yaml", "models: {one: {backend: custom, load_target: org/one}}\n")
    write(target / "config.yaml", "{}\n")
    write(target / "assets/real/file.bin", "content")
    try:
        (target / "native-link").symlink_to(target / "assets/real", target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks is unavailable")
    migration.migrate_config(source, destination=target, environment={})
    assert (target / "native-link").resolve() == target / "assets/real"
    assert (target / "native-link/file.bin").read_text() == "content"
    assert load_yaml(target / "models/models.yaml")["models"]["one"]["backend"] == "custom"


def test_backend_catalog_and_patches_move_to_shared_roots(tmp_path):
    write(tmp_path / 'config.yaml', 'autoload: false\n')
    old = tmp_path / 'backends/vllm'
    write(old / '__init__.py', '# preserve backend implementation\n')
    write(old / 'models.yaml', 'defaults: {}\n')
    write(old / 'models/nested/chat.yaml', yaml.safe_dump({'models': {'chat': {
        'load_target': './checkpoint',
        'monkey_patches': [{'paths': ['custom', 'custom/patch_one.py']}],
    }}}))
    patch = write(old / 'monkey_patches/custom/patch_one.py', 'def apply(): pass\n')
    helper = write(old / 'monkey_patches/custom/helper.txt', 'local asset\n')
    expected = {p.relative_to(old / 'monkey_patches'): p.read_bytes() for p in (patch, helper)}
    migration.migrate_config(tmp_path, environment={})
    record = load_yaml(tmp_path / 'models/vllm/nested/chat.yaml')['models']['chat']
    assert record['backend'] == 'vllm'
    assert record['load_target'] == str(old / 'models/nested/checkpoint')
    assert record['monkey_patches'] == ['custom', 'custom/patch_one.py']
    assert not (old / 'models').exists()
    assert not (old / 'models.yaml').exists()
    assert not (old / 'monkey_patches').exists()
    assert (old / '__init__.py').is_file()
    for relative, content in expected.items():
        assert (tmp_path / 'monkey_patches' / relative).read_bytes() == content
    registry = migration.validate_config(tmp_path / 'config.yaml', environment={})
    selected = registry.get_model('chat')['monkey_patches']
    assert list(patch_files(selected, tmp_path / 'monkey_patches')) == [tmp_path / 'monkey_patches/custom/patch_one.py']
    assert migration.migrate_config(tmp_path, environment={})['migrated'] is False


def test_flat_shipped_patches_migrate_with_assets_and_explicit_selectors(tmp_path):
    from inference_manager.backends.vllm.patches import PATCH_ROOT

    write(tmp_path / 'config.yaml', 'autoload: false\n')
    model = write(tmp_path / 'models/chat.yaml', '''models:
  chat:
    backend: vllm
    load_target: org/model
    monkey_patches: [nvfp4, sm120/patch_nvfp4_kv_sm120.py]
''')
    relative = Path('sm120/vllm_pr_59791/patch_vllm_pr_59791.py')
    old = write(tmp_path / 'monkey_patches/sm120/patch_nvfp4_kv_sm120.py',
                (PATCH_ROOT / relative).read_text().replace('from ..._rewrite', 'from .._rewrite') + '\n# local edit\n')
    asset = write(tmp_path / 'monkey_patches/sm120/flashinfer_sm120_prefill.patch', 'local patch asset\n')
    result = migration.migrate_config(tmp_path, environment={}, keep_backup=True)
    assert result['migrated'] and not old.exists() and not asset.exists()
    moved = tmp_path / 'monkey_patches' / relative
    assert moved.read_text().endswith('# local edit\n') and 'from ..._rewrite' in moved.read_text()
    assert (tmp_path / 'monkey_patches/sm120/_deferred' / asset.name).read_text() == 'local patch asset\n'
    assert load_yaml(model)['models']['chat']['monkey_patches'] == ['nvfp4', relative.as_posix()]
    assert (Path(result['backup']) / 'monkey_patches/sm120/patch_nvfp4_kv_sm120.py').is_file()
    assert migration.migrate_config(tmp_path, environment={})['migrated'] is False
