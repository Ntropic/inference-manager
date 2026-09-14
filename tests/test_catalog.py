from pathlib import Path
from types import SimpleNamespace

import pytest

from inference_manager.catalog import Catalog, CatalogError, load_yaml


@pytest.fixture
def plugins():
    return {
        "one": SimpleNamespace(__name__="plugins.one"),
        "llama.cpp": SimpleNamespace(__name__="plugins.llama_cpp"),
    }


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_recursive_catalog_discovery_retains_source_and_backend_defaults(
    tmp_path, plugins
):
    root = write(tmp_path / "config.yaml", "memory: {sharing_margin_gib: 2}\n")
    defaults = write(
        tmp_path / "backends/one/models.yaml",
        "defaults: {args: {parallel: 4}}\nmodels: {}\n",
    )
    fragment = write(
        tmp_path / "backends/one/family/extra.yml",
        "models:\n  text: {load_target: org/text}\n",
    )
    write(
        tmp_path / "backends/llama_cpp/models.yaml",
        "models:\n  local: {load_target: ./model.gguf}\n",
    )
    for directory in ("native", "native_nodes", "recipes", "workflows", "monkey_patches", "bugfixes"):
        write(
            tmp_path / f"backends/one/{directory}/invalid.yaml",
            "[invalid for catalog]\n",
        )
    catalog = Catalog(root, plugins)
    data = catalog.load()
    assert set(data["models"]) == {"text", "local"}
    assert data["models"]["local"]["backend"] == "llama.cpp"
    assert data["backend_defaults"]["one"]["args"] == {"parallel": 4}
    assert catalog.sources["text"] == fragment
    assert catalog.defaults_sources["one"] == defaults


def test_shared_models_tree_uses_explicit_backends_and_preserves_owners(tmp_path, plugins):
    root = write(tmp_path / "config.yaml", "autoload: false\n")
    defaults = write(tmp_path / "models/models.yaml", "backend_defaults: {one: {args: {parallel: 4}}}\n")
    first = write(tmp_path / "models/unrelated/native/deep/one.yaml", "models: {text: {backend: one, load_target: org/one}}\n")
    other = write(tmp_path / "models/other.yaml", "# untouched\nmodels: {local: {backend: llama.cpp, load_target: org/two}}\n")
    write(tmp_path / "backends/one/native/config.yaml", "[not a catalog]\n")
    write(tmp_path / "monkey_patches/assets.yaml", "[not a catalog]\n")
    catalog = Catalog(root, plugins)
    data = catalog.load()
    assert set(data["models"]) == {"text", "local"}
    assert catalog.sources["text"] == first and catalog.defaults_sources["one"] == defaults
    data["models"]["text"]["backend"] = "llama.cpp"
    catalog.save(data)
    assert load_yaml(first)["models"]["text"]["backend"] == "llama.cpp"
    assert other.read_text().startswith("# untouched\n")
    write(tmp_path / "models/elsewhere/collision.yml", "models: {text: {backend: one}}\n")
    with pytest.raises(CatalogError, match="duplicate model"):
        catalog.load()


@pytest.mark.parametrize(
    "text",
    [
        "models: {}\nmodels: {}\n",
        "models:\n  a:\n    args: {batch: 1, batch: 2}\n",
        "base: &base {x: 1}\nvalue: {<<: *base, <<: *base}\n",
    ],
)
def test_duplicate_yaml_keys_include_source_location(tmp_path, text):
    source = write(tmp_path / "duplicate.yaml", text)
    with pytest.raises(CatalogError, match="duplicate YAML key") as error:
        load_yaml(source)
    assert str(source) in str(error.value)


def test_yaml_merge_allows_an_explicit_override(tmp_path):
    source = write(
        tmp_path / "merged.yaml", "base: &base {x: 1}\nvalue: {<<: *base, x: 2}\n"
    )
    assert load_yaml(source)["value"] == {"x": 2}


@pytest.mark.parametrize("second_backend", ["one", "llama_cpp"])
def test_duplicate_model_names_are_global(tmp_path, plugins, second_backend):
    root = write(tmp_path / "config.yaml", "{}\n")
    first = write(
        tmp_path / "backends/one/models.yaml", "models: {same: {load_target: org/a}}\n"
    )
    second = write(
        tmp_path / f"backends/{second_backend}/nested/more.yaml",
        "models: {same: {load_target: org/b}}\n",
    )
    with pytest.raises(CatalogError, match="duplicate model") as error:
        Catalog(root, plugins).load()
    assert str(first) in str(error.value)
    assert str(second) in str(error.value)


@pytest.mark.parametrize(
    ("directory", "text", "error"),
    [
        ("unknown", "models: {}", "unknown or ambiguous backend"),
        ("one/nested", "defaults: {}", "defaults belong"),
        (
            "one",
            "models: {bad: {backend: llama.cpp, load_target: org/a}}",
            "must use backend",
        ),
    ],
)
def test_invalid_catalog_layout_is_rejected(tmp_path, plugins, directory, text, error):
    root = write(tmp_path / "config.yaml", "{}\n")
    write(tmp_path / f"backends/{directory}/models.yaml", text)
    with pytest.raises(CatalogError, match=error):
        Catalog(root, plugins).load()


def test_backend_directory_alias_cannot_duplicate_another_catalog(tmp_path, plugins):
    root = write(tmp_path / "config.yaml", "{}\n")
    write(tmp_path / "backends/llama.cpp/models.yaml", "models: {}\n")
    write(tmp_path / "backends/llama_cpp/models.yaml", "models: {}\n")
    with pytest.raises(CatalogError, match="duplicate backend catalog"):
        Catalog(root, plugins).load()


def test_save_changes_only_declaring_documents(tmp_path, plugins):
    root = write(
        tmp_path / "config.yaml", "# preserve manager comments\ndefault_model: a\n"
    )
    fragment = write(
        tmp_path / "backends/one/a.yaml", "models: {a: {load_target: org/a}}\n"
    )
    untouched = write(
        tmp_path / "backends/one/b.yaml",
        "# hand maintained\nmodels: {b: {load_target: org/b}}\n",
    )
    catalog = Catalog(root, plugins)
    data = catalog.load()
    snapshots = {path: path.read_bytes() for path in (root, untouched)}
    data["models"]["a"]["args"] = {"batch": 2}
    catalog.save(data)
    assert load_yaml(fragment)["models"]["a"]["args"] == {"batch": 2}
    for path, original in snapshots.items():
        assert path.read_bytes() == original
    assert not list(tmp_path.rglob("*.tmp"))
    data = catalog.load()
    data["models"]["new"] = {"backend": "llama.cpp", "load_target": "./new.gguf"}
    catalog.save(data)
    assert (tmp_path / "backends/llama_cpp/models.yaml").is_file()


def test_changing_entry_backend_cannot_overwrite_other_fragments(tmp_path, plugins):
    root = write(tmp_path / "config.yaml", "{}\n")
    source = write(
        tmp_path / "backends/one/models.yaml", "models: {a: {load_target: org/a}}\n"
    )
    catalog = Catalog(root, plugins)
    data = catalog.load()
    original = source.read_bytes()
    data["models"]["a"]["backend"] = "llama.cpp"
    with pytest.raises(CatalogError, match="move model"):
        catalog.save(data)
    assert source.read_bytes() == original
