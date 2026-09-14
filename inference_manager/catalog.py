"""Collect model fragments recursively while preserving their declaring files."""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

RESERVED_DIRECTORIES = frozenset({
    "native", "native_nodes", "recipes", "workflows", "monkey_patches", "bugfixes", "__pycache__",
})


class CatalogError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    # audit: purpose=config.validate; effects=state; role=callback
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _value in node.value:
            key = (
                "<<"
                if key_node.tag == "tag:yaml.org,2002:merge"
                else self.construct_object(key_node, deep=deep)
            )
            try:
                if key in seen:
                    raise CatalogError(
                        f"duplicate YAML key {key!r} at {key_node.start_mark}"
                    )
                seen.add(key)
            except TypeError as exc:
                raise CatalogError(
                    f"invalid YAML key at {key_node.start_mark}"
                ) from exc
        return super().construct_mapping(node, deep=deep)


# audit: purpose=config.read,config.validate; effects=filesystem; role=shared-helper
def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        value = yaml.load(stream, Loader=_UniqueKeyLoader)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise CatalogError(f"{path}: expected a YAML mapping")
    return value


# audit: purpose=path.resolve; effects=pure; role=shared-helper
def backend_slug(backend: str, plugin: Any) -> str:
    """Use the plugin package name for directories, independently of its public ID."""
    return getattr(plugin, "__name__", backend).rsplit(".", 1)[-1]


# audit: purpose=path.resolve; effects=filesystem,unknown; role=shared-helper
def resolve_record_paths(
    record: Mapping[str, Any], directory: Path, plugin: Any = None, *, config_dir: Path | None = None
) -> dict[str, Any]:
    """Resolve native and explicit paths, visiting each variant through its plugin."""

    # audit: purpose=path.resolve; effects=pure; role=shared-helper
    def resolve(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, str) and value.startswith(("./", "../", "~/")):
            return os.path.abspath(directory / Path(value).expanduser())
        return value

    output = deepcopy(dict(record))
    if hook := getattr(plugin, "resolve_record_paths", None):
        output = hook(output, directory)
    if config_dir is not None and "monkey_patches" in output:
        output["monkey_patches"] = [
            {"root": str(config_dir / "monkey_patches"), "paths": [value]}
            if isinstance(value, str) else value for value in output["monkey_patches"]
        ]
    for key in ("load_target", "source_model", "dependencies", "args", "launch_env"):
        if key in output:
            output[key] = resolve(output[key])
    if isinstance(output.get("paths"), dict):
        output["paths"] = {
            key: os.path.abspath(directory / Path(value).expanduser())
            if isinstance(value, str)
            else value
            for key, value in output["paths"].items()
        }
    if isinstance(output.get("variants"), dict):
        output["variants"] = {
            name: resolve_record_paths(value, directory, plugin, config_dir=config_dir)
            for name, value in output["variants"].items()
        }
    return output


class Catalog:
    # audit: purpose=catalog.manage; effects=state; role=internal
    def __init__(self, path: Path, backends: Mapping[str, Any]) -> None:
        self.path = path
        self.backends = backends
        self.modular = path.name == "config.yaml"
        self.documents: dict[Path, dict[str, Any]] = {}
        self.sources: dict[str, Path] = {}
        self.defaults_sources: dict[str, Path] = {}
        self.backend_directories: dict[str, Path] = {}

    # audit: purpose=path.resolve; effects=filesystem; role=internal
    @property
    def shared(self) -> bool:
        return self.modular and (self.path.parent / "models").is_dir()

    # audit: purpose=config.validate; effects=pure; role=internal
    @staticmethod
    def _mapping(value: Any, label: str, path: Path) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise CatalogError(f"{path}: {label} must be a YAML mapping")
        return value

    # audit: purpose=catalog.manage; effects=pure; role=internal
    def _backend(self, directory: Path) -> str:
        matches = [
            name
            for name, plugin in self.backends.items()
            if directory.name in {name, backend_slug(name, plugin)}
        ]
        if len(matches) != 1:
            raise CatalogError(f"{directory}: unknown or ambiguous backend directory")
        return matches[0]

    # audit: purpose=config.validate; effects=pure; role=internal
    @staticmethod
    def _validate_entry(name: Any, record: Any, path: Path) -> None:
        if (
            not isinstance(name, str)
            or not name.strip()
            or name != name.strip()
            or "@" in name
        ):
            raise CatalogError(f"{path}: invalid model name {name!r}")
        if not isinstance(record, dict):
            raise CatalogError(f"{path}: model {name!r} must be a YAML mapping")
        variants = record.get("variants")
        if variants is not None:
            if not isinstance(variants, dict):
                raise CatalogError(
                    f"{path}: model {name!r} variants must be a YAML mapping"
                )
            for variant, value in variants.items():
                if not isinstance(value, dict):
                    raise CatalogError(
                        f"{path}: variant {variant!r} must be a YAML mapping"
                    )

    # audit: purpose=catalog.manage; effects=filesystem; role=internal
    def _files(self, directory: Path):
        if directory.is_symlink():
            raise CatalogError(f"catalog directory must not be a symlink: {directory}")
        # The dedicated models tree accepts arbitrary grouping directories.
        for child in sorted(directory.iterdir()):
            if not self.shared and (child.name.startswith(".") or child.name in RESERVED_DIRECTORIES):
                continue
            if not child.resolve().is_relative_to(directory.resolve()):
                raise CatalogError(f"catalog path escapes its directory: {child}")
            if child.is_dir():
                if child.is_symlink():
                    raise CatalogError(
                        f"catalog directory must not be a symlink: {child}"
                    )
                yield from self._files(child)
            elif child.is_file() and child.suffix in {".yaml", ".yml"}:
                yield child

    # audit: purpose=catalog.manage,config.read; effects=filesystem,state; role=shared-helper
    def load(self) -> dict[str, Any]:
        root = load_yaml(self.path)
        self.documents = {self.path: root}
        self.sources = {}
        self.defaults_sources = {}
        self.backend_directories = {}
        if not self.modular:
            models = self._mapping(root.get("models"), "models", self.path)
            defaults = self._mapping(
                root.get("backend_defaults"), "backend_defaults", self.path
            )
            for name, record in models.items():
                self._validate_entry(name, record, self.path)
            self.sources = dict.fromkeys(models, self.path)
            self.defaults_sources = dict.fromkeys(defaults, self.path)
            return {**root, "models": models, "backend_defaults": defaults}
        if "models" in root or "backend_defaults" in root:
            raise CatalogError(
                f"{self.path}: models and backend_defaults belong in models/"
            )
        models, defaults = {}, {}
        if self.shared:
            fragments = [(path, None) for path in self._files(self.path.parent / "models")]
        else:
            # Previous layouts are readable for migration; new files use models/.
            fragments = []
            backend_root = self.path.parent / "backends"
            for directory in sorted(backend_root.iterdir() if backend_root.is_dir() else []):
                if not directory.is_dir() or directory.name.startswith("."):
                    continue
                if directory.is_symlink():
                    raise CatalogError(f"backend catalog directory must not be a symlink: {directory}")
                files = list(self._files(directory))
                if not files:
                    continue
                backend = self._backend(directory)
                if backend in self.backend_directories:
                    raise CatalogError(f"duplicate backend catalog {backend!r}: {self.backend_directories[backend]} and {directory}")
                self.backend_directories[backend] = directory
                fragments.extend((path, backend) for path in files)
        for source, legacy_backend in fragments:
            document = load_yaml(source)
            self.documents[source] = document
            allowed = {"models", "defaults" if legacy_backend else "backend_defaults"}
            unknown = document.keys() - allowed
            if unknown:
                raise CatalogError(f"{source}: unknown catalog keys: {', '.join(map(str, unknown))}")
            declared = self._mapping(document.get("backend_defaults"), "backend_defaults", source)
            if legacy_backend and "defaults" in document:
                if source != self.backend_directories[legacy_backend] / "models.yaml":
                    raise CatalogError(f"{source}: defaults belong in the backend's models.yaml")
                declared = {legacy_backend: document["defaults"]}
            for backend, record in declared.items():
                if backend not in self.backends:
                    raise CatalogError(f"{source}: unknown backend {backend!r}")
                if backend in defaults:
                    raise CatalogError(f"duplicate backend defaults {backend!r}: {self.defaults_sources[backend]} and {source}")
                defaults[backend] = deepcopy(self._mapping(record, "backend defaults", source))
                self.defaults_sources[backend] = source
            for name, record in self._mapping(document.get("models"), "models", source).items():
                self._validate_entry(name, record, source)
                if name in models:
                    raise CatalogError(f"duplicate model {name!r}: {self.sources[name]} and {source}")
                backend = record.get("backend", legacy_backend)
                if legacy_backend and backend != legacy_backend:
                    raise CatalogError(f"{source}: model {name!r} must use backend {legacy_backend!r}")
                if backend not in self.backends:
                    raise CatalogError(f"{source}: model {name!r} requires a known backend")
                models[name] = {**deepcopy(record), "backend": backend}
                self.sources[name] = source
        return {**root, "models": models, "backend_defaults": defaults}

    # audit: purpose=path.resolve; effects=pure; role=internal
    def _default_path(self, backend: str) -> Path:
        if backend not in self.backends:
            raise CatalogError(f"unknown backend {backend!r}")
        if self.shared:
            return self.path.parent / "models" / "models.yaml"
        directory = self.backend_directories.get(backend)
        if directory is None:
            slug = backend_slug(backend, self.backends[backend])
            if not slug or Path(slug).name != slug or slug in {".", ".."}:
                raise CatalogError(f"invalid backend directory {slug!r}")
            directory = self.path.parent / "backends" / slug
        return directory / "models.yaml"

    # audit: purpose=catalog.manage,config.write; effects=filesystem,state; role=shared-helper
    def save(self, data: dict[str, Any]) -> None:
        self.load()
        output = {
            key: deepcopy(value)
            for key, value in data.items()
            if key != "active_model" and not key.startswith("_")
        }
        models = output.setdefault("models", {})
        self._mapping(models, "models", self.path)
        for name, record in models.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or name != name.strip()
                or "@" in name
            ):
                raise CatalogError(f"invalid model name {name!r}")
            self._mapping(record, f"model {name!r}", self.path)
            record.pop("name", None)
        if not self.modular:
            documents = {self.path: output}
        else:
            documents = deepcopy(self.documents)
            documents[self.path] = {
                key: value
                for key, value in output.items()
                if key not in {"models", "backend_defaults"}
            }
            for name, source in self.sources.items():
                documents[source]["models"].pop(name)
            for name, record in models.items():
                backend = record.get("backend")
                default_path = self._default_path(backend)
                source = self.sources.get(name, default_path)
                directory = self.backend_directories.get(backend, default_path.parent)
                if not self.shared and not source.is_relative_to(directory):
                    raise CatalogError(
                        f"move model {name!r} to backend {backend!r} before changing its backend"
                    )
                original = (
                    self.documents.get(source, {}).get("models", {}).get(name, {})
                )
                if not self.shared and "backend" not in original:
                    record.pop("backend", None)
                documents.setdefault(source, {}).setdefault("models", {})[name] = record
            for source in self.defaults_sources.values():
                documents[source].pop("backend_defaults" if self.shared else "defaults", None)
            for backend, record in output.get("backend_defaults", {}).items():
                source = self.defaults_sources.get(backend, self._default_path(backend))
                if self.shared:
                    documents.setdefault(source, {}).setdefault("backend_defaults", {})[backend] = record
                else:
                    documents.setdefault(source, {})["defaults"] = record
        # Prepare every changed document before replacing any originals.
        pending = {}
        try:
            for source, document in documents.items():
                if document == self.documents.get(source):
                    continue
                source.parent.mkdir(parents=True, exist_ok=True)
                temporary = source.with_suffix(source.suffix + ".tmp")
                temporary.write_text(
                    yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
                )
                pending[source] = temporary
            for source, temporary in pending.items():
                temporary.replace(source)
        finally:
            for temporary in pending.values():
                temporary.unlink(missing_ok=True)
