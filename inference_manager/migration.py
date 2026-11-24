"""Backed-up conversion of catalog layouts and backend-owned declarations."""

from __future__ import annotations

import json
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .backends import load_backends
from .catalog import Catalog, load_yaml, resolve_record_paths
from .config import (
    config_environment,
    config_path,
    gateway_ports,
    huggingface_cache_dir,
    parent_environment,
    read_env,
    resolve_path,
    shipped_config_dir,
)
from .config import (
    env_text as _env_text,
)
from .registry import Registry


# audit: purpose=config.validate; effects=filesystem,state,unknown; role=shared-helper
def validate_config(path: Path, *, backends=None, environment=None) -> Registry:
    env = config_environment(path.parent, environment)
    backends = backends or load_backends()
    gateway_ports(env, backends)
    registry = Registry(
        path, huggingface_cache_dir(path.parent, env), backends=backends
    )
    data = registry.load()
    registry.backend_defaults()
    for name, record in data["models"].items():
        for selector in (
            name,
            *(f"{name}@{variant}" for variant in (record.get("variants") or {})),
        ):
            registry.get_model(selector)
            registry.get_resolved_configuration(selector)
    registry.default()
    return registry


# audit: purpose=path.resolve; effects=pure; role=internal
def _relocate(value: Any, source: Path, target: Path) -> Any:
    if isinstance(value, dict):
        return {key: _relocate(item, source, target) for key, item in value.items()}
    if isinstance(value, list):
        return [_relocate(item, source, target) for item in value]
    if isinstance(value, str):
        try:
            return str(target / Path(value).relative_to(source))
        except ValueError:
            pass
    return value


# audit: purpose=config.validate; effects=filesystem; role=internal
def _check_destination(config_dir: Path, destination: Path) -> None:
    for path in (destination, *destination.parents):
        if path == config_dir:
            break
        if path.is_symlink():
            raise ValueError(f"migration destination contains a symlink: {path}")
    if destination.exists() and not destination.is_file():
        raise ValueError(f"migration destination is not a regular file: {destination}")


# audit: purpose=config.write; effects=filesystem,state,unknown; role=shared-helper
def migrate_config(
    config_dir: Path, *, fresh: bool = False, environment=None, destination: Path | None = None,
    keep_backup: bool = False,
) -> dict[str, Any]:
    """Validate and activate a staged tree, optionally retaining originals.

    No runtime is restarted. Unrelated files and legacy patch assets are retained.
    A failed promotion restores every overwritten file and removes new files.
    """
    if destination is not None and (config_dir.is_symlink() or destination.is_symlink()):
        raise ValueError("configuration relocation requires real directories")
    config_dir = config_dir.resolve()
    if destination is not None and destination.resolve() != config_dir:
        return _move_config(config_dir, destination.resolve(), environment=environment, keep_backup=keep_backup)
    target = config_dir / "config.yaml"
    backends = load_backends()
    legacy = config_dir / "models.yaml"
    modular = target.is_file()
    source = target if modular else legacy
    if not source.is_file():
        raise ValueError(f"legacy catalog not found: {legacy}")
    catalog = Catalog(source, backends)
    original = catalog.load()
    documents = deepcopy(catalog.documents) if catalog.shared else {}
    bases = {}
    owners = {}
    removed = set(catalog.documents) - {source} if modular and not catalog.shared else set()
    patch_root = config_dir / "monkey_patches"
    old_patch_roots = sorted((config_dir / "backends").glob("*/monkey_patches"))
    asset_moves = {}
    for plugin in backends.values():
        if hook := getattr(plugin, 'migrate_assets', None):
            for old, (new, content) in hook(config_dir).items():
                if not old.is_relative_to(config_dir) or not new.is_relative_to(config_dir):
                    raise ValueError('asset migration must stay inside the configuration')
                _check_destination(config_dir, old)
                _check_destination(config_dir, new)
                if old in asset_moves and asset_moves[old] != (new, content):
                    raise ValueError(f'conflicting asset migration: {old}')
                asset_moves[old] = (new, content)

    # audit: purpose=config.resolve; effects=pure; role=internal
    def patch_paths(value):
        if isinstance(value, list):
            return [patch_paths(item) for item in value]
        if not isinstance(value, dict):
            return value
        output = {key: patch_paths(item) for key, item in value.items()}
        if "monkey_patches" in output:
            selections = []
            for selection in output["monkey_patches"]:
                if isinstance(selection, dict) and Path(selection.get("root", patch_root)).is_relative_to(patch_root):
                    prefix = Path(selection.get("root", patch_root)).relative_to(patch_root)
                    selections.extend((prefix / path).as_posix() for path in selection["paths"])
                else:
                    selections.append(selection)
            output["monkey_patches"] = selections
        return output

    # audit: purpose=path.resolve; effects=pure; role=internal
    def owner_path(previous):
        if catalog.shared:
            return previous
        if not modular:
            return config_dir / "models/models.yaml"
        parts = previous.relative_to(config_dir / "backends").parts
        tail = parts[2:] if len(parts) > 2 and parts[1] == "models" else parts[1:]
        destination = config_dir / "models" / parts[0] / Path(*tail)
        if owners.setdefault(destination, previous) != previous:
            raise ValueError(f"catalog destination collision: {owners[destination]} and {previous}")
        return destination

    # audit: purpose=config.resolve; effects=filesystem,unknown; role=internal
    def converted(record, backend, base, inherited=()):
        if backend not in backends:
            raise ValueError(f"unknown backend: {backend!r}")
        hook = getattr(backends[backend], "convert_record_patches", None)
        value = hook(record, config_dir, base=base, inherited=inherited) if hook else deepcopy(record)
        for old_root in old_patch_roots:
            value = _relocate(value, old_root, patch_root)
        return patch_paths(value)

    settings = {
        key: deepcopy(value)
        for key, value in original.items()
        if key not in {"models", "backend_defaults"} and (modular or key != "active_model")
    }
    if not modular:
        settings.setdefault("api_model_switching", False)
        settings.setdefault("autoload", True)
        if fresh:
            settings.update(api_model_switching=True, autoload=False)
    for backend in backends:
        settings = converted(settings, backend, config_dir)
    documents[target] = settings
    for backend, defaults in (original.get("backend_defaults") or {}).items():
        previous = catalog.defaults_sources.get(backend, source)
        value = converted(defaults, backend, previous.parent, inherited=(original,))
        if not catalog.shared:
            value = resolve_record_paths(value, previous.parent, backends[backend])
        path = owner_path(previous)
        documents.setdefault(path, {}).setdefault("backend_defaults", {})[backend] = value
        bases[path] = previous.parent
    for name, record in (original.get("models") or {}).items():
        backend = record.get("backend")
        previous = catalog.sources[name]
        value = converted(record, backend, previous.parent,
                          inherited=(original, (original.get("backend_defaults") or {}).get(backend) or {}))
        if not catalog.shared:
            value = resolve_record_paths(value, previous.parent, backends[backend])
        value["backend"] = backend
        path = owner_path(previous)
        documents.setdefault(path, {}).setdefault("models", {})[name] = value
        bases[path] = previous.parent
    if not catalog.shared and not any(path != target for path in documents):
        documents[config_dir / "models/models.yaml"] = {"models": {}}
    changed = {
        path for path, document in documents.items()
        if not modular or document != catalog.documents.get(path)
    }
    if asset_moves or old_patch_roots or (modular and legacy.is_file()):
        changed.add(target)
    if not changed:
        validate_config(target, backends=backends, environment=environment)
        return {"migrated": False, "config": str(target), "backup": None}
    inherited = parent_environment(config_dir, environment)
    selected = read_env(config_dir / ".env")
    raw_env = {**inherited, **selected}
    env = config_environment(config_dir, inherited)
    gateway_ports(env, backends)
    env_updates = {} if modular else {
        key: env[key] for key in selected if key in env and env[key] != selected[key]
    }
    if not modular:
        if not fresh:
            if raw_env.get("INFERENCE_MANAGER_HF_CACHE_DIR") != "":
                env_updates["INFERENCE_MANAGER_HF_CACHE_DIR"] = str(
                    huggingface_cache_dir(config_dir, env)
                )
            if raw_env.get("INFERENCE_MANAGER_STATE_FILE") != "":
                env_updates["INFERENCE_MANAGER_STATE_FILE"] = str(resolve_path(
                    config_dir, env.get("INFERENCE_MANAGER_STATE_FILE", "state/control-state.json")
                ))
        root = resolve_path(
            config_dir,
            raw_env.get("INFERENCE_MANAGER_ROOT") or Path(__file__).resolve().parents[1],
        )
        for plugin in backends.values():
            if not fresh and (hook := getattr(plugin, "migrate_environment", None)):
                env_updates.update(hook(root, config_dir, raw_env))
    stage = Path(tempfile.mkdtemp(prefix=".migration-", dir=config_dir))
    backup = None
    replaced: dict[Path, Path | None] = {}
    try:
        shipped_patches = shipped_config_dir() / "monkey_patches"
        if shipped_patches.is_dir():
            shutil.copytree(shipped_patches, stage / "monkey_patches", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        local_assets = {}
        for root in (patch_root, *old_patch_roots):
            if not root.exists():
                continue
            if root.is_symlink():
                raise ValueError(f"patch directory must not be a symlink during migration: {root}")
            for path in sorted(root.rglob("*")):
                if path.is_symlink():
                    raise ValueError(f"patch source must not be a symlink during migration: {path}")
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                moved, content = asset_moves.get(path, (config_dir / 'monkey_patches' / path.relative_to(root), path.read_bytes()))
                destination = stage / moved.relative_to(config_dir)
                if destination in local_assets and local_assets[destination] != content:
                    raise ValueError(f"conflicting monkey patch assets: {path}")
                local_assets[destination] = content
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
                shutil.copymode(path, destination)
                if root != patch_root or path in asset_moves:
                    removed.add(path)
        for path, document in documents.items():
            prepared = deepcopy(document)
            if path == target:
                for plugin in backends.values():
                    prepared = resolve_record_paths(prepared, config_dir, plugin)
            else:
                base = bases.get(path, config_dir)
                prepared["backend_defaults"] = {
                    backend: resolve_record_paths(record, base, backends[backend])
                    for backend, record in prepared.get("backend_defaults", {}).items()
                } if "backend_defaults" in prepared else {}
                if not prepared["backend_defaults"]:
                    prepared.pop("backend_defaults", None)
                if "models" in prepared:
                    prepared["models"] = {
                        name: resolve_record_paths(record, base, backends[record["backend"]])
                        for name, record in prepared["models"].items()
                    }
            staged = stage / path.relative_to(config_dir)
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(yaml.safe_dump(prepared, sort_keys=False), encoding="utf-8")
        original_env = (
            (config_dir / ".env").read_text(encoding="utf-8")
            if (config_dir / ".env").exists()
            else ""
        )
        (stage / ".env").write_text(
            _env_text(original_env, {
                **{key: env[key] for key in selected if key in env}, **env_updates,
            }), encoding="utf-8"
        )
        (stage / ".env").chmod(0o600)
        validate_config(
            stage / "config.yaml", backends=backends, environment={**env, **env_updates}
        )

        # Restore untouched fragments byte-for-byte; only converted owners are promoted.
        for path, document in documents.items():
            staged = stage / path.relative_to(config_dir)
            if modular and path in catalog.documents:
                staged.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
            else:
                value = _relocate(load_yaml(staged), stage, config_dir)
                staged.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        (stage / ".env").write_text(_env_text(original_env, env_updates), encoding="utf-8")
        files = sorted(
            path for path in stage.rglob("*") if path.is_file()
            and not (modular and path == stage / ".env")
            and (config_dir / path.relative_to(stage) not in documents
                 or config_dir / path.relative_to(stage) in changed)
        )
        if stage / "config.yaml" in files:
            files.remove(stage / "config.yaml")
            files.append(stage / "config.yaml")  # Activation always happens last.
        for source in files:
            _check_destination(config_dir, config_dir / source.relative_to(stage))
        backup_root = config_dir / "backups" if keep_backup else stage / "originals"
        if backup_root.is_symlink():
            raise ValueError(f"migration backup directory is a symlink: {backup_root}")
        backup_root.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix="catalog-", dir=backup_root))
        backup.chmod(0o700)
        if not modular:
            shutil.copy2(legacy, backup / "models.yaml")
        if (config_dir / ".env").is_file():
            shutil.copy2(config_dir / ".env", backup / ".env")
        for source in files:
            relative = source.relative_to(stage)
            destination = config_dir / relative
            if (
                destination.is_file()
                and destination.read_bytes() == source.read_bytes()
            ):
                continue
            previous = None
            if destination.exists():
                previous = backup / relative
                previous.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, previous)
            replaced[destination] = previous
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
        for old_path in sorted(removed):
            previous = backup / old_path.relative_to(config_dir)
            previous.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_path, previous)
            replaced[old_path] = previous
            old_path.unlink()
        if legacy.is_file():
            if not (backup / "models.yaml").exists():
                shutil.copy2(legacy, backup / "models.yaml")
            legacy.unlink()
        for root in old_patch_roots:
            shutil.rmtree(root, ignore_errors=True)
        for directory in sorted({parent for path in removed for parent in path.parents
                                 if parent != config_dir / "backends" and parent.is_relative_to(config_dir / "backends")}
                                | set((config_dir / "backends").glob("*/models")),
                                key=lambda path: len(path.parts), reverse=True):
            # Remove empty catalog directories; leave backend implementations/assets.
            try:
                directory.rmdir()
            except OSError:
                pass
        return {"migrated": True, "config": str(target), "backup": str(backup) if keep_backup else None}
    except BaseException:
        for destination, previous in reversed(tuple(replaced.items())):
            if previous is None:
                destination.unlink(missing_ok=True)
            else:
                shutil.copy2(previous, destination)
        raise
    finally:
        shutil.rmtree(stage)


# audit: purpose=config.write; effects=filesystem,state,unknown; role=internal
def _move_config(source: Path, target: Path, *, environment=None, keep_backup: bool = False) -> dict[str, Any]:
    """Merge into the canonical home without removing the source before validation."""
    if not source.exists():
        validate_config(config_path(target), environment=environment)
        return {"migrated": False, "config": str(config_path(target)), "backup": None}
    if source.is_symlink() or target.is_symlink() or target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("configuration relocation requires separate, real directories")
    if next(source.rglob("pyvenv.cfg"), None) is not None:
        raise ValueError("legacy configuration contains a Python environment; reinstall or move its runtime before relocation")
    backends = load_backends()
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".inference-manager-migration-", dir=target.parent))
    stage = work / "config"
    previous = work / "previous"
    promoted = False

    # audit: purpose=config.write; effects=filesystem,state,unknown; role=internal
    def prepare(original: Path, prepared: Path) -> None:
        shutil.copytree(original, prepared, symlinks=True)
        for path in prepared.rglob("*"):
            if path.is_symlink():
                link = (original / path.relative_to(prepared)).resolve()
                path.unlink()
                path.symlink_to(_relocate(str(link), original, prepared))
        catalog = Catalog(config_path(original), backends)
        data = catalog.load()

        # audit: purpose=config.resolve; effects=filesystem,unknown; role=internal
        def resolved(record, backend, base, inherited=()):
            plugin = backends[backend]
            hook = getattr(plugin, "convert_record_patches", None)
            value = hook(record, original, base=base, inherited=inherited) if hook else record
            return resolve_record_paths(value, base, plugin)

        for path, document in catalog.documents.items():
            value = deepcopy(document)
            if path == catalog.path:
                for backend in backends:
                    value = resolved(value, backend, path.parent)
            for backend, owner in catalog.defaults_sources.items():
                if owner != path:
                    continue
                if catalog.modular and not catalog.shared:
                    value["defaults"] = resolved(value["defaults"], backend, path.parent, (data,))
                else:
                    value["backend_defaults"][backend] = resolved(value["backend_defaults"][backend], backend, path.parent, (data,))
            for name, record in (value.get("models") or {}).items():
                backend = data["models"][name]["backend"]
                value["models"][name] = resolved(record, backend, path.parent, (data, (data.get("backend_defaults") or {}).get(backend) or {}))
            staged_document = prepared / path.relative_to(original)
            if staged_document.is_symlink():
                staged_document.unlink()
            staged_document.write_text(
                yaml.safe_dump(_relocate(value, original, prepared), sort_keys=False), encoding="utf-8"
            )
        selected = read_env(original / ".env")
        effective = config_environment(original, environment)
        text = (original / ".env").read_text(encoding="utf-8") if (original / ".env").is_file() else ""
        if (prepared / ".env").is_symlink():
            (prepared / ".env").unlink()
        (prepared / ".env").write_text(_env_text(text, {
            key: _relocate(effective[key], original, prepared) for key in selected if key in effective
        }), encoding="utf-8")
        migrate_config(prepared, environment=_relocate(effective, original, prepared))

    # audit: purpose=config.write; effects=filesystem; role=internal
    def preserve_originals(original: Path, recovery: Path) -> None:
        catalog = Catalog(config_path(original), backends)
        catalog.load()
        for path in (original / ".env", *catalog.documents):
            if path.is_file():
                saved = recovery / path.relative_to(original)
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, saved)

    try:
        prepare(source, stage)
        backup_root = stage / "backups" if keep_backup else work / "originals"
        if backup_root.is_symlink():
            raise ValueError("migration backup directory must not be a symlink")
        backup_root.mkdir(parents=True, exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix="legacy-layout-", dir=backup_root))
        preserve_originals(source, backup)
        if target.exists():
            preserve_originals(target, backup / "previous-target")
            incoming = work / "incoming"
            if config_path(target).is_file():
                prepare(target, incoming)
            else:
                shutil.copytree(target, incoming, symlinks=True)
            legacy_values = read_env(stage / ".env")
            old_catalog, new_catalog = Catalog(stage / "config.yaml", backends), Catalog(incoming / "config.yaml", backends)
            old_catalog.load()
            new_catalog.load()
            for name in old_catalog.sources.keys() & new_catalog.sources.keys():
                owner = old_catalog.sources[name]
                document = load_yaml(owner)
                document["models"].pop(name)
                owner.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
            for path in sorted(incoming.rglob("*")):
                relative = path.relative_to(incoming)
                destination = stage / relative
                directory = path.is_dir() and not path.is_symlink()
                for parent in destination.parents:
                    if parent == stage:
                        break
                    if parent.is_symlink():
                        raise ValueError(f"migration destination contains a symlink: {parent}")
                if destination.exists() and (destination.is_dir() and not destination.is_symlink()) != directory:
                    saved = backup / "conflicts" / relative
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    destination.rename(saved)
                if directory:
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if destination.is_file() and destination.read_bytes() != path.read_bytes():
                    saved = backup / "conflicts" / relative
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(destination, saved)
                if destination.is_symlink():
                    destination.unlink()
                destination.parent.mkdir(parents=True, exist_ok=True)
                if path in new_catalog.documents and destination in old_catalog.documents:
                    from .schemas import merge_args

                    combined = merge_args(load_yaml(destination), load_yaml(path))
                    destination.write_text(yaml.safe_dump(combined, sort_keys=False), encoding="utf-8")
                    continue
                if path.is_symlink():
                    destination.unlink(missing_ok=True)
                    destination.symlink_to(_relocate(str(path.readlink()), incoming, stage))
                else:
                    shutil.copy2(path, destination)
            # Keep variables absent from the new config; present values, even empty, win.
            values = {**legacy_values, **read_env(incoming / ".env")}
            values = _relocate(values, incoming, stage)
            (stage / ".env").write_text(_env_text("", values), encoding="utf-8")
        asset_paths = {}
        for plugin in backends.values():
            if hook := getattr(plugin, "relocate_config_assets", None):
                asset_paths.update(hook(stage))
        catalog = Catalog(stage / "config.yaml", backends)
        catalog.load()
        for path in catalog.documents:
            value = _relocate(load_yaml(path), source, stage)
            if config_path(target).is_file():
                value = _relocate(value, work / "incoming", stage)
                value = _relocate(value, target, stage)
            for old_path, new_path in asset_paths.items():
                value = _relocate(value, old_path, new_path)
            path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        validate_config(stage / "config.yaml", backends=backends, environment=environment)
        for path in stage.rglob("*"):
            if "backups" in path.relative_to(stage).parts:
                continue
            if path.is_symlink():
                link = _relocate(str(path.readlink()), source, stage)
                for old_path, new_path in asset_paths.items():
                    link = _relocate(link, old_path, new_path)
                link = _relocate(link, stage, target)
                if link != str(path.readlink()):
                    path.unlink()
                    path.symlink_to(link)
            elif path.is_file() and (path in catalog.documents or (path.suffix == ".json" and "state" in path.relative_to(stage).parts)):
                value = load_yaml(path) if path.suffix != ".json" else json.loads(path.read_text(encoding="utf-8"))
                value = _relocate(_relocate(value, source, stage), stage, target)
                path.write_text(yaml.safe_dump(value, sort_keys=False) if path.suffix != ".json" else json.dumps(value), encoding="utf-8")
        (stage / ".env").write_text(_env_text("", _relocate(read_env(stage / ".env"), stage, target)), encoding="utf-8")
        (stage / ".env").chmod(0o600)
        if target.exists():
            target.rename(previous)
        stage.rename(target)
        promoted = True
        validate_config(target / "config.yaml", backends=backends, environment=environment)
        source.rename(work / "legacy")
        return {"migrated": True, "config": str(target / "config.yaml"), "backup": str(target / backup.relative_to(stage)) if keep_backup else None}
    except BaseException:
        if promoted:
            shutil.rmtree(target)
        if previous.exists():
            previous.rename(target)
        raise
    finally:
        shutil.rmtree(work)
