from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

CONFIG_DIR_ENV = "INFERENCE_MANAGER_CONFIG_DIR"
CONFIG_NAME = ".inference-manager"
_LEGACY_CONFIG_NAME = ".llm-control"
_BOOTSTRAP_DIRECTORY: Path | None = None
_BOOTSTRAP_PARENT: dict[str, str] = {}
_BOOTSTRAP_APPLIED: dict[str, str] = {}


# audit: purpose=environment.resolve; effects=pure; role=internal
def _canonical_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Accept pre-rename keys at the boundary; canonical keys win by presence."""
    values = {key: value for key, value in environ.items() if not key.startswith("LLM_CONTROL_")}
    for key, value in environ.items():
        if key.startswith("LLM_CONTROL_"):
            values.setdefault("INFERENCE_MANAGER_" + key.removeprefix("LLM_CONTROL_"), value)
    return values


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def config_path(config_dir: Path) -> Path:
    """config.yaml is the activation marker for a modular catalog."""
    canonical = config_dir / "config.yaml"
    legacy = config_dir / "models.yaml"
    return canonical if canonical.is_file() or not legacy.is_file() else legacy


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def shipped_config_dir(package_dir: Path | None = None) -> Path:
    package_dir = package_dir or Path(__file__).resolve().parent
    checkout = package_dir.parent / CONFIG_NAME
    return checkout if config_path(checkout).is_file() else Path(sys.prefix) / "share/inference-manager/defaults"


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def package_resource(relative: str) -> Path:
    checkout = Path(__file__).resolve().parent.parent / relative
    return checkout if checkout.is_file() else Path(sys.prefix) / "share/inference-manager" / relative


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def config_candidates(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return config locations in discovery order."""
    package_dir = package_dir or Path(__file__).resolve().parent
    environ = _canonical_environment(os.environ if environ is None else environ)
    candidates: list[Path] = []
    if configured := environ.get(CONFIG_DIR_ENV):
        candidates.append(Path(configured).expanduser())
    candidates.append((home or Path.home()) / CONFIG_NAME)
    return list(dict.fromkeys(path.resolve() for path in candidates))


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def find_config_dir(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    candidates = config_candidates(package_dir, home, environ)
    if _canonical_environment(os.environ if environ is None else environ).get(CONFIG_DIR_ENV):
        candidates = candidates[:1]
    for candidate in candidates:
        if config_path(candidate).is_file():
            return candidate
    checked = ", ".join(map(str, candidates))
    raise FileNotFoundError(f"inference-manager config not found; checked: {checked}")


# audit: purpose=config.read; effects=filesystem; role=shared-helper
def read_env(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE files, retaining present empty values."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key = key.strip()
        if key:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                if value[0] == '"':
                    try:
                        value = json.loads(value)
                    except json.JSONDecodeError:
                        value = value[1:-1]
                else:
                    value = value[1:-1]
            values[key] = value
    return _canonical_environment(values)


# audit: purpose=config.write; effects=pure; role=shared-helper
def env_text(original: str, updates: Mapping[str, str]) -> str:
    remaining = dict(updates)
    lines = []
    for line in original.splitlines():
        key = line.strip().removeprefix("export ").partition("=")[0].strip()
        if key in updates:
            if key in remaining:
                lines.append(f"{key}={json.dumps(remaining.pop(key))}")
        else:
            lines.append(line)
    lines.extend(f"{key}={json.dumps(value)}" for key, value in remaining.items())
    return "\n".join(lines) + "\n"


# audit: purpose=config.write; effects=filesystem; role=shared-helper
def write_env_values(path: Path, updates: Mapping[str, str]) -> None:
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(env_text(original, updates))
            stream.close()
            temporary.chmod(0o600)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


# audit: purpose=environment.resolve; effects=filesystem; role=shared-helper
def parent_environment(
    config_dir: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return inherited values, excluding a previously loaded different .env."""
    merged = dict(os.environ if environ is None else environ)
    if environ is None and _BOOTSTRAP_DIRECTORY not in (None, config_dir.resolve()):
        # Selecting another config must not inherit values loaded from the first.
        for key, value in _BOOTSTRAP_APPLIED.items():
            if merged.get(key) != value:
                continue
            if key in _BOOTSTRAP_PARENT:
                merged[key] = _BOOTSTRAP_PARENT[key]
            else:
                merged.pop(key, None)
    return _canonical_environment(merged)


# audit: purpose=environment.resolve; effects=filesystem; role=shared-helper
def config_environment(config_dir: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Merge process and config environment; selected .env wins by presence."""
    merged = parent_environment(config_dir, environ)
    selected = read_env(config_dir / ".env")
    selected.pop(CONFIG_DIR_ENV, None)
    merged.update(selected)
    for key, value in merged.items():
        native_cache = key in {
            "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_TOKEN_PATH",
            "HF_DATASETS_CACHE", "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE",
            "HF_XET_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME",
        }
        managed_path = key.startswith("INFERENCE_MANAGER_") and key.endswith(
            ("_DIR", "_FILE", "_ROOT", "_HOME")
        ) and key != CONFIG_DIR_ENV
        if value and (native_cache or managed_path):
            merged[key] = str(resolve_path(config_dir, value))
    return merged


# audit: purpose=environment.resolve; effects=filesystem,state; role=shared-helper
def load_environment() -> Path | None:
    """Apply the selected .env before importing environment-sensitive libraries."""
    global _BOOTSTRAP_DIRECTORY, _BOOTSTRAP_PARENT, _BOOTSTRAP_APPLIED
    parent = _canonical_environment(os.environ)
    for key in tuple(os.environ):
        if key.startswith("LLM_CONTROL_"):
            del os.environ[key]
    os.environ.update(parent)
    if os.environ.get("INFERENCE_MANAGER_CHILD_ENV_RESOLVED") == "1":
        return None
    try:
        selected = find_config_dir()
    except FileNotFoundError:
        return None  # A first install must work before configuration exists.
    effective = config_environment(selected)
    _BOOTSTRAP_DIRECTORY = selected
    _BOOTSTRAP_PARENT = parent
    _BOOTSTRAP_APPLIED = {
        key: value for key, value in effective.items() if parent.get(key) != value
    }
    os.environ.update(effective)
    return selected


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def huggingface_cache_dir(config_dir: Path, env: Mapping[str, str]) -> Path:
    if "INFERENCE_MANAGER_HF_CACHE_DIR" in env:
        return resolve_path(config_dir, env["INFERENCE_MANAGER_HF_CACHE_DIR"])
    if config_path(config_dir).name == "models.yaml":
        # Legacy catalogs retain their effective cache until migration pins it.
        return resolve_path(config_dir, "hf-cache")
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if key in env:
            return resolve_path(config_dir, env[key])
    home = env.get("HF_HOME")
    if home is None:
        cache = env.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
        home = str(resolve_path(config_dir, cache) / "huggingface")
    return resolve_path(config_dir, home) / "hub"


# audit: purpose=environment.resolve; effects=pure; role=shared-helper
def backend_env_prefix(backend: str) -> str:
    return "INFERENCE_MANAGER_" + re.sub(r"[^A-Za-z0-9]+", "_", backend).upper()


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def backend_paths(config_dir: Path, backend: str, env: Mapping[str, str]) -> dict[str, str]:
    data = resolve_path(
        config_dir, env.get("INFERENCE_MANAGER_DATA_DIR") or Path.home() / CONFIG_NAME
    )
    prefix = backend_env_prefix(backend)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", backend)
    return {
        kind: str(resolve_path(config_dir, env.get(f"{prefix}_{kind.upper()}_DIR") or data / folder / slug))
        for kind, folder in (("runtime", "runtimes"), ("source", "sources"))
    }


# audit: purpose=config.validate; effects=pure; role=shared-helper
def gateway_ports(env: Mapping[str, str], backends=()) -> dict[str, int]:
    """Validate configured public ports; selection/allocation belongs to install."""
    keys = {"manager": "INFERENCE_MANAGER_PORT"}
    keys.update({name: backend_env_prefix(name) + "_PORT" for name in backends})
    ports: dict[str, int] = {}
    for name, key in keys.items():
        value = env.get(key, "8000" if name == "manager" else "")
        if not value and name != "manager":
            continue
        if not value.isdigit() or not 1 <= int(value) <= 65535:
            raise ValueError(f"{key} must be a port between 1 and 65535")
        port = int(value)
        if port in ports.values():
            raise ValueError(f"{key} conflicts with another public port ({port})")
        ports[name] = port
    return ports


# audit: purpose=auth.check; effects=pure; role=shared-helper
def resolve_huggingface_token(env: Mapping[str, str]) -> str | bool | None:
    """Return an explicit token, False for anonymous, or None for the credential store."""
    if "HUGGING_FACE_HUB_TOKEN" in env:
        return env["HUGGING_FACE_HUB_TOKEN"] or False
    if "HF_TOKEN" in env:
        return env["HF_TOKEN"] or False
    return None


# audit: purpose=path.resolve; effects=filesystem; role=shared-helper
def resolve_path(config_dir: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


# audit: purpose=config.write; effects=filesystem,state,unknown; role=shared-helper
def install_config_dir(
    package_dir: Path | None = None,
    home: Path | None = None,
    environ: Mapping[str, str] | None = None,
    *,
    components: set[str] | None = None,
    keep_backup: bool = False,
) -> Path:
    from .migration import migrate_config

    if components is not None and components - {'backends', 'models', 'monkey_patches'}:
        raise ValueError('unknown bundled component')

    package_dir = package_dir or Path(__file__).resolve().parent
    environ = _canonical_environment(os.environ if environ is None else environ)
    home = home or Path.home()
    target = Path(environ.get(CONFIG_DIR_ENV) or home / CONFIG_NAME).expanduser().resolve()
    legacy = home / _LEGACY_CONFIG_NAME
    if target == (home / CONFIG_NAME).resolve() and config_path(legacy).is_file():
        migrate_config(legacy, destination=target, environment=environ, keep_backup=keep_backup)
    source = shipped_config_dir(package_dir)
    if not config_path(source).is_file():
        raise FileNotFoundError(f"shipped config not found: {source}")
    if target != source.resolve() and target.is_relative_to(source.resolve()):
        raise ValueError("configuration target must not be nested inside shipped defaults")
    existing = config_path(target).is_file()
    target.mkdir(parents=True, exist_ok=True)
    for directory, names, files in os.walk(source):
        (target / Path(directory).relative_to(source)).mkdir(parents=True, exist_ok=True)
        names[:] = [name for name in names if name not in {
            "backups", "state", "__pycache__", "hf-cache", "runtimes", "sources",
            "tools", "benchmark-results",
        } and not name.startswith(".migration-")
            and not (existing and Path(directory) == source and name == "models")
            and not (components is not None and Path(directory) == source
                     and name in {'backends', 'models', 'monkey_patches'})]
        for name in files:
            if name == ".env" or name.endswith((".bak", ".pyc", ".pyo")):
                continue
            path = Path(directory) / name
            relative = path.relative_to(source)
            destination = target / relative
            # Seed code/assets without adding shipped models to an existing catalog.
            catalog = relative in {Path("config.yaml"), Path("models.yaml")} or relative.parts[0] == "models"
            if destination.exists() or (existing and catalog):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    example, env_file = target / ".env.example", target / ".env"
    if example.is_file() and not env_file.exists():
        shutil.copy2(example, env_file)
    if env_file.exists():
        env_file.chmod(0o600)
    if config_path(target).is_file() and not (target / "models").is_dir() and (
        components is None or existing or (target / "models.yaml").is_file()
    ):
        migrate_config(target, fresh=not existing, environment=environ, keep_backup=keep_backup)
    if components is not None:
        from .bundled import update_bundled

        update_bundled(target, source, components, keep_backup=keep_backup)
    (target / "models").mkdir(exist_ok=True)
    (target / "monkey_patches").mkdir(exist_ok=True)
    remove_unused_cache(target, config_environment(target, environ))
    return target


# audit: purpose=model.download; effects=filesystem; role=internal
def remove_unused_cache(config_dir: Path, env: Mapping[str, str]) -> None:
    cache = config_dir / "hf-cache"
    if config_path(config_dir).name != "config.yaml" or huggingface_cache_dir(config_dir, env) == cache or cache.is_symlink():
        return
    try:
        cache.rmdir()  # Only succeeds for an empty directory.
    except OSError:
        pass


# audit: purpose=cli.dispatch; effects=filesystem,state,terminal,unknown; role=entrypoint
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Locate or install inference-manager config."
    )
    parser.add_argument(
        "--install", action="store_true", help="copy shipped defaults when absent"
    )
    args = parser.parse_args(argv)
    print(install_config_dir() if args.install else find_config_dir())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
