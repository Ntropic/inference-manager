"""Install mixed GitHub bundles into the existing configuration directories."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from .config import config_path
from .runtime import _installation_lock, _write_json, checkout_source, read_json_object

KINDS = ('backends', 'monkey_patches', 'models')


# audit: purpose=config.validate; effects=pure; role=shared-helper
def github_repository(url: str) -> tuple[str, str]:
    """Accept repository URLs, not web tree/blob URLs or credential-bearing URLs."""
    parsed = urlsplit(url)
    match = re.fullmatch(r'/([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_][A-Za-z0-9_.-]*?)(?:\.git)?/?', parsed.path)
    if parsed.scheme != 'https' or parsed.netloc.lower() != 'github.com' or parsed.query or parsed.fragment or not match:
        raise ValueError('expected https://github.com/OWNER/REPOSITORY; use --ref for a branch, tag or commit')
    owner, name = match.groups()
    key = f'{owner.lower()}/{name.lower()}'
    return f'https://github.com/{key}.git', key


# audit: purpose=config.validate; effects=filesystem,process,unknown; role=internal
def _validate_bundle(stage: Path, env: dict[str, str]) -> None:
    """Use existing plugin, catalog and patch validators in a fresh interpreter."""
    child = {**env, 'INFERENCE_MANAGER_CONFIG_DIR': str(stage), 'PYTHONDONTWRITEBYTECODE': '1'}
    code = '''
import sys
from pathlib import Path
from inference_manager.config import config_path
from inference_manager.migration import validate_config
from inference_manager.monkey_patches import patch_requirements
root = Path(sys.argv[1])
registry = validate_config(config_path(root))
for path in (root / 'monkey_patches').rglob('patch_*.py'):
    patch_requirements(path)
'''
    completed = subprocess.run([sys.executable, '-c', code, str(stage)], env=child,
                               text=True, capture_output=True, timeout=120)
    if completed.returncode:
        raise ValueError('plugin validation failed:\n' + (completed.stderr.strip() or completed.stdout.strip()))


# audit: purpose=runtime.install; effects=filesystem,network,process,state,unknown; role=shared-helper
def install_github(url: str, config_dir: Path, *, ref: str | None = None, update: bool = False, env=None) -> dict:
    """Install or update a validated bundle, preserving local edits and runtimes."""
    repository, key = github_repository(url)
    config_dir = config_dir.resolve()
    if not config_path(config_dir).is_file() or not (config_dir / 'models').is_dir():
        raise ValueError('initialize the modular configuration with inference-manager install first')
    environment = dict(os.environ if env is None else env)
    receipt = config_dir / 'state/plugins' / (key + '.json')
    # Keep recovery copies on the same filesystem so restoration needs no new disk space.
    with _installation_lock(config_dir), tempfile.TemporaryDirectory(prefix='.plugin-', dir=config_dir) as temporary:
        temporary = Path(temporary)
        previous = read_json_object(receipt)
        if receipt.exists() and (previous.get('repository') != repository or not isinstance(previous.get('files'), dict)):
            raise ValueError(f'invalid plugin receipt: {receipt}')
        if update and not previous:
            raise ValueError(f'plugin is not installed: {repository}; use add-plugin first')
        ref = ref if ref is not None else previous.get('ref', 'HEAD') if update else 'HEAD'
        if not isinstance(ref, str) or not ref or ref.startswith('-') or any(char.isspace() for char in ref):
            raise ValueError('--ref must be a Git branch, tag or commit')
        owned = {Path(name): digest for name, digest in previous.get('files', {}).items()}
        originals = temporary / 'originals'
        for relative, digest in owned.items():
            destination = _plugin_path(config_dir, relative)
            if not destination.is_file() or hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise ValueError(f'plugin file conflicts with local content: {relative}')
            backup = originals / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination, backup)
        source = temporary / 'repository'
        revision = checkout_source(repository, ref, source, env=environment)
        files = {}
        for kind in KINDS:
            directory = source / kind
            if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                raise ValueError(f'{kind} must be a directory, without symlinks')
            for path in sorted(directory.rglob('*')):
                if path.is_symlink():
                    raise ValueError(f'plugin symlinks are not supported: {path.relative_to(source)}')
                if path.is_file():
                    relative = path.relative_to(source)
                    if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
                        raise ValueError(f'hidden/generated plugin path is not supported: {relative}')
                    if kind == 'models' and path.suffix not in {'.yaml', '.yml'}:
                        raise ValueError(f'model fragments must be YAML: {relative}')
                    files[relative] = path
        if not files:
            raise ValueError('repository must contain backends/, monkey_patches/ or models/ files')
        if previous and previous.get('commit') != revision and not update:
            raise ValueError(f"plugin already installed at {previous.get('commit')}; use add-plugin --update")
        owned_groups = {Path(*path.parts[:2]) for path in owned if path.parts[0] != 'models'}
        for relative in files:
            destination = _plugin_path(config_dir, relative)
            # A directory selector can enable every new patch in that directory.
            # Require distinct top-level names instead of extending another bundle.
            top = relative if relative.parts[0] == 'models' else Path(*relative.parts[:2])
            if (config_dir / top).exists() and relative not in owned and top not in owned_groups:
                raise ValueError(f'plugin path already exists: {top}; choose a distinct bundle name')
            if destination.exists() and relative not in owned:
                raise ValueError(f'plugin file conflicts with local content: {relative}')
        stage = temporary / 'config'
        stage.mkdir()
        for name in ('config.yaml', 'models.yaml', '.env'):
            if (config_dir / name).is_file():
                shutil.copy2(config_dir / name, stage / name)
        for kind in KINDS:
            if (config_dir / kind).is_dir():
                shutil.copytree(config_dir / kind, stage / kind, symlinks=True,
                                ignore=shutil.ignore_patterns('__pycache__'))
        for relative in owned.keys() - files.keys():
            (stage / relative).unlink()
        for relative, path in files.items():
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        _validate_bundle(stage, environment)
        changed = {path for path in files if path not in owned or files[path].read_bytes() != (originals / path).read_bytes()}
        removed = owned.keys() - files.keys()
        published, directories = [], []
        try:
            # Recheck the complete bundle after validation, before changing any files.
            for relative in owned.keys() | files.keys():
                destination = _plugin_path(config_dir, relative)
                if relative in owned:
                    unchanged = destination.is_file() and destination.read_bytes() == (originals / relative).read_bytes()
                else:
                    unchanged = not destination.exists()
                if not unchanged:
                    raise ValueError(f'plugin destination changed during validation: {relative}')
            # Code and patches precede catalog publication.
            for relative in sorted(changed | removed, key=lambda value: (KINDS.index(value.parts[0]), value.as_posix())):
                destination = config_dir / relative
                if relative in removed:
                    destination.unlink()
                    published.append(relative)
                    continue
                missing = [parent for parent in destination.parents if parent != config_dir and parent.is_relative_to(config_dir) and not parent.exists()]
                for directory in reversed(missing):
                    directory.mkdir()
                    directories.append(directory)
                if relative not in owned:
                    destination.touch(exist_ok=False)
                published.append(relative)
                os.replace(stage / relative, destination)
            record = {'repository': repository, 'ref': ref, 'commit': revision,
                      'files': {path.as_posix(): hashlib.sha256(source.read_bytes()).hexdigest() for path, source in files.items()}}
            receipt.parent.mkdir(parents=True, exist_ok=True)
            _write_json(receipt, record)
        except BaseException:
            for relative in reversed(published):
                if relative in owned:
                    os.replace(originals / relative, config_dir / relative)
                else:
                    (config_dir / relative).unlink(missing_ok=True)
            for directory in reversed(directories):
                directory.rmdir()
            raise
        return {**record, 'installed_files': len(changed), 'removed_files': len(removed), 'config_dir': str(config_dir)}


# audit: purpose=config.validate; effects=filesystem; role=internal
def _plugin_path(root: Path, relative: Path) -> Path:
    """Validate payload and receipt paths before reading or modifying owned files."""
    if (relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] not in KINDS
            or any(part.startswith('.') or '\\' in part or ':' in part for part in relative.parts)):
        raise ValueError(f'invalid plugin path: {relative}')
    destination = root / relative
    for parent in (destination, *destination.parents):
        if parent == root:
            break
        if parent.is_symlink() or parent.is_junction():
            raise ValueError(f'installed path is a symlink: {parent}')
    return destination
