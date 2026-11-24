"""Backed-up updates of shipped plugins and named model declarations."""

from __future__ import annotations

import ast
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import yaml

from .catalog import load_yaml
from .plugins import KINDS, _plugin_path, _validate_bundle
from .runtime import _installation_lock, _write_json, read_json_object


# audit: purpose=path.resolve; effects=filesystem; role=internal
def _files(root: Path, kinds) -> dict[Path, Path]:
    files = {}
    for kind in kinds:
        for path in sorted((root / kind).rglob('*')):
            relative = path.relative_to(root)
            if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
                continue
            _plugin_path(root, relative)
            if path.is_file() and path.suffix not in {'.pyc', '.pyo', '.bak'}:
                files[relative] = path
    return files


# audit: purpose=catalog.manage; effects=filesystem; role=internal
def _merge_models(stage: Path, source: Path, shipped: dict[Path, Path], config_dir: Path) -> None:
    """Replace shipped names, wherever declared, without losing custom names."""
    incoming = {path: load_yaml(file) for path, file in shipped.items()
                if path.parts[0] == 'models' and path.suffix in {'.yaml', '.yml'}}
    existing = {path: load_yaml(file) for path, file in _files(stage, ['models']).items()
                if path.suffix in {'.yaml', '.yml'}}
    from .catalog import Catalog

    for documents in (incoming, existing):
        for path, document in documents.items():
            for section in ('models', 'backend_defaults'):
                if section in document:
                    document[section] = Catalog._mapping(document[section], section, path)
    for section in ('models', 'backend_defaults'):
        owners = {}
        for path, document in existing.items():
            for name in document.get(section, {}) or {}:
                if name in owners:
                    raise ValueError(f'duplicate {section} entry: {name}')
                owners[name] = path
        seen = set()
        for path, document in incoming.items():
            for name, value in (document.get(section) or {}).items():
                if name in seen:
                    raise ValueError(f'duplicate bundled {section} entry: {name}')
                seen.add(name)
                owner = owners.get(name)
                old = existing[owner][section].pop(name) if owner is not None else {}
                # Extra variants are custom model additions too.
                if section == 'models' and isinstance(old, dict) and old.get('variants'):
                    variants = old['variants']
                    if owner != path:
                        from .catalog import resolve_record_paths

                        variants = {name: resolve_record_paths(record, config_dir / owner.parent)
                                    for name, record in variants.items()}
                    value = {**value, 'variants': {**variants, **(value.get('variants') or {})}}
                existing.setdefault(path, {}).setdefault(section, {})[name] = value
    for path, document in incoming.items():
        existing.setdefault(path, {}).update({key: value for key, value in document.items()
                                              if key not in {'models', 'backend_defaults'}})
    for path, document in existing.items():
        destination = stage / path
        if document == load_yaml(destination):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path in incoming and document == incoming[path]:
            shutil.copy2(source / path, destination)
        else:
            destination.write_text(yaml.safe_dump(document, sort_keys=False), encoding='utf-8')


# audit: purpose=config.validate; effects=filesystem; role=internal
def _obsolete_delegates(stage: Path, shipped: dict[Path, Path]):
    """Recognize the old metadata-only adapters, even before receipts existed."""
    from .monkey_patches import patch_metadata

    # Retire the mistakenly split SM120 entrypoints only when their atomic
    # replacement ships and their bytes match ours. Preserve custom edits.
    if Path('monkey_patches/sm120/vllm_pr_59791/patch_vllm_pr_59791.py') in shipped:
        # #59791 supersedes both the larger Qwen port and its optional XQA
        # companion. Only retire known shipped bytes; never custom edits.
        for relative, digest in {
            'sm120/vllm_pr_46329/patch_vllm_pr_46329.py': 'bed0871a8868541c642b231a35a82d7c472bd9cb11b8cde6485e5cb17f3c1b5e',
            'nvfp4/nvfp4_xqa_decode/patch_nvfp4_xqa_decode.py': 'ec0ee3616c554edf41057fe69161a2831cefa3543d80cd470a124f4190477459',
        }.items():
            path = Path('monkey_patches') / relative
            old = stage / path
            if path not in shipped and old.is_file() and hashlib.sha256(old.read_bytes()).hexdigest() == digest:
                yield path
        retired_sm120 = {
            'gdn_prefill/patch_gdn_prefill.py': '08b5b9c8aa1ad5f7dc74020e8bc31101156aefc4f6788410049a34fea2eb4aa9',
            'nvfp4_calibration/patch_nvfp4_calibration.py': '088760f423cad14fb334eec174e1629ba7b5b5ee547c12779d71e4534b041c19',
            'nvfp4_graphs/patch_nvfp4_graphs.py': 'b3da5c372a8db8e0baa40b8b618bc4ad1e382e930936fe0b5a1d7d65e90c3327',
            'nvfp4_writer/patch_nvfp4_writer.py': '3ce8dd559bfb68b0b3f91aceef97e7d7e980b08c7be70a83b7a21916610c9c25',
            'nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py': '0a6bf0a438f9ce940d02d9b7ea92bb1cbf3bc424276db6f3be5f5b83a74f64e9',
            'nvfp4_kv_sm120/patch_v029.py': '75f24140bd5099aacf8ba7007d8a81f93fd286fce84df9d9479ba511902ae748',
            'flashinfer_prefill_repack/patch_flashinfer_prefill_repack.py': 'e6b186a66ef07418f82c579dda72d5da52429ccd9f59b41c8b7436a8b7a73e5f',
            'nvfp4_kv_sm120/flashinfer_sm120_prefill.patch': '7cfb3a77ce2d58a856556b84c8cd3ef9bc5a9be822c8a9cd37a8761c507b2463',
        }
        for relative, digest in retired_sm120.items():
            path = Path('monkey_patches/sm120') / relative
            old = stage / path
            if path not in shipped and old.is_file() and hashlib.sha256(old.read_bytes()).hexdigest() == digest:
                yield path

    for path in _files(stage, ['monkey_patches']):
        if path in shipped or not path.name.startswith('patch_v') or path.suffix != '.py':
            continue
        nodes = ast.parse((stage / path).read_text()).body
        nodes = [node for node in nodes if not (isinstance(node, ast.Expr)
                 and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))]
        if not nodes or not isinstance(nodes[0], ast.ImportFrom):
            continue
        imp = nodes[0]
        if imp.level != 1 or not imp.module or '.' in imp.module or [(a.name, a.asname) for a in imp.names] != [('apply', None)]:
            continue
        replacement = path.with_name(imp.module + '.py')
        if replacement not in shipped:
            continue
        values = {}
        for node in nodes[1:]:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                break
            key = node.targets[0].id
            if key not in {'TARGET_PACKAGES', 'PATCH_VERSION', '__all__', 'APPLY_LAST'} or key in values:
                break
            try:
                values[key] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                break
        else:
            if values.get('__all__') == ['apply'] and 'TARGET_PACKAGES' in values:
                old_targets, old_revision = patch_metadata(stage / path)
                targets, revision = patch_metadata(shipped[replacement])
                apply_last = False
                for node in ast.parse(shipped[replacement].read_text()).body:
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'APPLY_LAST' for t in node.targets):
                        apply_last = ast.literal_eval(node.value)
                if old_targets == targets and old_revision <= revision and values.get('APPLY_LAST', False) == apply_last:
                    yield path


# audit: purpose=runtime.install; effects=filesystem,process,state,terminal; role=shared-helper
def update_bundled(config_dir: Path, source: Path, kinds: set[str], *, keep_backup: bool = False) -> dict:
    """Stage and validate updates; retain rollback copies only when requested."""
    if kinds - set(KINDS):
        raise ValueError('unknown bundled component')
    if not kinds:
        return {'updated': 0, 'retired': 0, 'backup': None}
    config_dir, source = config_dir.resolve(), source.resolve()
    if source == config_dir or source.is_relative_to(config_dir) or config_dir.is_relative_to(source):
        raise ValueError('bundled source and destination must be separate directories')
    # Reject directory links before traversing or copying them.
    for root in (config_dir, source):
        for kind in KINDS:
            directory = root / kind
            if directory.is_symlink():
                raise ValueError(f'bundled component is a symlink: {directory}')
        _files(root, KINDS)
    receipt = config_dir / 'state/bundled-files.json'
    for path in (config_dir / 'state', receipt, config_dir / 'backups'):
        if path.is_symlink():
            raise ValueError(f'bundled update path is a symlink: {path}')
    with _installation_lock(config_dir), tempfile.TemporaryDirectory(prefix='.bundled-', dir=config_dir) as work:
        stage = Path(work) / 'config'
        stage.mkdir()
        for name in ('config.yaml', 'models.yaml', '.env'):
            path = config_dir / name
            if path.is_file():
                shutil.copy2(path, stage / name)
        original_files = _files(config_dir, KINDS)
        original_bytes = {path: file.read_bytes() for path, file in original_files.items()}
        for relative, path in original_files.items():
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        previous = read_json_object(receipt)
        owned = previous.get('files', {})
        if not isinstance(owned, dict) or (receipt.exists() and not previous):
            raise ValueError(f'invalid bundled receipt: {receipt}')
        for relative in owned:
            _plugin_path(config_dir, Path(relative))
        shipped = _files(source, kinds)
        for relative, path in shipped.items():
            if relative.parts[0] == 'models' and relative.suffix in {'.yaml', '.yml'}:
                continue
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        if 'models' in kinds:
            _merge_models(stage, source, shipped, config_dir)
        retired = set()
        for relative, digest in owned.items():
            path = Path(relative)
            # Preserve removed backends/bundles, and all additional models.
            if path.parts[0] not in kinds - {'models'} or path in shipped:
                continue
            if not (source / path.parent).is_dir():
                continue
            old = stage / path
            if old.is_file() and hashlib.sha256(old.read_bytes()).hexdigest() == digest:
                retired.add(path)
        if 'monkey_patches' in kinds:
            retired.update(_obsolete_delegates(stage, shipped))
        for path in retired:
            (stage / path).unlink()
        _validate_bundle(stage, dict(os.environ))
        prepared = _files(stage, kinds)
        changes = {path: file for path, file in prepared.items()
                   if not (config_dir / path).exists() or file.read_bytes() != (config_dir / path).read_bytes()}
        for relative in changes.keys() | retired:
            destination = _plugin_path(config_dir, relative)
            current = destination.read_bytes() if destination.exists() else None
            if current != original_bytes.get(relative):
                raise ValueError(f'configuration changed during update: {relative}; retry')
            cache = destination.parent / '__pycache__'
            if destination.suffix == '.py' and (cache.is_symlink() or cache.is_junction()):
                raise ValueError(f'bytecode cache is a symlink: {cache}')
        backup = None
        originals = {}
        if changes or retired:
            backup_root = config_dir / 'backups' if keep_backup else Path(work) / 'originals'
            backup_root.mkdir(exist_ok=True)
            backup = Path(tempfile.mkdtemp(prefix='bundled-', dir=backup_root))
            for relative in changes.keys() | retired:
                path = _plugin_path(config_dir, relative)
                if path.is_file():
                    saved = backup / relative
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, saved)
                    originals[relative] = saved
            print(f'Bundled updates: {len(changes)} files, {len(retired)} retired' + (f'; backup: {backup}' if keep_backup else ''))
            for relative in sorted(originals):
                print(f'  {"retire" if relative in retired else "replace"}: {relative}')
        published = []
        try:
            for relative in sorted(changes.keys() | retired):
                destination = config_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if relative in retired:
                    destination.unlink()
                else:
                    os.replace(changes[relative], destination)
                published.append(relative)
                if destination.suffix == '.py':
                    # Timestamp/size-based bytecode can otherwise survive a same-size update.
                    for cached in (destination.parent / '__pycache__').glob(destination.stem + '.*.pyc'):
                        cached.unlink()
            files = {path: digest for path, digest in owned.items() if Path(path) not in retired}
            files.update({path.as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                          for path, file in shipped.items()})
            receipt.parent.mkdir(parents=True, exist_ok=True)
            _write_json(receipt, {'files': files})
        except BaseException:
            for relative in reversed(published):
                if relative in originals:
                    shutil.copy2(originals[relative], config_dir / relative)
                else:
                    (config_dir / relative).unlink(missing_ok=True)
            raise
        return {'updated': len(changes), 'retired': len(retired), 'backup': str(backup) if backup and keep_backup else None}
