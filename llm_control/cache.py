from __future__ import annotations

from pathlib import Path
from typing import Any

from .checkpoint_manifest import (
    MANIFEST_NAME,
    read_checkpoint_manifest,
    selected_checkpoint_file,
)


def is_local_model(record: dict[str, Any]) -> bool:
    return not record.get("quant_variant") and Path(record["load_target"]).is_absolute()


def repo_id_for_record(record: dict[str, Any]) -> str:
    return str(record.get("source_model") if record.get("quant_variant") else record["load_target"])


def repo_dir_for_record(cache_root: Path, record: dict[str, Any]) -> Path:
    repo_id = repo_id_for_record(record)
    return cache_root / f"models--{repo_id.replace('/', '--')}"


def managed_load_target(cache_root: Path, record: dict[str, Any]) -> str:
    if is_local_model(record) or not record.get("quant_variant"):
        return record["load_target"]
    selected = selected_checkpoint_file(repo_dir_for_record(cache_root, record) / MANIFEST_NAME)
    return str(selected) if selected is not None else record["load_target"]


def managed_snapshot_target(cache_root: Path, record: dict[str, Any]) -> str:
    """Return a verified local snapshot directory for a managed HF artifact."""
    if is_local_model(record):
        return record["load_target"]
    _manifest, snapshot = read_checkpoint_manifest(
        repo_dir_for_record(cache_root, record) / MANIFEST_NAME
    )
    return str(snapshot) if snapshot is not None else record["load_target"]


def cache_summary(cache_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    local_target = Path(record["load_target"])
    is_local = is_local_model(record)
    repo_dir = local_target if is_local else repo_dir_for_record(cache_root, record)
    incomplete = 0
    incomplete_bytes = 0
    if repo_dir.exists():
        for path in repo_dir.rglob("*.incomplete"):
            incomplete += 1
            try:
                incomplete_bytes += path.stat().st_size
            except OSError:
                pass
    exists = repo_dir.exists()
    manifest_ok = is_local
    manifest = None
    if exists and not is_local:
        manifest, _ = read_checkpoint_manifest(repo_dir / MANIFEST_NAME)
        manifest_ok = manifest is not None
    managed_bytes = (
        sum(int(item["size"]) for item in manifest["files"])
        if manifest is not None
        else unique_file_size(repo_dir / "blobs")
        or unique_file_size(repo_dir / "snapshots")
    )
    return {
        "path": str(repo_dir),
        "managed": not is_local,
        "exists": exists,
        "complete": exists and incomplete == 0 and manifest_ok,
        "bytes": (unique_file_size(repo_dir) if is_local else managed_bytes) if exists else 0,
        "incomplete_files": incomplete,
        "incomplete_bytes": incomplete_bytes,
    }
def unique_file_size(path: Path) -> int:
    if not path.exists():
        return 0
    candidates = [path] if path.is_file() or path.is_symlink() else path.rglob("*")
    seen: set[tuple[int, int]] = set()
    total = 0
    for child in candidates:
        try:
            stat = child.stat()
        except OSError:
            continue
        if not child.is_file() and not child.is_symlink():
            continue
        if child.name.endswith(".incomplete"):
            continue
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += stat.st_size
    return total
