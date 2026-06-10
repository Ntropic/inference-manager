from __future__ import annotations

from pathlib import Path
from typing import Any


def repo_dir_for_record(cache_root: Path, record: dict[str, Any]) -> Path:
    return cache_root / "hub" / f"models--{record['load_target'].replace('/', '--')}"


def cache_summary(cache_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    repo_dir = repo_dir_for_record(cache_root, record)
    incomplete = 0
    incomplete_bytes = 0
    if repo_dir.exists():
        for path in repo_dir.rglob("*.incomplete"):
            incomplete += 1
            try:
                incomplete_bytes += path.stat().st_size
            except OSError:
                pass
    return {
        "path": str(repo_dir),
        "exists": repo_dir.exists(),
        "complete": repo_dir.exists() and incomplete == 0,
        "bytes": snapshot_size(repo_dir) if repo_dir.exists() else 0,
        "incomplete_files": incomplete,
        "incomplete_bytes": incomplete_bytes,
    }


def snapshot_cache_path(cache_root: Path, record: dict[str, Any]) -> str | None:
    repo_dir = repo_dir_for_record(cache_root, record)
    snapshot = active_snapshot_path(repo_dir)
    if snapshot is None:
        return None
    try:
        return str(snapshot.relative_to(cache_root))
    except ValueError:
        return str(snapshot)


def snapshot_size(repo_dir: Path) -> int:
    snapshot = active_snapshot_path(repo_dir)
    if snapshot is not None:
        total = unique_file_size(snapshot)
        if total:
            return total
    return unique_file_size(repo_dir / "blobs")


def active_snapshot_path(repo_dir: Path) -> Path | None:
    refs_main = repo_dir / "refs" / "main"
    if not refs_main.exists():
        return None
    try:
        snapshot = repo_dir / "snapshots" / refs_main.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if snapshot.exists():
        return snapshot
    return None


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
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += stat.st_size
    return total
