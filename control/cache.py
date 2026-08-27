from __future__ import annotations

from pathlib import Path
from typing import Any

from .checkpoint_manifest import MANIFEST_NAME, verify_checkpoint_manifest


def cache_path_candidates(cache_root: Path, rel_path: str) -> list[Path]:
    path = Path(rel_path)
    if path.is_absolute():
        return [path]
    roots = [cache_root, cache_root.parent]
    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        candidate = root / path
        if candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)
    return candidates


def resolve_cache_path(cache_root: Path, rel_path: str) -> Path:
    candidates = cache_path_candidates(cache_root, rel_path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def repo_dir_for_record(cache_root: Path, record: dict[str, Any]) -> Path:
    return cache_root / f"models--{record['load_target'].replace('/', '--')}"


def cache_summary(cache_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    cache_paths = record.get("cache_paths") or []
    local_target = Path(record["load_target"])
    is_local = not cache_paths and local_target.is_absolute()
    paths = (
        [resolve_cache_path(cache_root, rel) for rel in cache_paths]
        if cache_paths
        else [local_target if is_local else repo_dir_for_record(cache_root, record)]
    )
    repo_dir = paths[0] if len(paths) == 1 else repo_dir_for_record(cache_root, record)
    incomplete = 0
    incomplete_bytes = 0
    for path_root in paths:
        if not path_root.exists():
            continue
        for path in path_root.rglob("*.incomplete"):
            incomplete += 1
            try:
                incomplete_bytes += path.stat().st_size
            except OSError:
                pass
    exists = all(path.exists() for path in paths)
    manifest_ok = False
    if exists:
        manifest_root = local_target if is_local else repo_dir_for_record(cache_root, record)
        manifest_ok, _ = verify_checkpoint_manifest(manifest_root / MANIFEST_NAME)
    return {
        "path": str(repo_dir),
        "paths": [str(path) for path in paths],
        "exists": exists,
        "complete": exists and incomplete == 0 and manifest_ok,
        "bytes": sum(
            (unique_file_size(path) if is_local else snapshot_size(path))
            if path.exists()
            else 0
            for path in paths
        ),
        "incomplete_files": incomplete,
        "incomplete_bytes": incomplete_bytes,
    }


def snapshot_cache_path(cache_root: Path, record: dict[str, Any]) -> str | None:
    cache_paths = record.get("cache_paths") or []
    repo_dir = resolve_cache_path(cache_root, cache_paths[0]) if len(cache_paths) == 1 else repo_dir_for_record(cache_root, record)
    snapshot = active_snapshot_path(repo_dir)
    if snapshot is None:
        if len(cache_paths) == 1 and repo_dir.exists():
            try:
                return str(repo_dir.relative_to(cache_root.parent))
            except ValueError:
                return str(repo_dir)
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
        if child.name.endswith(".incomplete"):
            continue
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += stat.st_size
    return total
