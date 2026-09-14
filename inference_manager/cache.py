from __future__ import annotations

from pathlib import Path
from typing import Any

from .checkpoint_manifest import (
    MANIFEST_NAME,
    read_checkpoint_manifest,
    selected_checkpoint_file,
)


# audit: purpose=model.resolve; effects=pure; role=shared-helper
def is_local_model(record: dict[str, Any]) -> bool:
    if record.get("_model_less"):
        return False
    if "_managed_artifact" in record:
        return not bool(record["_managed_artifact"])
    return not record.get("quant_variant") and Path(record["load_target"]).is_absolute()


# audit: purpose=model.resolve; effects=pure; role=shared-helper
def repo_id_for_record(record: dict[str, Any]) -> str:
    return str(record.get("source_model") or record["load_target"])


# audit: purpose=path.resolve; effects=pure; role=shared-helper
def repo_dir_for_record(cache_root: Path, record: dict[str, Any]) -> Path:
    repo_id = repo_id_for_record(record)
    return cache_root / f"models--{repo_id.replace('/', '--')}"


# audit: purpose=model.resolve; effects=filesystem; role=shared-helper
def managed_load_target(cache_root: Path, record: dict[str, Any]) -> str:
    if record.get("_model_less") or is_local_model(record):
        return record["load_target"]
    if not record.get("quant_variant"):
        return managed_snapshot_target(cache_root, record)
    selected = selected_checkpoint_file(
        repo_dir_for_record(cache_root, record) / MANIFEST_NAME
    )
    return str(selected) if selected is not None else record["load_target"]


# audit: purpose=model.resolve; effects=filesystem; role=shared-helper
def managed_snapshot_target(cache_root: Path, record: dict[str, Any]) -> str:
    """Return a verified local snapshot directory for a managed HF artifact."""
    if record.get("_model_less") or is_local_model(record):
        return record["load_target"]
    _manifest, snapshot = read_checkpoint_manifest(
        repo_dir_for_record(cache_root, record) / MANIFEST_NAME
    )
    return str(snapshot) if snapshot is not None else record["load_target"]


# audit: purpose=state.observe; effects=filesystem; role=shared-helper
def cache_summary(cache_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    if record.get("_model_less"):
        return {
            "path": "",
            "managed": False,
            "exists": True,
            "complete": True,
            "bytes": 0,
            "incomplete_files": 0,
            "incomplete_bytes": 0,
        }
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
        "bytes": (unique_file_size(repo_dir) if is_local else managed_bytes)
        if exists
        else 0,
        "incomplete_files": incomplete,
        "incomplete_bytes": incomplete_bytes,
    }


# audit: purpose=state.observe; effects=filesystem; role=shared-helper
def model_cache_summary(
    cache_root: Path,
    record: dict[str, Any],
    *,
    managed_only: bool = False,
) -> dict[str, Any]:
    """Summarize every artifact required by one resolved model selector."""
    main = cache_summary(cache_root, record)
    dependencies = {
        name: cache_summary(cache_root, dependency)
        for name, dependency in (record.get("dependencies") or {}).items()
    }
    artifacts = {"model": main, "dependencies": dependencies}
    selected = [
        summary
        for summary in [main, *dependencies.values()]
        if not managed_only or summary["managed"]
    ]
    unique = {summary["path"]: summary for summary in selected}.values()
    return {
        **main,
        "managed": any(summary["managed"] for summary in selected),
        "exists": all(summary["exists"] for summary in selected),
        "complete": all(summary["complete"] for summary in selected),
        "bytes": sum(int(summary["bytes"]) for summary in unique),
        "incomplete_files": sum(int(summary["incomplete_files"]) for summary in unique),
        "incomplete_bytes": sum(int(summary["incomplete_bytes"]) for summary in unique),
        "artifacts": artifacts,
    }


# audit: purpose=metrics.aggregate; effects=filesystem; role=shared-helper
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
