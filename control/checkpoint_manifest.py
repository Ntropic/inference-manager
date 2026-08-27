from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


MANIFEST_NAME = "hf_checkpoint_manifest.json"
MANIFEST_SCHEMA = 1
LEGACY_MANIFEST_NAMES = (
    "tokenpruner_hf_download.json",
    "vocabpruner_hf_download.json",
)
SHARD_NAME = re.compile(r"^(.*)-(\d+)-of-(\d+)\.(safetensors|bin)$")


class IncompleteCheckpoint(ValueError):
    pass


def checkpoint_files(root: Path) -> list[Path]:
    root = root.resolve()
    index_paths = [
        path
        for path in (
            root / "model.safetensors.index.json",
            root / "pytorch_model.bin.index.json",
        )
        if path.is_file()
    ]
    files: set[Path] = set()
    for index_path in index_paths:
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise IncompleteCheckpoint(f"invalid checkpoint index: {index_path.name}") from error
        if not isinstance(weight_map, dict) or not weight_map:
            raise IncompleteCheckpoint(f"empty checkpoint index: {index_path.name}")
        files.update(root / str(name) for name in weight_map.values())

    files.update(root.glob("*.safetensors"))
    files.update(root.glob("*.gguf"))
    files.update(root.glob("pytorch_model*.bin"))
    if not files:
        raise IncompleteCheckpoint("no checkpoint weights found")

    for path in tuple(files):
        match = SHARD_NAME.match(path.name)
        if match:
            prefix, _, count, suffix = match.groups()
            files.update(
                root / f"{prefix}-{number:05d}-of-{int(count):05d}.{suffix}"
                for number in range(1, int(count) + 1)
            )

    missing = sorted(path.name for path in files if not path.is_file())
    if missing:
        raise IncompleteCheckpoint("missing checkpoint file(s): " + ", ".join(missing))
    empty = sorted(path.name for path in files if path.stat().st_size == 0)
    if empty:
        raise IncompleteCheckpoint("empty checkpoint file(s): " + ", ".join(empty))
    return sorted(files)


def checkpoint_inventory(root: Path) -> list[dict[str, int | str]]:
    root = root.resolve()
    return [
        {"path": str(path.relative_to(root)), "size": path.stat().st_size}
        for path in checkpoint_files(root)
    ]


def write_checkpoint_manifest(root: Path, *, model: str, snapshot_path: Path) -> Path:
    root = root.resolve()
    snapshot_path = snapshot_path.resolve()
    payload: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "kind": "checkpoint",
        "model": model,
        "snapshot_path": str(snapshot_path),
        "files": checkpoint_inventory(snapshot_path),
    }
    path = root / MANIFEST_NAME
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def verify_checkpoint_manifest(path: Path) -> tuple[bool, Path | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        snapshot = Path(payload["snapshot_path"])
        expected = payload["files"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return False, None
    if payload.get("schema") != MANIFEST_SCHEMA or payload.get("kind") != "checkpoint":
        return False, snapshot
    try:
        actual = checkpoint_inventory(snapshot)
    except IncompleteCheckpoint:
        return False, snapshot
    return actual == expected, snapshot
