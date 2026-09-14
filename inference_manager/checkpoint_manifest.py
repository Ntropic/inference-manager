from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any


MANIFEST_NAME = "hf_checkpoint_manifest.json"
MANIFEST_SCHEMA = 1
SHARD_NAME = re.compile(r"^(.*)-(\d+)-of-(\d+)\.(safetensors|bin)$")


class IncompleteCheckpoint(ValueError):
    pass


# audit: purpose=model.resolve; effects=filesystem; role=shared-helper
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
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))[
                "weight_map"
            ]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise IncompleteCheckpoint(
                f"invalid checkpoint index: {index_path.name}"
            ) from error
        if not isinstance(weight_map, dict) or not weight_map:
            raise IncompleteCheckpoint(f"empty checkpoint index: {index_path.name}")
        files.update(root / str(name) for name in weight_map.values())

    files.update(root.glob("*.safetensors"))
    files.update(root.rglob("*.gguf"))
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


# audit: purpose=model.resolve; effects=filesystem; role=shared-helper
def checkpoint_inventory(
    root: Path, allowed_root: Path | None = None
) -> list[dict[str, int | str]]:
    root = root.resolve()
    files = checkpoint_files(root)
    if allowed_root is not None:
        allowed_root = allowed_root.resolve()
        escaped = [
            path.name
            for path in files
            if not path.resolve().is_relative_to(allowed_root)
        ]
        if escaped:
            raise IncompleteCheckpoint(
                "checkpoint file(s) escape cache: " + ", ".join(escaped)
            )
    return [
        {"path": str(path.relative_to(root)), "size": path.stat().st_size}
        for path in files
    ]


# audit: purpose=state.write,model.resolve; effects=filesystem; role=shared-helper
def write_checkpoint_manifest(
    root: Path,
    *,
    model: str,
    snapshot_path: Path,
    selected_file: str | None = None,
) -> Path:
    root = root.resolve()
    snapshot_path = snapshot_path.resolve()
    try:
        relative_snapshot = snapshot_path.relative_to(root)
    except ValueError as exc:
        raise IncompleteCheckpoint(
            "checkpoint snapshot is outside its cache directory"
        ) from exc
    payload: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "kind": "checkpoint",
        "model": model,
        "snapshot_path": str(relative_snapshot),
        "files": checkpoint_inventory(snapshot_path, root),
    }
    if selected_file is not None:
        selected_path = Path(selected_file)
        if selected_path.is_absolute() or ".." in selected_path.parts:
            raise IncompleteCheckpoint(
                "selected checkpoint file must be relative to its snapshot"
            )
        if not (snapshot_path / selected_path).is_file():
            raise IncompleteCheckpoint(
                f"selected checkpoint file is missing: {selected_file}"
            )
        payload["selected_file"] = str(selected_path)
    path = root / MANIFEST_NAME
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


# audit: purpose=state.read,model.resolve; effects=filesystem; role=shared-helper
def read_checkpoint_manifest(path: Path) -> tuple[dict[str, Any] | None, Path | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        relative_snapshot = Path(payload["snapshot_path"])
        expected = payload["files"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None, None
    root = path.parent.resolve()
    if relative_snapshot.is_absolute() or ".." in relative_snapshot.parts:
        return None, None
    snapshot = (root / relative_snapshot).resolve()
    if not snapshot.is_relative_to(root):
        return None, None
    if (
        payload.get("schema") != MANIFEST_SCHEMA
        or payload.get("kind") != "checkpoint"
        or not isinstance(expected, list)
    ):
        return None, snapshot
    try:
        actual = checkpoint_inventory(snapshot, root)
    except IncompleteCheckpoint:
        return None, snapshot
    if actual != expected:
        return None, snapshot
    selected_file = payload.get("selected_file")
    if selected_file is not None:
        if not isinstance(selected_file, str):
            return None, snapshot
        selected_path = Path(selected_file)
        selected = (snapshot / selected_path).resolve()
        if (
            selected_path.is_absolute()
            or ".." in selected_path.parts
            or not selected.is_relative_to(root)
            or not selected.is_file()
            or selected_file not in {item.get("path") for item in actual}
        ):
            return None, snapshot
    return payload, snapshot


# audit: purpose=model.resolve; effects=filesystem; role=shared-helper
def selected_checkpoint_file(path: Path) -> Path | None:
    payload, snapshot = read_checkpoint_manifest(path)
    if payload is None or snapshot is None or not payload.get("selected_file"):
        return None
    return snapshot / payload["selected_file"]
