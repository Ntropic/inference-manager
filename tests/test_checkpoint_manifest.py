from __future__ import annotations

import json

import pytest

from inference_manager.checkpoint_manifest import (
    IncompleteCheckpoint,
    checkpoint_inventory,
    read_checkpoint_manifest,
    write_checkpoint_manifest,
)


def test_indexed_checkpoint_manifest_revalidates_files_and_sizes(tmp_path) -> None:
    snapshot = tmp_path / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"one")
    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"two")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    manifest = write_checkpoint_manifest(
        tmp_path, model="org/model", snapshot_path=snapshot
    )
    assert (
        json.loads(manifest.read_text(encoding="utf-8"))["snapshot_path"]
        == "snapshots/abc"
    )
    payload, resolved = read_checkpoint_manifest(manifest)
    assert payload is not None
    assert resolved == snapshot.resolve()

    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"changed")
    payload, resolved = read_checkpoint_manifest(manifest)
    assert payload is None
    assert resolved == snapshot.resolve()


def test_manifest_rejects_snapshot_escape(tmp_path) -> None:
    manifest = tmp_path / "hf_checkpoint_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "kind": "checkpoint",
                "model": "bad",
                "snapshot_path": "../outside",
                "files": [],
            }
        ),
        encoding="utf-8",
    )

    assert read_checkpoint_manifest(manifest) == (None, None)


def test_manifest_rejects_weight_symlink_escape(tmp_path) -> None:
    repo = tmp_path / "repo"
    snapshot = repo / "snapshots" / "abc"
    outside = tmp_path / "outside.safetensors"
    snapshot.mkdir(parents=True)
    outside.write_bytes(b"weight")
    (snapshot / "model.safetensors").symlink_to(outside)

    with pytest.raises(IncompleteCheckpoint, match="escape cache"):
        write_checkpoint_manifest(repo, model="org/model", snapshot_path=snapshot)


def test_manifest_survives_cache_directory_move(tmp_path) -> None:
    original = tmp_path / "original"
    snapshot = original / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"weights")
    write_checkpoint_manifest(original, model="org/model", snapshot_path=snapshot)
    moved = original.rename(tmp_path / "moved")

    payload, resolved_snapshot = read_checkpoint_manifest(
        moved / "hf_checkpoint_manifest.json"
    )

    assert payload is not None
    assert resolved_snapshot == (moved / "snapshots" / "abc").resolve()


def test_shard_names_detect_missing_files_without_an_index(tmp_path) -> None:
    (tmp_path / "model-00001-of-00003.safetensors").write_bytes(b"one")

    with pytest.raises(IncompleteCheckpoint, match="00002.*00003"):
        checkpoint_inventory(tmp_path)
