from __future__ import annotations

import json

import pytest

from .checkpoint_manifest import (
    IncompleteCheckpoint,
    checkpoint_inventory,
    verify_checkpoint_manifest,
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

    manifest = write_checkpoint_manifest(tmp_path, model="org/model", snapshot_path=snapshot)
    assert verify_checkpoint_manifest(manifest) == (True, snapshot.resolve())

    (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"changed")
    assert verify_checkpoint_manifest(manifest) == (False, snapshot.resolve())


def test_shard_names_detect_missing_files_without_an_index(tmp_path) -> None:
    (tmp_path / "model-00001-of-00003.safetensors").write_bytes(b"one")

    with pytest.raises(IncompleteCheckpoint, match="00002.*00003"):
        checkpoint_inventory(tmp_path)
