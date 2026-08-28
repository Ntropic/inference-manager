from pathlib import Path

from llm_control.cache import cache_summary
from llm_control.checkpoint_manifest import write_checkpoint_manifest


def test_cache_complete_requires_verified_checkpoint(tmp_path: Path) -> None:
    cache_root = tmp_path / "models"
    repo = cache_root / "models--org--model"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    weight = snapshot / "model.safetensors"
    weight.write_bytes(b"weights")
    record = {"load_target": "org/model"}

    assert not cache_summary(cache_root, record)["complete"]
    write_checkpoint_manifest(repo, model="org/model", snapshot_path=snapshot)
    complete = cache_summary(cache_root, record)
    assert complete["complete"]
    assert complete["bytes"] == len(b"weights")
    weight.write_bytes(b"changed-size")
    assert not cache_summary(cache_root, record)["complete"]


def test_existing_local_model_does_not_require_managed_manifest(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")

    cache = cache_summary(tmp_path / "cache", {"load_target": str(model)})

    assert cache["complete"] is True
    assert cache["managed"] is False
