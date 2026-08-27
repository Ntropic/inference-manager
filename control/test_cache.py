from pathlib import Path

from control.cache import cache_summary
from control.checkpoint_manifest import write_checkpoint_manifest


def test_cache_complete_requires_verified_checkpoint(tmp_path: Path) -> None:
    cache_root = tmp_path / "models"
    repo = cache_root / "models--org--model"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    weight = snapshot / "model.safetensors"
    weight.write_bytes(b"weights")
    record = {"load_target": "org/model", "cache_paths": [repo.name]}

    assert not cache_summary(cache_root, record)["complete"]
    write_checkpoint_manifest(repo, model="org/model", snapshot_path=snapshot)
    assert cache_summary(cache_root, record)["complete"]
    weight.write_bytes(b"changed-size")
    assert not cache_summary(cache_root, record)["complete"]
