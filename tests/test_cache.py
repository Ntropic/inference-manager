from pathlib import Path

from inference_manager.cache import (
    cache_summary,
    is_local_model,
    managed_load_target,
    model_cache_summary,
)
from inference_manager.checkpoint_manifest import write_checkpoint_manifest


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
    assert managed_load_target(cache_root, record) == str(snapshot)
    weight.write_bytes(b"changed-size")
    assert not cache_summary(cache_root, record)["complete"]


def test_existing_local_model_does_not_require_managed_manifest(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")

    cache = cache_summary(tmp_path / "cache", {"load_target": str(model)})

    assert cache["complete"] is True
    assert cache["managed"] is False


def test_resolved_huggingface_snapshot_remains_managed(tmp_path: Path) -> None:
    cache_root = tmp_path / "models"
    repo = cache_root / "models--org--model"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"weights")
    write_checkpoint_manifest(repo, model="org/model", snapshot_path=snapshot)
    record = {
        "source_model": "org/model",
        "load_target": str(snapshot),
        "_managed_artifact": True,
    }

    assert is_local_model(record) is False
    assert cache_summary(cache_root, record)["complete"] is True
    assert cache_summary(cache_root, record)["managed"] is True


def test_model_cache_summary_includes_dependencies(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    model = tmp_path / "model.safetensors"
    model.write_bytes(b"model")
    record = {
        "load_target": str(model),
        "dependencies": {
            "draft": {"source_model": "org/draft", "load_target": "org/draft"}
        },
    }

    missing = model_cache_summary(cache_root, record)
    assert missing["exists"] is False
    assert missing["complete"] is False
    assert missing["artifacts"]["model"]["complete"] is True
    assert missing["artifacts"]["dependencies"]["draft"]["complete"] is False

    repo = cache_root / "models--org--draft"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"draft")
    write_checkpoint_manifest(repo, model="org/draft", snapshot_path=snapshot)

    complete = model_cache_summary(cache_root, record)
    download = model_cache_summary(cache_root, record, managed_only=True)
    assert complete["complete"] is True
    assert complete["bytes"] == len(b"model") + len(b"draft")
    assert download["complete"] is True
    assert download["bytes"] == len(b"draft")


def test_model_less_service_has_no_cache_walk(tmp_path: Path, monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("services must not inspect model cache or checkout files")

    monkeypatch.setattr(Path, "rglob", unexpected)
    monkeypatch.setattr("inference_manager.cache.read_checkpoint_manifest", unexpected)
    monkeypatch.setattr("inference_manager.cache.unique_file_size", unexpected)
    for target in ("", str(tmp_path / "ComfyUI")):
        record = {"load_target": target, "_model_less": True}
        summary = model_cache_summary(tmp_path / "cache", record)
        assert summary["path"] == ""
        assert summary["complete"] is True
        assert summary["managed"] is False
        assert summary["bytes"] == 0
        assert managed_load_target(tmp_path / "cache", record) == target
        assert not is_local_model(record)


def test_model_less_service_keeps_explicit_dependency_cache(tmp_path: Path) -> None:
    record = {
        "load_target": "",
        "_model_less": True,
        "dependencies": {"weights": {"load_target": "org/weights"}},
    }
    summary = model_cache_summary(tmp_path / "cache", record)
    assert summary["complete"] is False
    assert summary["artifacts"]["model"]["bytes"] == 0
    assert summary["artifacts"]["dependencies"]["weights"]["managed"] is True
