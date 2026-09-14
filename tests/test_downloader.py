from __future__ import annotations

import json

import pytest

from inference_manager import downloader
from inference_manager.checkpoint_manifest import MANIFEST_NAME
from inference_manager.downloader import DownloadError, Downloader


def test_download_writes_neutral_verified_checkpoint_manifest(
    tmp_path, monkeypatch
) -> None:
    cache_root = tmp_path / "hf-cache"
    repo = cache_root / "models--org--model"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"weights")

    def fake_snapshot_download(**kwargs):
        assert kwargs["repo_id"] == "org/model"
        assert kwargs["cache_dir"] == str(cache_root)
        return str(snapshot)

    monkeypatch.setattr(downloader, "snapshot_download", fake_snapshot_download)

    Downloader(cache_root, "").download(
        {"load_target": "org/model", "trust_remote_code": False}
    )

    marker_path = repo / MANIFEST_NAME
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker == {
        "files": [{"path": "model.safetensors", "size": 7}],
        "kind": "checkpoint",
        "model": "org/model",
        "schema": 1,
        "snapshot_path": "snapshots/abc",
    }
    assert not (repo / f".{marker_path.name}.tmp").exists()


def test_explicit_empty_token_disables_credential_store(tmp_path, monkeypatch) -> None:
    seen = {}
    cache_root = tmp_path / "hf-cache"
    snapshot = cache_root / "models--org--model" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(
        downloader,
        "snapshot_download",
        lambda **kwargs: seen.update(kwargs) or str(snapshot),
    )

    Downloader(cache_root, False).download({"load_target": "org/model"})

    assert seen["token"] is False


def test_download_does_not_write_manifest_for_incomplete_snapshot(
    tmp_path,
    monkeypatch,
) -> None:
    cache_root = tmp_path / "hf-cache"
    repo = cache_root / "models--org--model"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (repo / "blobs").mkdir()
    (repo / "blobs" / "weight.incomplete").write_text("partial", encoding="utf-8")

    monkeypatch.setattr(downloader, "snapshot_download", lambda **kwargs: str(snapshot))

    with pytest.raises(DownloadError, match="incomplete"):
        Downloader(cache_root, "").download({"load_target": "org/model"})

    assert not (repo / MANIFEST_NAME).exists()


def test_gguf_manifest_records_selected_file(tmp_path, monkeypatch) -> None:
    cache_root = tmp_path / "hf-cache"
    repo = cache_root / "models--org--gguf"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    selected = snapshot / "model-q4.gguf"
    selected.write_bytes(b"weights")

    class Api:
        def __init__(self, **_kwargs):
            pass

        def list_repo_files(self, **_kwargs):
            return [selected.name]

    monkeypatch.setattr(downloader, "HfApi", Api)
    monkeypatch.setattr(downloader, "hf_hub_download", lambda **_kwargs: str(selected))

    result = Downloader(cache_root, "").download(
        {
            "backend": "llama.cpp",
            "load_target": "org/gguf:q4",
            "source_model": "org/gguf",
            "quant_variant": "q4",
            "args": {},
        }
    )

    manifest = json.loads((repo / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["selected_file"] == selected.name
    assert result["load_target"] == str(selected)


def test_purge_removes_repo_cache_directory(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    repo = cache_root / "models--org--model"
    blob = repo / "blobs" / "weight"
    snapshot = repo / "snapshots" / "abc" / "weight"
    blob.parent.mkdir(parents=True)
    snapshot.parent.mkdir(parents=True)
    blob.write_text("large", encoding="utf-8")
    snapshot.symlink_to(blob)

    downloader = Downloader(cache_root, "")
    removed = downloader.purge({"load_target": "org/model"})

    assert removed == ["models--org--model"]
    assert not repo.exists()


def test_purge_accepts_resolved_managed_snapshot(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    snapshot = cache_root / "models--org--model" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)

    removed = Downloader(cache_root, "").purge(
        {
            "source_model": "org/model",
            "load_target": str(snapshot),
            "_managed_artifact": True,
        }
    )

    assert removed == ["models--org--model"]


@pytest.mark.parametrize("load_target", ["/tmp/outside", "../../outside"])
def test_purge_never_uses_caller_supplied_paths(tmp_path, load_target) -> None:
    cache_root = tmp_path / "hf-cache"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("safe", encoding="utf-8")

    Downloader(cache_root, "").purge({"load_target": load_target})

    assert (outside / "keep").exists()


def test_purge_refuses_symlinked_managed_repo(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    cache_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (cache_root / "models--org--model").symlink_to(outside, target_is_directory=True)

    with pytest.raises(DownloadError, match="outside managed cache"):
        Downloader(cache_root, "").purge({"load_target": "org/model"})

    assert outside.exists()


def test_model_less_service_download_and_purge_leave_storage_untouched(
    tmp_path, monkeypatch
) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("services must not contact Hugging Face")

    monkeypatch.setattr(downloader, "snapshot_download", unexpected)
    monkeypatch.setattr(downloader, "HfApi", unexpected)
    cache = tmp_path / "cache"
    worker = Downloader(cache, None)
    record = {"load_target": "", "_model_less": True}
    assert worker.download(record) == record
    assert worker.purge(record) == []
    assert not cache.exists()
