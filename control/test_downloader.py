from __future__ import annotations

import json
import sys
import types

import pytest

sys.modules.setdefault(
    "huggingface_hub",
    types.SimpleNamespace(
        HfApi=object,
        hf_hub_download=lambda *args, **kwargs: None,
        snapshot_download=lambda *args, **kwargs: None,
    ),
)

from control import downloader
from control.checkpoint_manifest import MANIFEST_NAME
from control.downloader import DownloadError, Downloader


def test_recorded_cache_path_promotes_snapshot_to_repo_dir(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    snapshot = (
        cache_root
        / "models--org--model"
        / "snapshots"
        / "abc"
        / "config.json"
    )
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}", encoding="utf-8")

    downloader = Downloader(tmp_path, cache_root, "")

    assert downloader._recorded_cache_path(str(snapshot)) == "models--org--model"


def test_download_writes_neutral_verified_checkpoint_manifest(tmp_path, monkeypatch) -> None:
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

    result = Downloader(tmp_path, cache_root, "").download(
        {"load_target": "org/model", "trust_remote_code": False}
    )

    marker_path = repo / MANIFEST_NAME
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert result["cache_paths"] == ["models--org--model"]
    assert marker == {
        "files": [{"path": "model.safetensors", "size": 7}],
        "kind": "checkpoint",
        "model": "org/model",
        "schema": 1,
        "snapshot_path": str(snapshot.resolve()),
    }
    assert not (repo / f".{marker_path.name}.tmp").exists()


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
        Downloader(tmp_path, cache_root, "").download({"load_target": "org/model"})

    assert not (repo / MANIFEST_NAME).exists()


def test_purge_removes_repo_cache_directory(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    repo = cache_root / "models--org--model"
    blob = repo / "blobs" / "weight"
    snapshot = repo / "snapshots" / "abc" / "weight"
    blob.parent.mkdir(parents=True)
    snapshot.parent.mkdir(parents=True)
    blob.write_text("large", encoding="utf-8")
    snapshot.symlink_to(blob)

    downloader = Downloader(tmp_path, cache_root, "")
    removed = downloader.purge({"cache_paths": ["models--org--model"]})

    assert removed == ["models--org--model"]
    assert not repo.exists()
