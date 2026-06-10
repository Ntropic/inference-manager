from __future__ import annotations

from control.downloader import Downloader


def test_recorded_cache_path_promotes_snapshot_to_repo_dir(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    snapshot = (
        cache_root
        / "hub"
        / "models--org--model"
        / "snapshots"
        / "abc"
        / "config.json"
    )
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}", encoding="utf-8")

    downloader = Downloader(tmp_path, cache_root, "")

    assert downloader._recorded_cache_path(str(snapshot)) == "hub/models--org--model"


def test_purge_removes_repo_cache_directory(tmp_path) -> None:
    cache_root = tmp_path / "hf-cache"
    repo = cache_root / "hub" / "models--org--model"
    blob = repo / "blobs" / "weight"
    snapshot = repo / "snapshots" / "abc" / "weight"
    blob.parent.mkdir(parents=True)
    snapshot.parent.mkdir(parents=True)
    blob.write_text("large", encoding="utf-8")
    snapshot.symlink_to(blob)

    downloader = Downloader(tmp_path, cache_root, "")
    removed = downloader.purge({"cache_paths": ["hub/models--org--model"]})

    assert removed == ["hub/models--org--model"]
    assert not repo.exists()
