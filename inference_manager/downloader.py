from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from .cache import (
    is_local_model,
    managed_load_target,
    repo_dir_for_record,
    repo_id_for_record,
)
from .checkpoint_manifest import write_checkpoint_manifest


class DownloadError(RuntimeError):
    pass


class Downloader:
    # audit: purpose=model.download; effects=state; role=internal
    def __init__(self, cache_root: Path, token: str | bool | None) -> None:
        self.cache_root = cache_root
        self.token = token

    # audit: purpose=path.resolve; effects=filesystem; role=internal
    def _download_layout(self, downloaded_path: Path) -> tuple[Path, Path]:
        downloaded_path = downloaded_path.absolute()
        parts = downloaded_path.parts
        if "snapshots" not in parts:
            raise DownloadError(
                f"download did not return a Hugging Face snapshot path: {downloaded_path}"
            )
        snapshot_index = parts.index("snapshots")
        if len(parts) <= snapshot_index + 1:
            raise DownloadError(
                f"download returned an incomplete snapshot path: {downloaded_path}"
            )
        repo_path = Path(*parts[:snapshot_index]).resolve()
        snapshot_path = Path(*parts[: snapshot_index + 2]).resolve()
        cache_root = self.cache_root.resolve()
        if not repo_path.is_relative_to(cache_root) or repo_path == cache_root:
            raise DownloadError("Hugging Face download escaped managed cache")
        return repo_path, snapshot_path

    # audit: purpose=path.resolve; effects=filesystem; role=internal
    def _verified_snapshot_paths(self, downloaded_path: str) -> tuple[Path, Path]:
        repo_path, snapshot = self._download_layout(Path(downloaded_path))
        if not snapshot.is_dir():
            raise DownloadError(f"downloaded snapshot path is missing: {snapshot}")
        if not repo_path.is_dir():
            raise DownloadError(f"Hugging Face repo cache is missing: {repo_path}")
        incomplete = next(repo_path.rglob("*.incomplete"), None)
        if incomplete is not None:
            raise DownloadError(f"Hugging Face download is incomplete: {incomplete}")
        return repo_path, snapshot

    # audit: purpose=state.write,model.resolve; effects=filesystem; role=internal
    def _write_checkpoint_manifest(
        self,
        *,
        model: str,
        snapshot_path: str,
        selected_file: str | None = None,
    ) -> None:
        repo_path, snapshot = self._verified_snapshot_paths(snapshot_path)
        write_checkpoint_manifest(
            repo_path,
            model=model,
            snapshot_path=snapshot,
            selected_file=selected_file,
        )

    # audit: purpose=model.download; effects=filesystem,network; role=shared-helper
    def download(self, record: dict[str, Any]) -> dict[str, Any]:
        if record.get("_model_less"):
            return dict(record)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        token = self.token
        if is_local_model(record):
            raise DownloadError(
                "pull only supports Hugging Face model IDs, not local paths"
            )
        try:
            if record.get("quant_variant"):
                repo_id = record["source_model"]
                quant = record["quant_variant"].lower()
                api = HfApi(token=token)
                files = api.list_repo_files(repo_id=repo_id)
                matches = [
                    name
                    for name in files
                    if name.lower().endswith(".gguf") and quant in name.lower()
                ]
                if not matches:
                    raise DownloadError(
                        f"No GGUF file matching quant variant {record['quant_variant']} found in {repo_id}"
                    )
                filename = sorted(
                    matches,
                    key=lambda name: (
                        0 if quant in Path(name).name.lower() else 1,
                        len(name),
                        name,
                    ),
                )[0]
                model_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    cache_dir=str(self.cache_root),
                    token=token,
                )
                self._write_checkpoint_manifest(
                    model=repo_id,
                    snapshot_path=model_path,
                    selected_file=filename,
                )
                tokenizer = (record.get("args") or {}).get("tokenizer")
                if tokenizer:
                    snapshot_download(
                        repo_id=tokenizer,
                        cache_dir=str(self.cache_root),
                        token=token,
                    )
            else:
                snapshot_path = snapshot_download(
                    repo_id=repo_id_for_record(record),
                    cache_dir=str(self.cache_root),
                    token=token,
                )
                self._write_checkpoint_manifest(
                    model=repo_id_for_record(record),
                    snapshot_path=snapshot_path,
                )
        except Exception as exc:  # noqa: BLE001
            raise DownloadError(str(exc)) from exc
        return dict(record, load_target=managed_load_target(self.cache_root, record))

    # audit: purpose=model.download; effects=filesystem; role=shared-helper
    def purge(self, record: dict[str, Any]) -> list[str]:
        if record.get("_model_less") or is_local_model(record):
            return []
        cache_root = self.cache_root.resolve()
        target = repo_dir_for_record(cache_root, record)
        resolved = target.resolve()
        if resolved == cache_root or not resolved.is_relative_to(cache_root):
            raise DownloadError("refusing to purge outside managed cache")
        if not target.exists() and not target.is_symlink():
            return []
        if target.is_symlink():
            raise DownloadError("refusing to purge a symlinked cache directory")
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return [str(target.relative_to(cache_root))]
