from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from .checkpoint_manifest import write_checkpoint_manifest


class DownloadError(RuntimeError):
    pass


class Downloader:
    def __init__(self, root: Path, cache_root: Path, token: str) -> None:
        self.root = root
        self.cache_root = cache_root
        self.token = token

    def _recorded_cache_path(self, downloaded_path: str) -> str:
        path = Path(downloaded_path)
        parts = path.parts
        if "snapshots" in parts:
            snapshot_index = parts.index("snapshots")
            repo_path = Path(*parts[:snapshot_index])
            return str(repo_path.relative_to(self.cache_root))
        return str(path.relative_to(self.cache_root))

    def _repo_cache_path_for_snapshot(self, snapshot_path: Path) -> Path:
        parts = snapshot_path.parts
        if "snapshots" not in parts:
            raise DownloadError(
                f"download did not return a Hugging Face snapshot path: {snapshot_path}"
            )
        snapshot_index = parts.index("snapshots")
        repo_path = Path(*parts[:snapshot_index])
        repo_path.relative_to(self.cache_root)
        return repo_path

    def _verified_snapshot_repo_path(self, snapshot_path: str) -> Path:
        snapshot = Path(snapshot_path)
        repo_path = self._repo_cache_path_for_snapshot(snapshot)
        if not snapshot.is_dir():
            raise DownloadError(f"downloaded snapshot path is missing: {snapshot}")
        if not repo_path.is_dir():
            raise DownloadError(f"Hugging Face repo cache is missing: {repo_path}")
        incomplete = next(repo_path.rglob("*.incomplete"), None)
        if incomplete is not None:
            raise DownloadError(f"Hugging Face download is incomplete: {incomplete}")
        return repo_path

    def _write_checkpoint_manifest(
        self,
        *,
        model: str,
        snapshot_path: str,
    ) -> None:
        repo_path = self._verified_snapshot_repo_path(snapshot_path)
        snapshot = Path(snapshot_path).resolve()
        write_checkpoint_manifest(
            repo_path,
            model=model,
            snapshot_path=snapshot,
        )

    def download(self, record: dict[str, Any]) -> dict[str, Any]:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        token = self.token or None
        details: dict[str, Any] = {"cache_paths": []}
        try:
            if record.get("quant_variant"):
                repo_id = record["source_model"]
                quant = record["quant_variant"].lower()
                api = HfApi(token=token)
                files = api.list_repo_files(repo_id=repo_id)
                matches = [name for name in files if name.lower().endswith(".gguf") and quant in name.lower()]
                if not matches:
                    raise DownloadError(
                        f"No GGUF file matching quant variant {record['quant_variant']} found in {repo_id}"
                    )
                filename = sorted(
                    matches,
                    key=lambda name: (0 if quant in Path(name).name.lower() else 1, len(name), name),
                )[0]
                model_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    cache_dir=str(self.cache_root),
                    token=token,
                )
                details["cache_paths"].append(self._recorded_cache_path(model_path))
                details["selected_file"] = filename
                self._write_checkpoint_manifest(
                    model=repo_id,
                    snapshot_path=str(Path(model_path).parent),
                )
                tokenizer = (record.get("args") or {}).get("tokenizer")
                if tokenizer:
                    tokenizer_path = snapshot_download(
                        repo_id=tokenizer,
                        cache_dir=str(self.cache_root),
                        token=token,
                    )
                    details["cache_paths"].append(self._recorded_cache_path(tokenizer_path))
            else:
                snapshot_path = snapshot_download(
                    repo_id=record["load_target"],
                    cache_dir=str(self.cache_root),
                    token=token,
                )
                details["cache_paths"].append(self._recorded_cache_path(snapshot_path))
                self._write_checkpoint_manifest(
                    model=record["load_target"],
                    snapshot_path=snapshot_path,
                )
        except Exception as exc:  # noqa: BLE001
            raise DownloadError(str(exc)) from exc
        merged = dict(record)
        merged["cache_paths"] = details.get("cache_paths", [])
        if details.get("selected_file"):
            merged["selected_file"] = details["selected_file"]
        return merged

    def purge(self, record: dict[str, Any]) -> list[str]:
        removed: list[str] = []
        seen: set[Path] = set()
        for rel_path in record.get("cache_paths", []):
            target = self.cache_root / rel_path
            if target in seen:
                continue
            seen.add(target)
            if target.is_dir():
                shutil.rmtree(target)
                removed.append(rel_path)
            elif target.exists():
                target.unlink()
                removed.append(rel_path)
        return removed
