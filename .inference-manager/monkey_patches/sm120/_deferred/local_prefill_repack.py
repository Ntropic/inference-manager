"""Deferred NVFP4 header optimization; upstream provenance is unverified.

No apply() entrypoint. This persists on disk and must not be installed as part
of PR #46329 or as a prerequisite for native FlashInfer FA2 support.
"""
from __future__ import annotations
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from importlib.util import find_spec
from pathlib import Path

_FLASHINFER_PREFILL_BEFORE_SHA256 = "f93cbea96e3a723254c15f5a52d6dd4c13e3892e88eb9b9fed1c0c0048c7d710"
_FLASHINFER_PREFILL_AFTER_SHA256 = "f6d1dd067c56933af6995b44acf6c7e22908a33c0fab2e3fc2cd87025a41d915"
_FLASHINFER_BACKPORT_SHA256 = "7cfb3a77ce2d58a856556b84c8cd3ef9bc5a9be822c8a9cd37a8761c507b2463"
_FLASHINFER_PREFILL = Path("include/flashinfer/attention/prefill.cuh")


# audit: purpose=patch.transform; effects=filesystem,state; role=internal
def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()



# audit: purpose=patch.transform; effects=filesystem,process,state; role=internal
def _install_flashinfer_backport(header: Path | None = None) -> None:
    patch = Path(__file__).with_name("flashinfer_sm120_prefill.patch")
    if _digest(patch) != _FLASHINFER_BACKPORT_SHA256:
        raise RuntimeError(f"unexpected FlashInfer backport: {patch}")
    if header is None:
        package = find_spec("flashinfer")
        if package is None or package.submodule_search_locations is None:
            raise ModuleNotFoundError("flashinfer")
        header = (
            Path(next(iter(package.submodule_search_locations)))
            / "data"
            / _FLASHINFER_PREFILL
        )

    # API and worker processes can arrive here together.
    with header.with_name(f".{header.name}.inference-manager.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = _digest(header)
        if found == _FLASHINFER_PREFILL_AFTER_SHA256:
            return
        if found != _FLASHINFER_PREFILL_BEFORE_SHA256:
            raise RuntimeError(
                "SM120 NVFP4 prefill backport requires FlashInfer header "
                f"{_FLASHINFER_PREFILL_BEFORE_SHA256}, found {found}"
            )
        with tempfile.TemporaryDirectory(dir=header.parent) as directory:
            staged = Path(directory) / _FLASHINFER_PREFILL
            staged.parent.mkdir(parents=True)
            shutil.copy2(header, staged)
            subprocess.run(
                [
                    "patch",
                    "--batch",
                    "--forward",
                    "--strip=1",
                    f"--directory={directory}",
                    f"--input={patch}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            found = _digest(staged)
            if found != _FLASHINFER_PREFILL_AFTER_SHA256:
                raise RuntimeError(
                    f"SM120 NVFP4 prefill backport produced unexpected header {found}"
                )
            os.replace(staged, header)

