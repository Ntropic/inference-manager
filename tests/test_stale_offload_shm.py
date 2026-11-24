import errno
import fcntl
import mmap
import os
from pathlib import Path
from types import SimpleNamespace

from inference_manager.monkey_patches import load_module


PATCH_ROOT = Path(__file__).resolve().parents[1] / ".inference-manager/monkey_patches"
patch = load_module(PATCH_ROOT / "offloading/stale_shm/patch_stale_shm.py", PATCH_ROOT)


def old_file(directory, name):
    path = directory / name
    path.write_bytes(b"x" * 4096)
    os.utime(path, (1, 1))
    return path


def test_cleanup_only_removes_unused_old_offload_files(tmp_path):
    stale = old_file(tmp_path, "vllm_offload_stale.mmap")
    stale_segment = old_file(tmp_path, "vllm_offload_stale.mmap.1")
    active = old_file(tmp_path, "vllm_offload_active.mmap")
    mapped = old_file(tmp_path, "vllm_offload_mapped.mmap")
    current = old_file(tmp_path, "vllm_offload_current.mmap")
    current_segment = old_file(tmp_path, "vllm_offload_current.mmap.1")
    unrelated_suffix = old_file(tmp_path, "vllm_offload_other.mmap.backup")
    unrelated = old_file(tmp_path, "sem.mp-unrelated")
    recent = tmp_path / "vllm_offload_recent.mmap"
    recent.touch()
    symlink = tmp_path / "vllm_offload_symlink.mmap"
    symlink.symlink_to(unrelated)
    with active.open("rb"), mapped.open("r+b") as stream:
        with mmap.mmap(stream.fileno(), 4096):
            stream.close()
            patch.cleanup("current", tmp_path)
            assert not stale.exists() and not stale_segment.exists()
            assert all(path.exists() for path in (
                active, mapped, current, current_segment, unrelated_suffix, unrelated, recent, symlink
            ))
    patch.cleanup("current", tmp_path)
    assert not active.exists() and not mapped.exists()


def test_cleanup_fails_closed_when_leases_are_unavailable(tmp_path, monkeypatch):
    stale = old_file(tmp_path, "vllm_offload_stale.mmap")

    def unsupported(*args):
        raise OSError(errno.EINVAL, "leases unavailable")

    monkeypatch.setattr(fcntl, "fcntl", unsupported)
    patch.cleanup("current", tmp_path)
    assert stale.exists()


def test_cleanup_preserves_foreign_owned_files(tmp_path, monkeypatch):
    stale = old_file(tmp_path, "vllm_offload_stale.mmap")
    monkeypatch.setattr(patch.os, "getuid", lambda: stale.stat().st_uid + 1)
    patch.cleanup("current", tmp_path)
    assert stale.exists()


def test_patch_runs_cleanup_before_allocation_and_is_idempotent(monkeypatch):
    import sys

    calls = []

    class Region:
        def __init__(self, engine_id, **kwargs):
            calls.append((engine_id, kwargs))

    module = SimpleNamespace(SharedOffloadRegion=Region)
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_offload.cpu.shared_offload_region", module)
    monkeypatch.setattr(patch.subprocess, "run", lambda command, **kwargs: calls.append(command))
    patch.apply()
    initialize = Region.__init__
    patch.apply()
    assert Region.__init__ is initialize
    Region(engine_id="current", rank=0)
    assert calls == [[sys.executable, patch.__file__, "current"], ("current", {"rank": 0})]
    monkeypatch.setattr(patch.os, "memfd_create", object(), raising=False)
    Region(engine_id="current", num_segments=32)
    assert calls[-1] == ("current", {"num_segments": 32})
    monkeypatch.delattr(patch.os, "memfd_create")
    Region(engine_id="current", num_segments=32)
    assert calls[-1] == ("current", {"num_segments": 1})
