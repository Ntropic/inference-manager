"""Reclaim unused vLLM offload files before allocating a shared region.

Linux write leases reject files with other open descriptors or mappings:
https://man7.org/linux/man-pages/man2/F_SETLEASE.2const.html
Cleanup runs in a short-lived helper so lease notifications cannot interfere
with the engine's signal handlers. Unsupported leases fail closed.
"""

import errno
import functools
import logging
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

NAME = "stale_offload_shm"
PATCH_VERSION = "4"
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}


# audit: purpose=patch.transform; effects=filesystem; role=internal
def cleanup(engine_id: str, directory: Path = Path("/dev/shm")) -> None:
    import fcntl

    for path in directory.glob("vllm_offload_*.mmap*"):
        owner, _, suffix = path.name.rpartition(".mmap")
        if owner == f"vllm_offload_{engine_id}" or (
            suffix and not (suffix.startswith(".") and suffix[1:].isdigit())
        ):
            continue
        fd = None
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
            info = os.fstat(fd)
            if (info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode)
                    or info.st_nlink != 1 or time.time() - info.st_mtime < 60):
                continue
            fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
            current = path.lstat()
            if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                continue
            if fcntl.fcntl(fd, fcntl.F_GETLEASE) != fcntl.F_WRLCK:
                continue
            path.unlink()
            logging.warning("Removed stale vLLM offload file %s (%d bytes)", path, info.st_size)
        except OSError as exc:
            if exc.errno not in {errno.ENOENT, errno.EAGAIN, errno.EACCES, errno.ELOOP}:
                logging.warning("Leaving offload file %s untouched: %s", path, exc)
        finally:
            if fd is not None:
                os.close(fd)  # Closing also releases any lease.


# audit: purpose=patch.apply; effects=state; role=callback
def apply() -> None:
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    original = SharedOffloadRegion.__init__
    if getattr(original, "_inference_manager_stale_shm", False):
        return

    # audit: purpose=patch.transform; effects=process,unknown; role=callback
    @functools.wraps(original)
    def initialize(self, engine_id, *args, **kwargs):
        subprocess.run([sys.executable, __file__, engine_id], check=True, timeout=30)
        if kwargs.get("num_segments", 1) > 1 and not hasattr(os, "memfd_create"):
            logging.info("Using single-segment vLLM KV offload without os.memfd_create")
            kwargs["num_segments"] = 1
        original(self, engine_id, *args, **kwargs)

    initialize._inference_manager_stale_shm = True
    SharedOffloadRegion.__init__ = initialize


if __name__ == "__main__":
    signal.signal(signal.SIGIO, signal.SIG_IGN)
    cleanup(sys.argv[1])
