"""Content fingerprints, cached by file identity/size/mtime/ctime.

Runtime dependency metadata is hashed instead of recursively walking installed
packages on every request. Manual edits inside site-packages that leave RECORD
and other package metadata unchanged require reinstalling or resetting profiles;
configured native source trees, plugin code, and selected executables are hashed.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

from .contracts import ConfigurationIdentity, mutable_copy
from .gpu import hardware_identity
from .runtime import _write_json

_IGNORED = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
}
_CODE = {
    ".py",
    ".so",
    ".dll",
    ".dylib",
    ".pyd",
    ".c",
    ".cpp",
    ".h",
    ".cu",
    ".cuh",
    ".toml",
    ".lock",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".js",
    ".css",
    ".html",
    ".sh",
    ".exe",
    ".patch",
}
_INCIDENTAL_ENV = {
    "PWD",
    "OLDPWD",
    "SHLVL",
    "_",
    "TERM",
    "COLORTERM",
    "LS_COLORS",
    "INFERENCE_MANAGER_STATUS_FILE",
    "INFERENCE_MANAGER_STATE_FILE",
    "INFERENCE_MANAGER_LOG_DIR",
    "INFERENCE_MANAGER_PUBLIC_API_KEY",
    "INFERENCE_MANAGER_BACKEND_API_KEY",
    "INFERENCE_MANAGER_LAUNCH_KEY",
    "INFERENCE_MANAGER_LAUNCH_ID",
    "INFERENCE_MANAGER_INSTANCE_ID",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
}


# audit: purpose=identity.hash; effects=pure; role=shared-helper
def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


# audit: purpose=identity.hash; effects=filesystem; role=internal
def _windows_change_time(path):
    """Python's Windows st_ctime is creation time, not NTFS change time."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class BasicInfo(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_longlong),
            ("LastAccessTime", ctypes.c_longlong),
            ("LastWriteTime", ctypes.c_longlong),
            ("ChangeTime", ctypes.c_longlong),
            ("FileAttributes", wintypes.DWORD),
        ]

    query = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    query.restype = wintypes.BOOL
    info = BasicInfo()
    with path.open("rb") as stream:
        handle = msvcrt.get_osfhandle(stream.fileno())
        if not query(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError()
    return info.ChangeTime


# audit: purpose=identity.hash; effects=filesystem; role=internal
def _stamp(info, path):
    changed = _windows_change_time(path) if os.name == "nt" else info.st_ctime_ns
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, changed]


# audit: purpose=identity.hash; effects=pure; role=internal
def _code_file(path):
    return path.suffix in _CODE or ".so." in path.name or path.name == "Makefile"


# audit: purpose=errors.handle; effects=pure; role=callback
def _raise_walk_error(error):
    raise error


class IdentityStore:
    # audit: purpose=state.read,identity.hash; effects=filesystem,state; role=internal
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            value = {}
        self.files = value if isinstance(value, dict) else {}
        self.dirty = False

    # audit: purpose=identity.hash; effects=filesystem,state; role=shared-helper
    def file(self, path):
        with self.lock:
            path = Path(path).resolve()
            try:
                info = path.stat()
            except FileNotFoundError:
                return digest({"missing": str(path)})
            if not path.is_file():
                raise ValueError(f"fingerprint requires a regular file: {path}")
            stamp = _stamp(info, path)
            previous = self.files.get(str(path))
            if (
                isinstance(previous, dict)
                and previous.get("stamp") == stamp
                and isinstance(previous.get("digest"), str)
                and len(previous["digest"]) == 64
                and all(
                    character in "0123456789abcdef" for character in previous["digest"]
                )
            ):
                return previous["digest"]
            with path.open("rb") as stream:
                result = hashlib.file_digest(stream, "sha256").hexdigest()
            if stamp != _stamp(path.stat(), path):
                raise ValueError(f"file changed while fingerprinting: {path}")
            self.files[str(path)] = {"stamp": stamp, "digest": result}
            self.dirty = True
            return result

    # audit: purpose=identity.hash; effects=filesystem,state; role=shared-helper
    def tree(self, root, *, code=False, exclude=()):
        root = Path(root).resolve()
        if not root.is_dir():
            return self.file(root)
        files, visited = [], set()
        for directory, folders, names in os.walk(
            root, followlinks=True, onerror=_raise_walk_error
        ):
            directory = Path(directory)
            target = directory.resolve()
            if directory.is_symlink():
                files.append((directory.relative_to(root).as_posix(), str(target)))
            if target in visited:
                folders[:] = []
                continue
            visited.add(target)
            # Plugin exclusions refer to native top-level data directories. A
            # custom node's nested models/ or web/ can contain executable code.
            folders[:] = sorted(
                set(folders) - _IGNORED - (set(exclude) if directory == root else set())
            )
            for name in sorted(names):
                path = directory / name
                if path.suffix in {".pyc", ".pyo"} or (code and not _code_file(path)):
                    continue
                files.append((path.relative_to(root).as_posix(), self.file(path)))
        return digest(sorted(files))

    # audit: purpose=identity.hash; effects=filesystem,state; role=internal
    def _runtime(self, root):
        root = Path(root)
        metadata = set(root.glob("*.json")) | set(root.glob("pyvenv.cfg"))
        for packages in [
            *root.glob("lib/python*/site-packages"),
            root / "Lib/site-packages",
        ]:
            for pattern in (
                "*.dist-info/RECORD",
                "*.dist-info/METADATA",
                "*.dist-info/WHEEL",
                "*.dist-info/direct_url.json",
                "*.dist-info/entry_points.txt",
                "*.egg-info/PKG-INFO",
                "*.egg-info/SOURCES.txt",
                "*.pth",
            ):
                metadata.update(packages.glob(pattern))
        return [
            ("runtime", str(root)),
            *(
                (str(path.relative_to(root)), self.file(path))
                for path in sorted(metadata)
            ),
        ]

    # audit: purpose=identity.hash; effects=filesystem,state,unknown; role=shared-helper
    def resolve(self, configuration, plugin, prepared, hardware):
        with self.lock:
            config = mutable_copy(configuration)
            config["environment"] = {
                key: value
                for key, value in config.get("environment", {}).items()
                if key not in _INCIDENTAL_ENV
                and not key.startswith(("CODEX_", "VSCODE_", "PYTEST_", "SSH_"))
                and not (key.startswith("INFERENCE_MANAGER_") and key.endswith("_PORT"))
            }
            for key in ("pid", "port", "launch_id", "instance_id"):
                config.pop(key, None)
            checkpoints = []
            if (target := configuration.get("load_target")) and getattr(
                plugin, "MODEL_REQUIRED", True
            ):
                checkpoints.append(self.tree(target))
            for name, target in sorted(
                (
                    configuration.get("artifacts", {}).get("resolved_dependencies")
                    or {}
                ).items()
            ):
                checkpoints.append(digest((name, self.tree(target))))
            paths = configuration.get("paths", {})
            installation = []
            if source := paths.get("source"):
                installation.append(
                    (
                        "source",
                        self.tree(
                            source,
                            code=True,
                            exclude=getattr(plugin, "IDENTITY_EXCLUDE_DIRS", ()),
                        ),
                    )
                )
            if runtime := paths.get("runtime"):
                installation.extend(self._runtime(runtime))
            if module := getattr(plugin, "__file__", None):
                module = Path(module)
                installation.append(
                    (
                        "plugin",
                        self.tree(module.parent, code=True)
                        if module.name == "__init__.py"
                        else self.file(module),
                    )
                )
            else:
                installation.append(
                    ("plugin", getattr(plugin, "_SOURCE_DIGEST", "unknown"))
                )
            if hook := getattr(plugin, "identity_files", None):
                extra_paths = sorted(
                    {Path(path).resolve() for path in hook(configuration)}
                )
                installation.extend(
                    (
                        str(path),
                        self.tree(
                            path,
                            code=True,
                            exclude=getattr(plugin, "IDENTITY_EXCLUDE_DIRS", ()),
                        ),
                    )
                    for path in extra_paths
                    if not source or path != Path(source).resolve()
                )
            identity = ConfigurationIdentity(
                digest(config),
                tuple(checkpoints),
                digest(installation),
                tuple(digest(item) for item in hardware_identity(hardware)),
                digest(prepared.get("_plugin_launch_fingerprint")),
            )
            if self.dirty:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                _write_json(self.path, self.files)
                self.dirty = False
            return identity
