"""Package the single shipped configuration tree as installation data."""

from collections import defaultdict
from pathlib import Path

from setuptools import setup

source = Path(".inference-manager")
destination = Path("share/inference-manager/defaults")
assets = defaultdict(list)
local_directories = {
    "backups", "state", "cache", "hf-cache", "runtimes", "sources", "secrets",
    "build", "dist", "benchmark-results", "results", "profiles", "run",
    "__pycache__",
}
local_suffixes = {
    ".pyc", ".pyo", ".log", ".bak", ".tmp", ".key", ".pem", ".token", ".secret",
    ".bin", ".gguf", ".safetensors",
}
for path in sorted(source.rglob("*")):
    relative = path.relative_to(source)
    if (
        not path.is_file() or path.is_symlink()
        or any(part in local_directories for part in relative.parts[:-1])
        or path.suffix in local_suffixes
        or (relative != Path(".env.example") and any(part.startswith(".") for part in relative.parts))
    ):
        continue
    assets[(destination / relative.parent).as_posix()].append(path.as_posix())

setup(data_files=[
    ("share/inference-manager", ["pyproject.toml"]),
    ("share/inference-manager/systemd", ["systemd/inference-manager.service"]),
    ("share/inference-manager/completions", ["completions/inference-manager.bash"]),
    *assets.items(),
])
