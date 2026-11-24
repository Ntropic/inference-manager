"""Build the distributable in a temporary tree, independently of checkout imports."""

from __future__ import annotations

import configparser
import importlib.util
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest


@pytest.mark.skipif(
    importlib.util.find_spec("setuptools") is None, reason="setuptools is not installed"
)
def test_distributions_contain_portable_defaults_plugins_and_manager_metadata(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    for directory in ("inference_manager", ".inference-manager", "systemd", "completions"):
        shutil.copytree(
            root / directory,
            source / directory,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", ".venv*", ".env", ".env.local", "*.log",
                "state", "backups", "cache", "hf-cache", "runtimes", "sources",
            ),
        )
    assert not (root / "THIRD_PARTY_NOTICES.md").exists()
    for name in ("pyproject.toml", "setup.py", "README.md", "LICENSE"):
        shutil.copy2(root / name, source / name)
    defaults = source / ".inference-manager"
    assets = {
        path.relative_to(defaults): path.read_bytes()
        for path in defaults.rglob("*") if path.is_file()
    }
    assert {
        Path(".env.example"), Path("config.yaml"),
        Path("models/vllm/models.yaml"), Path("models/vllm/qwen3_8.yaml"),
        Path("monkey_patches/offloading/stale_shm/patch_stale_shm.py"),
        Path("monkey_patches/sm120/vllm_pr_59791/patch_vllm_pr_59791.py"),
        Path("monkey_patches/sm120/vllm_pr_59791/writer.cu"),
        Path("monkey_patches/sm120/vllm_pr_59791/upstream/LICENSE"),
        Path("monkey_patches/sm120/vllm_pr_59791/upstream/csrc/libtorch_stable/nvfp4_kv_cache_kernels.cu"),
        Path("monkey_patches/qwen/qwen_mtp_shared_weights/patch_qwen_mtp_shared_weights.py"),
        Path("monkey_patches/qwen/qwen_mtp_shared_weights/LICENSE"),
        Path("monkey_patches/qwen/qwen_mtp_shared_weights/ATTRIBUTION.md"),
        Path("monkey_patches/nvfp4/flashinfer_pr_5176/LICENSE"),
        Path("monkey_patches/nvfp4/flashinfer_pr_5176/ATTRIBUTION.md"),
        Path("monkey_patches/tma_descriptor_bit85/LICENSE"),
        Path("monkey_patches/tma_descriptor_bit85/ATTRIBUTION.md"),
        Path("backends/vllm/pyproject.toml"), Path("backends/vllm/uv.lock"),
        Path("backends/vllm/recipes/sm120/pyproject.toml"),
        Path("backends/vllm/recipes/sm120/uv.lock"),
        Path("backends/vllm/recipes/rocm/pyproject.toml"),
        Path("backends/vllm/recipes/rocm/uv.lock"),
        Path("backends/comfyui/native_nodes/inference_manager_bridge.py"),
        Path("backends/comfyui/native_nodes/web/bridge.js"),
    } <= assets.keys()
    excluded = (
        ".env", ".env.local", ".private/secret.json", "state/memory.json",
        "backups/config.yaml", "backends/vllm/cache/private.json",
        "backends/vllm/runtimes/private/pyproject.toml",
        "backends/vllm/__pycache__/private.pyc", "backends/vllm/private.key",
        "server.log", "models.yaml.bak", "weights.safetensors",
    )
    for relative in excluded:
        path = defaults / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"local-only sentinel")
    output = tmp_path / "dist"
    output.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools.build_meta import build_sdist; build_sdist(sys.argv[1])",
            str(output),
        ],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )
    (sdist,) = output.glob("*.tar.gz")
    unpacked = tmp_path / "unpacked"
    with tarfile.open(sdist) as archive:
        archive.extractall(unpacked, filter="data")
    (release_source,) = unpacked.iterdir()
    assert not list(release_source.rglob("THIRD_PARTY_NOTICES.md"))
    # Building the wheel from the published source catches incomplete sdists.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools.build_meta import build_wheel; build_wheel(sys.argv[1])",
            str(output),
        ],
        cwd=release_source,
        check=True,
        capture_output=True,
        text=True,
    )
    (wheel,) = output.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert not any(name.endswith("THIRD_PARTY_NOTICES.md") for name in names)
        data_root = next(name.partition(".data/")[0] + ".data/data/share/inference-manager/defaults/" for name in names if ".data/" in name)
        expected_license = (source / "LICENSE").read_bytes()
        assert (release_source / "LICENSE").read_bytes() == expected_license
        (packaged_license,) = (
            name for name in names if name.endswith(".dist-info/licenses/LICENSE")
        )
        assert archive.read(packaged_license) == expected_license
        for relative, expected in assets.items():
            assert (release_source / ".inference-manager" / relative).read_bytes() == expected, relative
            assert archive.read(data_root + relative.as_posix()) == expected, relative
        for relative in excluded:
            assert not (release_source / ".inference-manager" / relative).exists(), relative
            assert data_root + relative not in names, relative
        assert archive.read("inference_manager/runtime.py") == (source / "inference_manager/runtime.py").read_bytes()
        assert not any(name.startswith(("inference_manager/defaults/", "inference_manager/backends/vllm/", "inference_manager/backends/comfyui/", "inference_manager/backends/llama_cpp/")) for name in names)
        for resource in (
            "pyproject.toml",
            "systemd/inference-manager.service",
            "completions/inference-manager.bash",
        ):
            assert any(
                name.endswith(".data/data/share/inference-manager/" + resource)
                for name in names
            )
        entrypoints = next(
            name for name in names if name.endswith(".dist-info/entry_points.txt")
        )
        parser = configparser.ConfigParser()
        parser.read_string(archive.read(entrypoints).decode())
        assert dict(parser["console_scripts"]) == {
            "inference-manager": "inference_manager.cli.main:main"
        }
        metadata_name = next(
            name for name in names if name.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        assert metadata["Name"] == "inference-manager"
        assert set(metadata.get_all("License-File", [])) == {"LICENSE"}
        assert "GNU GENERAL PUBLIC LICENSE" in metadata["License"]
        assert "Version 3, 29 June 2007" in metadata["License"]
        requirements = metadata.get_all("Requires-Dist", [])
        assert requirements
        assert not any(
            requirement.lower().startswith(("torch", "vllm", "flashinfer", "triton"))
            for requirement in requirements
        )
        assert not any("__pycache__" in name or "/.venv/" in name for name in names)
