from __future__ import annotations

import builtins
import hashlib
import sys
from pathlib import Path
from types import ModuleType

import pytest

from llm_control.patches import apply_patches, load_patch_module


CONFIG_DIR = Path(__file__).resolve().parent.parent / ".llm-control"


def test_configured_patch_files_run_in_order(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "bugfixes"
    patch_dir.mkdir()
    for name in ("first", "second"):
        (patch_dir / f"{name}.py").write_text(
            f"import builtins\ndef apply():\n    builtins._patch_order.append('{name}')\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)

    apply_patches(["first", "second"], tmp_path)

    assert builtins._patch_order == ["first", "second"]


def test_all_patch_files_are_validated_before_any_patch_runs(
    tmp_path, monkeypatch
) -> None:
    patch_dir = tmp_path / "bugfixes"
    patch_dir.mkdir()
    (patch_dir / "first.py").write_text(
        "import builtins\ndef apply():\n    builtins._patch_order.append('first')\n",
        encoding="utf-8",
    )
    (patch_dir / "broken.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(builtins, "_patch_order", [], raising=False)

    with pytest.raises(ValueError, match="duplicate vllm patch"):
        apply_patches(["first", "first"], tmp_path)

    with pytest.raises(RuntimeError, match="must define apply"):
        apply_patches(["first", "broken"], tmp_path)

    assert builtins._patch_order == []


def test_managed_sm120_patches_load() -> None:
    for name in (
        "nvfp4_kv_sm120",
        "qwen_mtp_shared_weights",
        "qwen_gdn_mtp_bounds",
        "dflash_quantized_draft",
    ):
        assert callable(load_patch_module(name, CONFIG_DIR).apply)


def test_nvfp4_patch_uses_native_writer_and_pinned_flashinfer() -> None:
    patch = load_patch_module("nvfp4_kv_sm120", CONFIG_DIR)
    source = Path(patch.__file__).read_text(encoding="utf-8")

    assert "flashinfer_sm120_prefill.patch" in source
    assert "disable_split_kv" not in source
    assert "enable_pdl=(False if " not in source
    assert patch._required_kv_cache_layout(True, lambda: "NHD") == "HND"
    assert patch._required_kv_cache_layout(False, lambda: "NHD") == "NHD"


def test_nvfp4_patch_enables_only_explicit_b12x_backend() -> None:
    patch = load_patch_module("nvfp4_kv_sm120", CONFIG_DIR)
    b12x = object()
    kernels = [object()]
    calls = []

    def original(backend, candidates):
        calls.append((backend, candidates))
        return candidates

    assert patch._filter_explicit_b12x_backend(
        "flashinfer_b12x", kernels, b12x, original
    ) == [b12x]
    assert (
        patch._filter_explicit_b12x_backend("cutlass", kernels, b12x, original)
        is kernels
    )
    assert calls == [("cutlass", kernels)]


def test_dflash_patch_uses_quantized_qkv_modules_not_raw_weight_slices() -> None:
    patch = load_patch_module("dflash_quantized_draft", CONFIG_DIR)
    source = Path(patch.__file__).read_text(encoding="utf-8")

    assert "attn.qkv_proj(normed)" in source
    assert "F.linear(" not in source
    assert "packed_modules_mapping" in source


def test_nvfp4_patch_applies_flashinfer_prefill_backport(tmp_path, monkeypatch) -> None:
    patch = load_patch_module("nvfp4_kv_sm120", CONFIG_DIR)
    shipped = Path(patch.__file__).with_name("flashinfer_sm120_prefill.patch")
    assert patch._digest(shipped) == patch._FLASHINFER_BACKPORT_SHA256
    assert "repack_fp4_tile_to_bf16" in shipped.read_text(encoding="utf-8")

    managed = tmp_path / "managed"
    managed.mkdir()
    module = managed / "nvfp4_kv_sm120.py"
    module.touch()
    backport = managed / "flashinfer_sm120_prefill.patch"
    backport.write_text(
        "--- a/include/flashinfer/attention/prefill.cuh\n"
        "+++ b/include/flashinfer/attention/prefill.cuh\n"
        "@@ -1 +1 @@\n-before\n+after\n",
        encoding="utf-8",
    )
    header = tmp_path / "prefill.cuh"
    header.write_text("before\n", encoding="utf-8")
    monkeypatch.setattr(patch, "__file__", str(module))
    monkeypatch.setattr(patch, "_FLASHINFER_BACKPORT_SHA256", patch._digest(backport))
    monkeypatch.setattr(
        patch, "_FLASHINFER_PREFILL_BEFORE_SHA256", patch._digest(header)
    )
    monkeypatch.setattr(
        patch,
        "_FLASHINFER_PREFILL_AFTER_SHA256",
        hashlib.sha256(b"after\n").hexdigest(),
    )

    patch._install_flashinfer_backport(header)
    patch._install_flashinfer_backport(header)

    assert patch._digest(header) == patch._FLASHINFER_PREFILL_AFTER_SHA256


def test_nvfp4_patch_accepts_shipped_runtime(monkeypatch) -> None:
    patch = load_patch_module("nvfp4_kv_sm120", CONFIG_DIR)
    vllm = ModuleType("vllm")
    vllm_version = ModuleType("vllm._version")
    vllm_version.__commit_id__ = patch._VLLM_COMMIT
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._version", vllm_version)
    monkeypatch.setattr(
        patch,
        "version",
        lambda name: {
            "vllm": patch._VLLM_VERSION,
            "flashinfer-python": patch._FLASHINFER_VERSION,
        }[name],
    )
    monkeypatch.setattr(patch, "_writer_digest", lambda: patch._WRITER_SHA256)

    patch._validate_runtime()
