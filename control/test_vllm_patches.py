from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from .patches import apply_patches, load_patch_module


CONFIG_DIR = Path(__file__).resolve().parent.parent / ".config"


def test_configured_patch_files_run_in_order(tmp_path, monkeypatch) -> None:
    patch_dir = tmp_path / "monkey-patches"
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
    patch_dir = tmp_path / "monkey-patches"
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


def test_managed_nvfp4_and_optional_mtp_patches_load() -> None:
    for name in (
        "nvfp4_kv_sm120",
        "qwen_mtp_shared_weights",
        "qwen_gdn_mtp_bounds",
    ):
        assert callable(load_patch_module(name, CONFIG_DIR).apply)


def test_nvfp4_flashinfer_overlay_transform_is_exact() -> None:
    patch = load_patch_module("nvfp4_kv_sm120", CONFIG_DIR)
    transformed = patch._patch_kernel(patch._OLD_KERNEL)

    assert patch._OLD_KERNEL not in transformed
    assert "swz_entry = a4 + dcol / SF_GROUPS" in transformed
    with pytest.raises(RuntimeError, match="found 0"):
        patch._patch_kernel("unsupported")
