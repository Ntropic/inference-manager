"""Once-only conversion of legacy patch names and YAML-relative selections."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SHIPPED_PATCHES = {
    "nvfp4_kv_sm120": "sm120/nvfp4_kv_sm120/patch_nvfp4_kv_sm120.py",
    "nvfp4_xqa_decode": "nvfp4/nvfp4_xqa_decode/patch_nvfp4_xqa_decode.py",
    "flashinfer_plan_workspace_fence": "nvfp4/flashinfer_plan_workspace_fence/patch_flashinfer_plan_workspace_fence.py",
    **{
        name: f"qwen/{name}/patch_{name}.py"
        for name in (
            "dflash2", "dflash_quantized_draft", "qwen_gdn_mtp_bounds",
            "qwen_mtp_pp2", "qwen_mtp_shared_weights", "kv_offload_group_trimming",
        )
    },
}
PATCH_LAYOUT = {str(Path(path).parent.parent / Path(path).name): path for path in SHIPPED_PATCHES.values()}
PATCH_LAYOUT.update({
    'sm120/flashinfer_sm120_prefill.patch': 'sm120/nvfp4_kv_sm120/flashinfer_sm120_prefill.patch',
    'nvfp4/flashinfer_plan_workspace_fence.md': 'nvfp4/flashinfer_plan_workspace_fence/flashinfer_plan_workspace_fence.md',
})


# audit: purpose=config.resolve; effects=filesystem; role=plugin-hook
def migrate_assets(config_dir: Path) -> dict[Path, tuple[Path, bytes]]:
    """Plan flat shipped-patch moves without modifying user files before validation."""
    root = config_dir / 'monkey_patches'
    moves = {}
    for old, new in PATCH_LAYOUT.items():
        source, destination = root / old, root / new
        if not source.is_file():
            continue
        if source.is_symlink():
            raise ValueError(f'patch source must not be a symlink during migration: {source}')
        content = source.read_bytes()
        if source.suffix == '.py':
            content = content.replace(b'from .._rewrite import', b'from ..._rewrite import')
        if destination.exists() and destination.read_bytes() != content:
            raise ValueError(f'conflicting monkey patch assets: {source} and {destination}')
        moves[source] = (destination, content)
    return moves


# audit: purpose=config.write; effects=filesystem; role=plugin-hook
def relocate_config_assets(config_dir: Path) -> dict[Path, Path]:
    """Move legacy custom sources together so their sibling imports still work."""
    source = config_dir / "bugfixes"
    if not source.is_dir():
        return {}
    target = config_dir / "monkey_patches/custom"
    if source.is_symlink() or any(
        path.is_symlink() for path in target.parents if path.is_relative_to(config_dir)
    ):
        raise ValueError("legacy patch relocation must not traverse symlinks")
    if target.exists():
        raise ValueError(f"custom monkey-patch destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)
    return {source: target}


# audit: purpose=patch.discover; effects=filesystem; role=internal
def _legacy_file(name: str, config_dir: Path) -> Path:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"invalid legacy vllm patch name: {name!r}")
    if (config_dir / name).is_dir():
        return (config_dir / name).resolve()
    filename = f"{name}.py" if name.startswith("patch_") else f"patch_{name}.py"
    legacy = config_dir / "bugfixes" / f"{name}.py"
    canonical = config_dir / "backends/vllm/monkey_patches" / filename
    configured = (
        (canonical, legacy) if (config_dir / "config.yaml").is_file()
        else (legacy, canonical)
    )
    for path in (*configured, config_dir / "monkey_patches" / filename):
        if path.is_file():
            return path.resolve()
    shipped = SHIPPED_PATCHES.get(name.removeprefix("patch_"))
    if shipped:
        return Path(__file__).resolve().parents[2] / "monkey_patches" / shipped
    raise ValueError(f"unknown legacy vllm patch: {name}")


# audit: purpose=config.resolve,patch.discover; effects=filesystem; role=plugin-hook
def convert_record_patches(
    record: Mapping[str, Any], config_dir: Path, *, base: Path | None = None,
    inherited: tuple[Mapping[str, Any], ...] = (),
) -> dict[str, Any]:
    """Preserve selected custom files and helper roots without copying their code."""
    base = base or config_dir
    converted = dict(record)
    bundles = []
    shipped_root = Path(__file__).resolve().parents[2] / "monkey_patches"
    values = record.get("monkey_patches", [])
    legacy = record.get("vllm_patches") or []
    if not isinstance(values, list) or not isinstance(legacy, list):
        raise ValueError("monkey_patches and legacy vllm_patches must be lists")
    if legacy and any(parent.get("monkey_patches") for parent in inherited):
        raise ValueError(
            "legacy vllm_patches execute before inherited monkey_patches; "
            "review patch ordering and convert these selections together before migrating"
        )
    for value in [*(_legacy_file(name, config_dir) for name in legacy), *values]:
        if isinstance(value, str) and not value.startswith(("./", "../", "~/")) and not Path(value).is_absolute():
            bundles.append(PATCH_LAYOUT.get(value, value))
            continue
        if isinstance(value, Mapping):
            bundle = dict(value)
            if Path(bundle.get('root', config_dir / 'monkey_patches')).resolve() == (config_dir / 'monkey_patches').resolve():
                bundle['paths'] = [PATCH_LAYOUT.get(path, path) for path in bundle.get('paths', [])]
        else:
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError("legacy monkey_patches must contain non-empty paths")
            path = (base / Path(value).expanduser()).resolve()
            if path.parent == shipped_root and path.stem.removeprefix("patch_") in SHIPPED_PATCHES:
                path = shipped_root / SHIPPED_PATCHES[path.stem.removeprefix("patch_")]
            if path.is_relative_to(shipped_root):
                files = sorted(path.rglob("patch_*.py"), key=lambda item: item.name) if path.is_dir() else [path]
                bundle = {"paths": [item.relative_to(shipped_root).as_posix() for item in files]}
            elif path.is_dir():
                bundle = {"root": str(path), "paths": ["./"]}
            elif path.is_file():
                bundle = {"root": str(path.parent), "paths": [path.name]}
            else:
                raise ValueError(f"unknown legacy monkey patch file or directory: {path}")
        bundles.append(bundle)
    if "monkey_patches" in record or "vllm_patches" in record:
        converted["monkey_patches"] = []
        for bundle in bundles:
            if bundle not in converted["monkey_patches"]:
                converted["monkey_patches"].append(bundle)
    converted.pop("vllm_patches", None)
    if isinstance(record.get("variants"), Mapping):
        converted["variants"] = {
            name: convert_record_patches(
                variant, config_dir, base=base, inherited=(*inherited, record)
            )
            for name, variant in record["variants"].items()
        }
    return converted
