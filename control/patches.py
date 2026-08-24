from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

from .config import find_config_dir


PATCH_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def patch_file(name: str, config_dir: Path | None = None) -> Path:
    if not isinstance(name, str) or not PATCH_NAME.fullmatch(name):
        raise ValueError(f"invalid vllm patch name: {name!r}")
    path = (config_dir or find_config_dir()) / "monkey-patches" / f"{name}.py"
    if not path.is_file():
        raise ValueError(f"unknown vllm patch: {name}")
    return path


def validate_patch_names(
    names: object, config_dir: Path | None = None
) -> list[str]:
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError("vllm_patches must be a list of names")
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"duplicate vllm patch: {name}")
        seen.add(name)
        patch_file(name, config_dir)
    return names


def load_patch_module(name: str, config_dir: Path | None = None) -> ModuleType:
    path = patch_file(name, config_dir)
    module_name = f"_vllm_control_patch_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load vllm patch: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_patch(name: str, config_dir: Path | None = None) -> Callable[[], None]:
    apply = getattr(load_patch_module(name, config_dir), "apply", None)
    if not callable(apply):
        raise RuntimeError(f"vllm patch {name!r} must define apply()")
    return apply


def apply_patches(names: object, config_dir: Path | None = None) -> None:
    names = validate_patch_names(names, config_dir)
    patches = [load_patch(name, config_dir) for name in names]
    for patch in patches:
        patch()
