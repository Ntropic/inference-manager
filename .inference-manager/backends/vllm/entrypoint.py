from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

if not __package__:
    # Load only the adapter package, never its enclosing manager site-packages.
    package = Path(os.environ["INFERENCE_MANAGER_PACKAGE_DIR"])
    spec = importlib.util.spec_from_file_location(
        "inference_manager",
        package / "__init__.py",
        submodule_search_locations=[str(package)],
    )
    adapter = importlib.util.module_from_spec(spec)
    sys.modules["inference_manager"] = adapter
    spec.loader.exec_module(adapter)
    __package__ = "inference_manager.backends.vllm"

from . import LAUNCH_KEY_ENV
from .patches import apply_patches


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=internal
def apply_configured_patches() -> None:
    names = json.loads(os.environ.get("INFERENCE_MANAGER_PATCHES", "[]"))
    apply_patches(names)


# audit: purpose=patch.apply; effects=state; role=internal
def apply_startup_plan_launch_key() -> None:
    launch_key = os.environ.get(LAUNCH_KEY_ENV)
    if not launch_key or os.environ.get("VLLM_ENABLE_STARTUP_PLAN") != "1":
        return
    startup_plan = importlib.import_module("vllm.v1.worker.startup_plan")
    current = startup_plan.compute_plan_fingerprint
    original = getattr(current, "_inference_manager_original", current)
    if getattr(current, "_inference_manager_launch_key", None) == launch_key:
        return

    # audit: purpose=identity.hash; effects=unknown; role=callback
    @functools.wraps(original)
    def compute_plan_fingerprint(*args, **kwargs):
        upstream = original(*args, **kwargs)
        return hashlib.sha256(f"{upstream}:{launch_key}".encode()).hexdigest()[:16]

    compute_plan_fingerprint._inference_manager_original = original
    compute_plan_fingerprint._inference_manager_launch_key = launch_key
    startup_plan.compute_plan_fingerprint = compute_plan_fingerprint


apply_configured_patches()  # Engine workers import this module under multiprocessing.
apply_startup_plan_launch_key()


# audit: purpose=cli.dispatch; effects=unknown; role=entrypoint
def main() -> None:
    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
