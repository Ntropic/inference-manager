from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os

from .patches import apply_patches
from .start_vllm import LAUNCH_KEY_ENV


def apply_configured_patches() -> None:
    names = json.loads(os.environ.get("LLM_CONTROL_PATCHES", "[]"))
    apply_patches(names)


def apply_startup_plan_launch_key() -> None:
    launch_key = os.environ.get(LAUNCH_KEY_ENV)
    if not launch_key or os.environ.get("VLLM_ENABLE_STARTUP_PLAN") != "1":
        return
    startup_plan = importlib.import_module("vllm.v1.worker.startup_plan")
    current = startup_plan.compute_plan_fingerprint
    original = getattr(current, "_llm_control_original", current)
    if getattr(current, "_llm_control_launch_key", None) == launch_key:
        return

    @functools.wraps(original)
    def compute_plan_fingerprint(*args, **kwargs):
        upstream = original(*args, **kwargs)
        return hashlib.sha256(f"{upstream}:{launch_key}".encode()).hexdigest()[:16]

    compute_plan_fingerprint._llm_control_original = original
    compute_plan_fingerprint._llm_control_launch_key = launch_key
    startup_plan.compute_plan_fingerprint = compute_plan_fingerprint


apply_configured_patches()  # Engine workers import this module again under multiprocessing.
apply_startup_plan_launch_key()


def main() -> None:
    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
