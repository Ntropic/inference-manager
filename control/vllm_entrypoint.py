from __future__ import annotations

import json
import os

from .patches import apply_patches


def apply_configured_patches() -> None:
    names = json.loads(os.environ.get("VLLM_CONTROL_PATCHES", "[]"))
    apply_patches(names)


apply_configured_patches()  # Engine workers import this module again under multiprocessing.


def main() -> None:
    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
