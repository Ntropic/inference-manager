from __future__ import annotations

from pathlib import Path
import json
import os
import sys

from ...monkey_patches import apply_patches as apply_patch_bundles

PATCH_ROOT = Path(__file__).resolve().parents[2] / "monkey_patches"


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=shared-helper
def apply_patches(bundles: object) -> None:
    apply_patch_bundles(bundles, PATCH_ROOT)
    if os.environ.get("INFERENCE_MANAGER_PATCH_DIAGNOSTICS") == "1":
        import flashinfer.prefill as prefill
        import torch

        override = bool(getattr(prefill, "_inference_manager_nvfp4_split_kv_shape_scope", False))
        guarded = bool(prefill._nvfp4_kv_requires_disabled_split_kv(torch.uint8, torch.device('cuda')))
        if os.environ.get("INFERENCE_MANAGER_DISABLE_NVFP4_SPLIT_KV") == "1" and (override or not guarded):
            raise RuntimeError("NVFP4 split-KV opt-out verification failed")
        patches = [
            {"file": module.__file__, "version": str(module.PATCH_VERSION)}
            for name, module in list(sys.modules.items())
            if name.startswith("_inference_manager_patches_")
            and hasattr(module, "PATCH_VERSION")
        ]
        print("[patch-diagnostics] " + json.dumps({
            "pid": os.getpid(), "patches": patches,
            "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING"),
            "nvfp4_split_kv_override": override,
            "nvfp4_release_guard": guarded,
        }), file=sys.stderr, flush=True)
