from __future__ import annotations

from pathlib import Path

from ...monkey_patches import apply_patches as apply_patch_bundles

PATCH_ROOT = Path(__file__).resolve().parents[2] / "monkey_patches"


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=shared-helper
def apply_patches(bundles: object) -> None:
    apply_patch_bundles(bundles, PATCH_ROOT)
