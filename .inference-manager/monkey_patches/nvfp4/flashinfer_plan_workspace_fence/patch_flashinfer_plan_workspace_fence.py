"""Fence reuse of FlashInfer's pinned host planning workspace.

FlashInfer plan() queues an async copy from a reusable pinned buffer. Sequential
MTP builds can otherwise rewrite that buffer before the copy consumes it.
"""

from __future__ import annotations

import logging
from functools import wraps


NAME = "flashinfer_plan_workspace_fence"
PATCH_VERSION = "1"
TARGET_PACKAGES = {"vllm": "0.28.0"}
APPLY_LAST = True
_MARKER = "_inference_manager_flashinfer_plan_workspace_fence"
_EVENT = "_inference_manager_flashinfer_plan_copy_done"


# audit: purpose=patch.transform; effects=gpu; role=internal
def _new_event():
    import torch

    return torch.cuda.Event(blocking=True)


# audit: purpose=patch.transform; effects=gpu; role=internal
def _current_stream(device):
    import torch

    return torch.cuda.current_stream(device)


# audit: purpose=patch.apply; effects=pure; role=internal
def _wrap_build(original):
    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original, updated=())
    def build(self, *args, **kwargs):
        event = getattr(self, _EVENT, None)
        if event is not None:
            # Wait before plan() rewrites its pinned host workspace.
            event.synchronize()

        metadata = original(self, *args, **kwargs)
        if event is None:
            event = _new_event()
            setattr(self, _EVENT, event)
        # Record after plan() has queued its host-to-device copy.
        event.record(_current_stream(self.device))
        return metadata

    setattr(build, _MARKER, True)
    return build


# audit: purpose=patch.apply; effects=state; role=internal
def _install(module) -> bool:
    builder = module.FlashInferMetadataBuilder
    if getattr(builder.build, _MARKER, False):
        return False
    builder.build = _wrap_build(builder.build)
    return True


# audit: purpose=patch.apply; effects=state,unknown; role=callback
def apply() -> None:
    import vllm.v1.attention.backends.flashinfer as flashinfer

    if _install(flashinfer):
        logging.getLogger(__name__).info(
            "FlashInfer pinned plan-workspace reuse fence enabled"
        )
