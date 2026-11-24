"""Fence reuse of FlashInfer's pinned host planning workspace.

FlashInfer plan() queues an async copy from a reusable pinned buffer. Sequential
MTP builds can otherwise rewrite that buffer before the copy consumes it.
"""

from __future__ import annotations

import logging
from functools import wraps


NAME = "flashinfer_plan_workspace_fence"
PATCH_VERSION = "2"
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}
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
def _wrap_build(original, xqa_metadata=None):
    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original, updated=())
    def build(self, *args, **kwargs):
        event = getattr(self, _EVENT, None)
        if event is not None:
            # Wait before plan() rewrites its pinned host workspace.
            event.synchronize()

        metadata = original(self, *args, **kwargs)
        # Pure XQA decode uses GPU block tables and never calls a native planner.
        if (
            xqa_metadata is not None
            and self.use_xqa
            and metadata.num_prefills == 0
            and isinstance(metadata.decode, xqa_metadata)
        ):
            # The previous fence, if any, has already been consumed.
            if event is not None:
                delattr(self, _EVENT)
            return metadata
        if event is None:
            event = _new_event()
            setattr(self, _EVENT, event)
        # Record after plan() has queued its host-to-device copy.
        event.record(_current_stream(self.device))
        return metadata

    setattr(build, _MARKER, True)
    return build


# audit: purpose=patch.apply; effects=state; role=internal
def _install(module, *, skip_xqa_decode=False) -> bool:
    builder = module.FlashInferMetadataBuilder
    if getattr(builder.build, _MARKER, False):
        return False
    xqa_metadata = module.FlashInferTrtllmAPIDecode if skip_xqa_decode else None
    builder.build = _wrap_build(builder.build, xqa_metadata)
    return True


# audit: purpose=patch.apply; effects=state,unknown; role=callback
def apply() -> None:
    import os
    import vllm.v1.attention.backends.flashinfer as flashinfer

    skip_xqa_decode = os.getenv("INFERENCE_MANAGER_FLASHINFER_SKIP_XQA_FENCE") == "1"
    if _install(flashinfer, skip_xqa_decode=skip_xqa_decode):
        logging.getLogger(__name__).info(
            "FlashInfer pinned plan-workspace reuse fence enabled (skip pure XQA decode: %s)",
            skip_xqa_decode,
        )
