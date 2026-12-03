"""FlashInfer #7157 adaptation for 0.7.4.

https://github.com/flashinfer-ai/flashinfer/pull/7157
Protect native paged and ragged prefill planners' pinned host workspaces.
"""
from functools import wraps
import logging

from ..._rewrite import rewrite_function

TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab", "flashinfer-python": "0.7.4"}
PATCH_VERSION = "2"
_SLOTS = "_im_prefill_plan_slots"
_NEXT = "_im_prefill_plan_next"


# audit: purpose=patch.transform; effects=unknown; role=internal
def _wait(event):
    if not event.query():
        event.synchronize()


# audit: purpose=patch.transform; effects=unknown; role=internal
def _drain(wrapper):
    for _, event in getattr(wrapper, _SLOTS, ()):
        _wait(event)


# audit: purpose=patch.transform; effects=unknown; role=internal
def _plan(wrapper, args):
    import torch

    slots = getattr(wrapper, _SLOTS, None)
    if slots is None:
        first = wrapper._pin_memory_int_workspace_buffer
        second = torch.empty(first.shape, dtype=first.dtype, device="cpu", pin_memory=True)
        slots = tuple((buffer, torch.cuda.Event()) for buffer in (first, second))
        setattr(wrapper, _SLOTS, slots)
        setattr(wrapper, _NEXT, 0)
    index = getattr(wrapper, _NEXT)
    buffer, event = slots[index]
    _wait(event)
    args[2] = buffer
    try:
        return wrapper._cached_module.plan(*args)
    finally:
        event.record(torch.cuda.current_stream(wrapper.device))
        setattr(wrapper, _NEXT, 1 - index)


# audit: purpose=patch.transform; effects=unknown; role=internal
def _reset(original):
    # audit: purpose=patch.transform; effects=unknown; role=internal
    @wraps(original)
    def reset(wrapper, *args, **kwargs):
        _drain(wrapper)
        result = original(wrapper, *args, **kwargs)
        wrapper.__dict__.pop(_SLOTS, None)
        return result

    return reset


# audit: purpose=patch.transform; effects=unknown; role=internal
def _release(wrapper):
    try:
        import torch

        if torch.cuda.is_initialized():
            _drain(wrapper)
    except Exception:
        # The CUDA context may already be gone during process shutdown.
        pass


# audit: purpose=patch.transform; effects=filesystem,state; role=entrypoint
def apply():
    from flashinfer import prefill

    if getattr(prefill, "_im_prefill_plan_buffers", False):
        return
    rewrites = []
    for cls in (prefill.BatchPrefillWithPagedKVCacheWrapper,
                prefill.BatchPrefillWithRaggedKVCacheWrapper):
        if cls.begin_forward is not cls.plan or hasattr(cls, "__del__"):
            raise RuntimeError("FlashInfer #7157: unexpected prefill wrapper lifecycle")
        plan = rewrite_function(cls.plan, [
            ("        args = [\n"
             "            self._float_workspace_buffer,\n"
             "            self._int_workspace_buffer,\n"
             "            self._pin_memory_int_workspace_buffer,\n",
             "        args = [\n"
             "            self._float_workspace_buffer,\n"
             "            self._int_workspace_buffer,\n"
             "            self._pin_memory_int_workspace_buffer,\n"),
            ("        self._plan_info = self._cached_module.plan(\n            *args,\n        )",
             "        self._plan_info = _im_prefill_plan(self, args)"),
        ], name="FlashInfer #7157", unwrap=True)
        plan.__globals__["_im_prefill_plan"] = _plan
        rewrites.append((cls, plan, _reset(cls.reset_workspace_buffer)))
    for cls, plan, reset in rewrites:
        cls.plan = cls.begin_forward = plan
        cls.reset_workspace_buffer = reset
        cls.__del__ = _release
    prefill._im_prefill_plan_buffers = True
    logging.getLogger(__name__).info("FlashInfer #7157 prefill workspace protection enabled")
