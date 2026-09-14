"""Keep speculative CPU-prefix reuse independent of full-attention group count.

Source (vLLM): the existing OffloadingConnectorScheduler._lookup_complete_chunks
lookup, sliding-window lookahead, and trailing speculative-chunk guard in 0.28.0:
https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py

Fix attribution (vLLM): kamb-code's PR #52771 contains the same lookup
condition change: extend lookahead to full-attention groups, retaining the guard.
https://github.com/vllm-project/vllm/pull/52771
Verified against PR head d07276767189ab89a205ab35cca44856476ef802 on 2026-09-05.

Only the lookup change is included; the PR's drafter-group fallback and
finish-time store changes are neither applied nor validated here.
Validation: SPEEDUP_PLAN.md and tests/test_offload_group_trimming.py.
Enabled per model through models.yaml; sparse-window/eviction checks remain pending.
"""

from __future__ import annotations

import inspect
import linecache
import textwrap


NAME = "kv_offload_group_trimming"
PATCH_VERSION = "1"
TARGET_PACKAGES = {"vllm": "0.28.0"}
_OLD = "if is_eagle_unverified and sliding_window_size_in_chunks is not None:"
_NEW = "if is_eagle_unverified:"
_COMMENT = "# We only need to increase the query size for sliding window groups."


# audit: purpose=patch.transform; effects=pure; role=internal
def _patch_source(source: str) -> str:
    if source.count(_OLD) != 1 or source.count(_COMMENT) != 1:
        raise RuntimeError("unsupported vLLM offload lookup source")
    return source.replace(_OLD, _NEW, 1).replace(
        _COMMENT,
        "# Full-attention groups need the extra check too, so each group\n"
        "            # can confirm the same boundary without another prefix cut.",
        1,
    )


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=callback
def apply() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler

    cls = scheduler.OffloadingConnectorScheduler
    original = cls._lookup_complete_chunks
    if getattr(original, "_inference_manager_group_trimming", False):
        return
    source = _patch_source(textwrap.dedent(inspect.getsource(original)))
    filename = f"<{NAME}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = vars(scheduler).copy()
    exec(compile(source, filename, "exec"), namespace)
    patched = namespace[original.__name__]
    patched.__qualname__ = original.__qualname__
    patched._inference_manager_group_trimming = True
    cls._lookup_complete_chunks = patched
