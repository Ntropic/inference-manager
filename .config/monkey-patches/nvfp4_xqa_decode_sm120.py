# No upstream PR; local RTX 5090 benchmark tuning caps XQA's apparent SM count at 128 only for BF16-Q/NVFP4-KV H24/KV4/D256/page32 single-token decode at or below 32K.
"""Tune FlashInfer XQA's NVFP4 split count for RTX 5090 single-request decode."""

from __future__ import annotations

import inspect
import textwrap


NAME = "nvfp4_xqa_decode_sm120"
_ANCHOR = "    sm_count = get_device_sm_count(query.device)\n"
_REPLACEMENT = (
    "    sm_count = _nvfp4_xqa_sm_count(\n"
    "        query, k_cache, kv_layout, max_seq_len, q_len_per_req,\n"
    "        get_device_sm_count(query.device),\n"
    "    )\n"
)
_STATE = {
    "tuned_calls": 0,
    "speculative_calls": 0,
    "passthrough_calls": 0,
    "last_sm_count": None,
}


def _sm_count(query, k_cache, kv_layout, max_seq_len, q_len_per_req, default):
    page_size = k_cache.shape[2] if kv_layout == "HND" else k_cache.shape[1]
    kv_heads = k_cache.shape[1] if kv_layout == "HND" else k_cache.shape[2]
    tuned = (
        str(query.dtype) == "torch.bfloat16"
        and str(k_cache.dtype) == "torch.uint8"
        and query.shape == (1, 24, 256)
        and page_size == 32
        and kv_heads == 4
        and q_len_per_req == 1
        and max_seq_len <= 32768
    )
    value = min(default, 128) if tuned else default
    if q_len_per_req > 1:
        _STATE["speculative_calls"] += 1
    _STATE["tuned_calls" if tuned else "passthrough_calls"] += 1
    _STATE["last_sm_count"] = value
    return value


def _patch_source(source: str) -> str:
    count = source.count(_ANCHOR)
    if count != 1:
        raise RuntimeError(
            f"{NAME} does not support this FlashInfer source: "
            f"expected one SM-count assignment, found {count}"
        )
    return source.replace(_ANCHOR, _REPLACEMENT)


def status() -> dict:
    return dict(_STATE)


def apply() -> None:
    import flashinfer.decode as decode

    original = decode.xqa_batch_decode_with_kv_cache
    if getattr(original, "_control_nvfp4_xqa_sm120", False):
        return
    target = inspect.unwrap(original)
    source = _patch_source(textwrap.dedent(inspect.getsource(target)))
    namespace = dict(target.__globals__)
    namespace["_nvfp4_xqa_sm_count"] = _sm_count
    exec(source, namespace)
    replacement = namespace[original.__name__]
    replacement.__module__ = original.__module__
    replacement.__qualname__ = original.__qualname__
    replacement._control_nvfp4_xqa_sm120 = True
    decode.xqa_batch_decode_with_kv_cache = replacement
    decode.nvfp4_xqa_decode_sm120_status = status


if __name__ == "__main__":
    assert _REPLACEMENT in _patch_source("before\n" + _ANCHOR + "after\n")
