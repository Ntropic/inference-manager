# PR: https://github.com/vllm-project/vllm/pull/50021; deviation: v0.27.1 runtime backport of its Qwen-relevant FLA, causal-conv, and Mamba-copy bounds only, omitting KDA/Mamba2 changes.
"""Bound Qwen GDN/MTP state lookups from accepted-token counts.

Runtime backport of the Qwen-relevant parts of
https://github.com/vllm-project/vllm/pull/50021.
"""

from __future__ import annotations

import inspect
import logging
import tempfile
import textwrap


NAME = "qwen_gdn_mtp_bounds"

_FLA_OLD = '''            # Load state index and check for invalid entries
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                tl.int64
            )
            # Skip if state index is invalid (NULL_BLOCK_ID=0)
            if state_idx <= 0:
                return
'''
_FLA_NEW = '''            idx_in_row = (i_t >= 0) & (i_t < stride_indices_seq)
            state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t,
                mask=idx_in_row,
                other=0,
            ).to(tl.int64)
            if state_idx <= 0:
                zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
                for _ in range(0, T):
                    tl.store(p_o, zero, mask=mask_v)
                    p_o += HV * V
                return
'''

_CONV_OLD = '''        conv_state_token_offset = (
            tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64) - 1
        )
'''
_CONV_NEW = '''        num_accepted = tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64)
        if (num_accepted < 1) | (num_accepted > seqlen):
            zero = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for idx_token in tl.range(seqlen):
                o_ptrs = (
                    o_ptr
                    + o_offset
                    + idx_token * stride_o_token
                    + idx_feats * stride_o_dim
                )
                tl.store(o_ptrs, zero, mask=idx_feats < dim)
            if launch_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
        conv_state_token_offset = num_accepted - 1
'''

_DEST_OLD = '''    dest_block_id = tl.load(block_table_base + dst_col).to(tl.int64)
    dst_addr = state_base_addr + dest_block_id * state_block_stride
'''
_DEST_NEW = '''    dst_col_ok = (dst_col >= 0) & (dst_col < block_table_stride_req)
    dest_block_id = tl.load(
        block_table_base + dst_col, mask=dst_col_ok, other=-1
    ).to(tl.int64)
    if dest_block_id <= 0:
        return
    dst_addr = state_base_addr + dest_block_id * state_block_stride
'''
_SOURCE_OLD = '''        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
'''
_SOURCE_NEW = '''        src_col_ok = (src_col >= 0) & (src_col < block_table_stride_req)
        src_block_id = tl.load(
            block_table_base + src_col, mask=src_col_ok, other=-1
        ).to(tl.int64)
        if src_block_id <= 0:
            return
'''
_TEMPORAL_OLD = '''    actual_src_block_id = tl.load(block_table_base + src_col + token_bias).to(tl.int64)
'''
_TEMPORAL_NEW = '''    tmp_col = src_col + token_bias
    tmp_col_ok = (tmp_col >= 0) & (tmp_col < block_table_stride_req)
    actual_src_block_id = tl.load(
        block_table_base + tmp_col, mask=tmp_col_ok, other=-1
    ).to(tl.int64)
    if actual_src_block_id <= 0:
        return
'''


def _replace(source: str, old: str, new: str, *, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise RuntimeError(
            f"{NAME} does not support this source: expected {count}, found {found}: "
            f"{old[:80]!r}"
        )
    return source.replace(old, new)


def _patch_fla_source(source: str) -> str:
    return _replace(source, _FLA_OLD, _FLA_NEW)


def _patch_conv_source(source: str) -> str:
    return _replace(source, _CONV_OLD, _CONV_NEW)


def _patch_mamba_copy_source(source: str) -> str:
    source = _replace(source, _DEST_OLD, _DEST_NEW)
    source = _replace(source, _SOURCE_OLD, _SOURCE_NEW, count=2)
    return _replace(source, _TEMPORAL_OLD, _TEMPORAL_NEW)


def _rewrite_kernel(module, name: str, transform) -> None:
    original = getattr(module, name)
    function = original
    seen = set()
    while not inspect.isfunction(function) and hasattr(function, "fn") and id(function) not in seen:
        seen.add(id(function))
        function = function.fn
    source = transform(textwrap.dedent(inspect.getsource(function)))
    namespace = dict(function.__globals__)
    # Triton 3.6 re-inspects @jit functions and requires a real source file.
    generated = tempfile.NamedTemporaryFile(
        mode="w", prefix=f"llm-control-{name}-", suffix=".py", delete=False
    )
    generated.write(source)
    generated.close()
    filename = generated.name
    exec(compile(source, filename, "exec"), namespace)
    setattr(module, name, namespace[function.__name__])


def apply() -> None:
    import vllm.model_executor.layers.mamba.ops.causal_conv1d as causal_conv
    import vllm.third_party.flash_linear_attention.ops.fused_recurrent as recurrent
    import vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating as sigmoid
    import vllm.v1.worker.mamba_utils as mamba_utils

    if getattr(recurrent, "_llm_control_qwen_gdn_mtp_bounds", False):
        return

    _rewrite_kernel(
        recurrent, "fused_recurrent_gated_delta_rule_fwd_kernel", _patch_fla_source
    )
    _rewrite_kernel(
        sigmoid, "fused_sigmoid_gating_delta_rule_update_kernel", _patch_fla_source
    )
    _rewrite_kernel(causal_conv, "_causal_conv1d_update_kernel", _patch_conv_source)
    _rewrite_kernel(
        mamba_utils, "_copy_mamba_state_block", _patch_mamba_copy_source
    )
    recurrent._llm_control_qwen_gdn_mtp_bounds = True
    logging.getLogger(__name__).info(
        "Qwen GDN/MTP accepted-token state bounds enabled (vLLM #50021)"
    )

if __name__ == "__main__":
    assert "mask=idx_in_row" in _patch_fla_source(_FLA_OLD)
    assert "num_accepted > seqlen" in _patch_conv_source(_CONV_OLD)
    assert "tmp_col_ok" in _patch_mamba_copy_source(
        _DEST_OLD + _SOURCE_OLD * 2 + _TEMPORAL_OLD
    )
