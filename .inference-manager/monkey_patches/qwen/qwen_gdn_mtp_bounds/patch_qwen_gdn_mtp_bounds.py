# PR-only runtime port of the Qwen-relevant fixes from vLLM #50021 and #51508.
"""Bound Qwen GDN/MTP state lookups derived from accepted-token counts."""

from __future__ import annotations

import inspect
import logging
import sys
import tempfile
import textwrap


NAME = "qwen_gdn_mtp_bounds"
PATCH_VERSION = "4"
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}

_FLA_OLD = '''            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            # Load state index and check for invalid entries
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                tl.int64
            )
            # Skip if state index is invalid (NULL_BLOCK_ID=0)
            if state_idx <= 0:
                return
'''
_FLA_NEW = '''            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            idx_in_row = (i_t >= 0) & (i_t < stride_indices_seq)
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

_CONV_CAPACITY_OLD = '''    if IS_VARLEN:
        query_start_index = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
'''
_CONV_CAPACITY_NEW = '''    # Accepted tokens describe the previous step, whose history may be longer.
    max_accepted_tokens: tl.constexpr = seqlen
    if IS_VARLEN:
        query_start_index = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
'''
_CONV_OLD = '''        conv_state_token_offset = (
            tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64) - 1
        )
'''
_CONV_NEW = '''        num_accepted = tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64)
        if (num_accepted < 1) | (num_accepted > max_accepted_tokens):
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

_SSM_COUNT_OLD = '''            num_accepted = tl.load(num_accepted_tokens_ptr + pid_b).to(tl.int64)
            init_token_idx = tl.maximum(num_accepted - 1, 0)
'''
_SSM_COUNT_NEW = '''            num_accepted = tl.load(num_accepted_tokens_ptr + pid_b).to(tl.int64)
            init_token_idx = tl.maximum(num_accepted - 1, 0)
            valid_initial_token = init_token_idx < stride_state_indices_batch
'''
_SSM_LOOKUP_OLD = '''        state_batch_indices_ptr += (
            pid_b * stride_state_indices_batch + init_token_idx * stride_state_indices_T
        )
'''
_SSM_LOOKUP_NEW = '''        state_batch_indices_ptr += pid_b * stride_state_indices_batch
        if IS_SPEC_DECODING and not valid_initial_token:
            offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            zero = tl.zeros([BLOCK_SIZE_M], dtype=tl.float32)
            out_ptr += bos * stride_out_batch + pid_h * stride_out_head
            for _ in range(seq_len):
                tl.store(out_ptr + offs_m * stride_out_dim, zero, mask=offs_m < dim)
                out_ptr += stride_out_batch
            return

        state_batch_indices_ptr += init_token_idx * stride_state_indices_T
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

_GDN_OLD = '''        assert num_accepted_tokens is not None
        if num_prefills == 0 and num_decodes == 0:
            num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
        else:
            num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]
'''
_GDN_NEW = '''        assert num_accepted_tokens is not None
        if num_prefills == 0 and num_decodes == 0:
            num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
        else:
            num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]
        stale_spec_reqs = num_accepted_tokens == 0
        spec_state_indices_tensor.masked_fill_(
            stale_spec_reqs.unsqueeze(-1), NULL_BLOCK_ID
        )
        num_accepted_tokens = num_accepted_tokens.clamp(min=1)
'''

_CONV_COPY_OLD = "    offset = num_accepted_tokens - 1\n"
_CONV_COPY_NEW = "    offset = max(num_accepted_tokens - 1, 0)\n"
_TEMPORAL_COPY_OLD = (
    "    src_block_id = block_ids[cur_block_idx + num_accepted_tokens - 1]\n"
)
_TEMPORAL_COPY_NEW = (
    "    src_block_id = block_ids[cur_block_idx + max(num_accepted_tokens - 1, 0)]\n"
)


# audit: purpose=patch.transform; effects=pure; role=internal
def _replace(source: str, old: str, new: str, *, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise RuntimeError(
            f"{NAME} does not support this source: expected {count}, found {found}: "
            f"{old[:80]!r}"
        )
    return source.replace(old, new)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_fla_source(source: str) -> str:
    return _replace(source, _FLA_OLD, _FLA_NEW)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_conv_source(source: str) -> str:
    source = _replace(source, _CONV_CAPACITY_OLD, _CONV_CAPACITY_NEW)
    return _replace(source, _CONV_OLD, _CONV_NEW)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_ssm_source(source: str) -> str:
    source = _replace(source, _SSM_COUNT_OLD, _SSM_COUNT_NEW)
    return _replace(source, _SSM_LOOKUP_OLD, _SSM_LOOKUP_NEW)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_mamba_copy_source(source: str) -> str:
    source = _replace(source, _DEST_OLD, _DEST_NEW)
    source = _replace(source, _SOURCE_OLD, _SOURCE_NEW, count=2)
    return _replace(source, _TEMPORAL_OLD, _TEMPORAL_NEW)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_gdn_source(source: str) -> str:
    return _replace(source, _GDN_OLD, _GDN_NEW)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_conv_copy_source(source: str) -> str:
    return _replace(source, _CONV_COPY_OLD, _CONV_COPY_NEW)


# audit: purpose=patch.transform; effects=pure; role=callback
def _patch_temporal_copy_source(source: str) -> str:
    return _replace(source, _TEMPORAL_COPY_OLD, _TEMPORAL_COPY_NEW)


# audit: purpose=patch.transform; effects=filesystem,unknown; role=internal
def _compile_rewrite(owner, name: str, transform):
    original = getattr(owner, name)
    function = original
    seen = set()
    while (
        not inspect.isfunction(function)
        and hasattr(function, "fn")
        and id(function) not in seen
    ):
        seen.add(id(function))
        function = function.fn
    source = transform(textwrap.dedent(inspect.getsource(function)))
    namespace = dict(function.__globals__)
    # Triton inspects @jit functions lazily, so the generated source must persist.
    generated = tempfile.NamedTemporaryFile(
        mode="w", prefix=f"inference-manager-{name}-", suffix=".py", delete=False
    )
    generated.write(source)
    generated.close()
    exec(compile(source, generated.name, "exec"), namespace)
    return namespace[function.__name__]


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=callback
def apply() -> None:
    import vllm.model_executor.layers.mamba.mamba_utils as copy_utils
    import vllm.model_executor.layers.mamba.ops.causal_conv1d as causal_conv
    import vllm.model_executor.layers.mamba.ops.mamba_ssm as mamba_ssm
    import vllm.third_party.flash_linear_attention.ops.fused_recurrent as recurrent
    import vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating as sigmoid
    import vllm.v1.attention.backends.gdn_attn as gdn_attn
    import vllm.v1.worker.mamba_utils as worker_mamba

    marker = "_inference_manager_qwen_gdn_mtp_bounds"
    if getattr(recurrent, marker, False):
        return

    # Build every replacement first: a source mismatch must leave vLLM untouched.
    replacements = (
        (
            recurrent,
            "fused_recurrent_gated_delta_rule_fwd_kernel",
            _compile_rewrite(
                recurrent,
                "fused_recurrent_gated_delta_rule_fwd_kernel",
                _patch_fla_source,
            ),
        ),
        (
            sigmoid,
            "fused_sigmoid_gating_delta_rule_update_kernel",
            _compile_rewrite(
                sigmoid,
                "fused_sigmoid_gating_delta_rule_update_kernel",
                _patch_fla_source,
            ),
        ),
        (
            causal_conv,
            "_causal_conv1d_update_kernel",
            _compile_rewrite(
                causal_conv, "_causal_conv1d_update_kernel", _patch_conv_source
            ),
        ),
        (
            mamba_ssm,
            "_selective_scan_update_kernel",
            _compile_rewrite(
                mamba_ssm, "_selective_scan_update_kernel", _patch_ssm_source
            ),
        ),
        (
            worker_mamba,
            "_copy_mamba_state_block",
            _compile_rewrite(
                worker_mamba, "_copy_mamba_state_block", _patch_mamba_copy_source
            ),
        ),
        (
            gdn_attn.GDNAttentionMetadataBuilder,
            "build",
            _compile_rewrite(
                gdn_attn.GDNAttentionMetadataBuilder, "build", _patch_gdn_source
            ),
        ),
        (
            copy_utils,
            "get_conv_copy_spec",
            _compile_rewrite(
                copy_utils, "get_conv_copy_spec", _patch_conv_copy_source
            ),
        ),
        (
            copy_utils,
            "get_temporal_copy_spec",
            _compile_rewrite(
                copy_utils,
                "get_temporal_copy_spec",
                _patch_temporal_copy_source,
            ),
        ),
    )

    replacement_by_owner = {
        (owner, name): replacement for owner, name, replacement in replacements
    }
    aliases = [
        (
            worker_mamba,
            "get_conv_copy_spec",
            copy_utils.get_conv_copy_spec,
            replacement_by_owner[(copy_utils, "get_conv_copy_spec")],
        ),
        (
            worker_mamba,
            "get_temporal_copy_spec",
            copy_utils.get_temporal_copy_spec,
            replacement_by_owner[(copy_utils, "get_temporal_copy_spec")],
        ),
    ]
    kda = sys.modules.get("vllm.third_party.flash_linear_attention.ops.kda")
    if kda is not None:
        aliases.append(
            (
                kda,
                "fused_recurrent_gated_delta_rule_fwd_kernel",
                recurrent.fused_recurrent_gated_delta_rule_fwd_kernel,
                replacement_by_owner[
                    (recurrent, "fused_recurrent_gated_delta_rule_fwd_kernel")
                ],
            )
        )

    # Validate imported aliases before committing any replacement.
    for owner, name, original, _replacement in aliases:
        if getattr(owner, name) is not original:
            raise RuntimeError(f"{NAME} found an unexpected imported alias: {name}")
    for owner, name, replacement in replacements:
        setattr(owner, name, replacement)
    for owner, name, _original, replacement in aliases:
        setattr(owner, name, replacement)

    setattr(recurrent, marker, True)
    logging.getLogger(__name__).info(
        "Qwen GDN/MTP accepted-token bounds enabled (vLLM #50021, #51508)"
    )


if __name__ == "__main__":
    assert "idx_in_row" in _patch_fla_source(_FLA_OLD)
    assert "num_accepted > max_accepted_tokens" in _patch_conv_source(
        _CONV_CAPACITY_OLD + _CONV_OLD
    )
    assert "valid_initial_token" in _patch_ssm_source(
        _SSM_COUNT_OLD + _SSM_LOOKUP_OLD
    )
    assert "tmp_col_ok" in _patch_mamba_copy_source(
        _DEST_OLD + _SOURCE_OLD * 2 + _TEMPORAL_OLD
    )
    assert "masked_fill_" in _patch_gdn_source(_GDN_OLD)
    assert "max(num_accepted_tokens - 1, 0)" in _patch_conv_copy_source(
        _CONV_COPY_OLD
    )
