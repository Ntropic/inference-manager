"""Deferred local GDN output-buffer reuse; not part of PR #50288.

No apply() entrypoint: do not enable independently of a complete GDN port.
"""
from functools import partial
from ..._rewrite import rewrite_function

NAME = "local_gdn_output"
_rewrite = partial(rewrite_function, name=NAME, unwrap=True)


# audit: purpose=patch.transform; effects=unknown; role=internal
def _gdn_prefill_output(q, v, output):
    tokens, heads, dim = q.shape[1], max(q.shape[2], v.shape[2]), q.shape[3]
    size = tokens * heads * dim
    if (
        output is not None
        and v.shape[3] == dim
        and output.dtype == q.dtype
        and output.device == q.device
        and output.is_contiguous()
        and output.numel() >= size
    ):
        return output.view(-1)[:size].view(tokens, heads, dim)
    return None



# audit: purpose=patch.transform; effects=state; role=internal
def _patch_gdn_prefill_output(module) -> None:
    module._inference_manager_gdn_prefill_output = _gdn_prefill_output
    module.fi_chunk_gated_delta_rule = _rewrite(
        module.fi_chunk_gated_delta_rule,
        [
            (
                "    use_qk_l2norm_in_kernel: bool = True,\n",
                "    use_qk_l2norm_in_kernel: bool = True,\n"
                "    output: torch.Tensor | None = None,\n",
                1,
            ),
            (
                "        cu_seqlens=cu_seqlens,\n",
                "        cu_seqlens=cu_seqlens,\n        output=output,\n",
                1,
            ),
        ],
    )
    chunk = module.ChunkGatedDeltaRule
    chunk.forward_cuda = _rewrite(
        chunk.forward_cuda,
        [
            (
                "    o, final_state = fi_chunk_gated_delta_rule(\n",
                "    output = _inference_manager_gdn_prefill_output(q, v, core_attn_out)\n"
                "    o, final_state = fi_chunk_gated_delta_rule(\n",
                1,
            ),
            (
                "        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,\n",
                "        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,\n"
                "        output=output,\n",
                1,
            ),
            (
                "    if core_attn_out is not None:\n",
                "    if core_attn_out is not None and output is None:\n",
                1,
            ),
        ],
    )
    attention = module.QwenGatedDeltaNetAttention
    attention._forward_core = _rewrite(
        attention._forward_core,
        [
            (
                "        initial_state = ssm_state[prefill_state_indices]\n",
                # Mixed/speculative batches need the existing merge order.
                "        prefill_out = (\n"
                "            _inference_manager_gdn_prefill_output(\n"
                "                query_non_spec, value_non_spec, core_attn_out[:num_actual_tokens]\n"
                "            )\n"
                "            if self.gdn_prefill_backend == 'flashinfer'\n"
                "            and spec_sequence_masks is None and not split_non_spec\n"
                "            else None\n"
                "        )\n"
                "        initial_state = ssm_state[prefill_state_indices]\n",
                1,
            ),
            (
                "            use_qk_l2norm_in_kernel=False,\n",
                "            use_qk_l2norm_in_kernel=False,\n"
                "            core_attn_out=prefill_out,\n",
                1,
            ),
            (
                "    else:\n        core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)\n",
                "    elif not (attn_metadata.num_prefills > 0 and prefill_out is not None):\n"
                "        core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)\n",
                1,
            ),
        ],
    )

