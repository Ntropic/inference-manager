"""Run DFlash context-KV projection through quantized QKV modules.

Upstream DFlash slices packed qkv weights and feeds them to F.linear.  That
cannot apply compressed-tensors scales.  Keep the fused path for unquantized
drafters and use each layer's already-configured QKV module otherwise.
"""

from __future__ import annotations

from functools import wraps


def apply() -> None:
    import torch
    from vllm import _custom_ops as ops
    import vllm.model_executor.models.qwen3_dflash as module

    cls = module.DFlashQwen3Model
    if getattr(cls, "_llm_control_quantized_context_kv", False):
        return

    # DFlash is Qwen3-shaped but does not declare this mapping itself.  The
    # compressed-tensors loader needs it to construct fused QKV/MLP modules.
    cls.packed_modules_mapping = dict(module.Qwen3ForCausalLM.packed_modules_mapping)
    original = cls.precompute_and_store_context_kv

    @wraps(original)
    def precompute(self, context_states, context_positions, context_slot_mapping=None):
        if self.quant_config is None:
            return original(
                self, context_states, context_positions, context_slot_mapping
            )

        layers = [layer.self_attn for layer in self.layers]
        normed = torch.empty_like(context_states)
        ops.rms_norm(
            normed,
            context_states,
            self.hidden_norm.weight,
            layers[0].q_norm.variance_epsilon,
        )
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for index, attn in enumerate(layers):
            qkv, _ = attn.qkv_proj(normed)
            k = qkv[..., attn.q_size : attn.q_size + attn.kv_size]
            v = qkv[..., attn.q_size + attn.kv_size :]
            k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view_as(k)
            ops.rotary_embedding(
                context_positions,
                k,
                None,
                attn.rotary_emb.head_size,
                attn.rotary_emb.cos_sin_cache.to(dtype=k.dtype),
                attn.rotary_emb.is_neox_style,
            )
            slot_mapping = (
                context_slot_mapping[index] if per_layer else context_slot_mapping
            )
            if slot_mapping is not None:
                attn.attn.impl.do_kv_cache_update(
                    attn.attn, k, v, attn.attn.kv_cache, slot_mapping
                )

    cls.precompute_and_store_context_kv = precompute
    cls._llm_control_quantized_context_kv = True
