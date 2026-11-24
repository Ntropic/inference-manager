"""Run DFlash context-KV projection through quantized QKV modules.

Upstream DFlash slices packed qkv weights and feeds them to F.linear.  That
cannot apply compressed-tensors scales.  Keep the fused path for unquantized
drafters and use each layer's already-configured QKV module otherwise.
"""

from __future__ import annotations

from functools import wraps
import os


NAME = "dflash_quantized_draft"
PATCH_VERSION = "2"
TARGET_PACKAGES = {"vllm": "0.34.0rc1.dev1205+g8d5e012ab"}
_DRAFT_LINEAR_BACKEND_ENV = "INFERENCE_MANAGER_VLLM_DRAFT_LINEAR_BACKEND"


# audit: purpose=config.resolve; effects=unknown; role=internal
def _draft_vllm_config(vllm_config, replace, linear_backend):
    return replace(
        vllm_config,
        kernel_config=replace(vllm_config.kernel_config, linear_backend=linear_backend),
    )


# audit: purpose=data.transform; effects=pure; role=internal
def _split_context_kv(qkv, attn):
    k = qkv[..., attn.q_size : attn.q_size + attn.kv_size]
    v = qkv[..., attn.q_size + attn.kv_size :]
    shape = (-1, attn.num_kv_heads, attn.head_dim)
    return k.view(shape), v.view(shape)


# audit: purpose=config.resolve; effects=state; role=internal
def _with_packed_mapping(quant_config, mapping):
    if quant_config is not None:
        quant_config.packed_modules_mapping = mapping
    return quant_config


# audit: purpose=patch.apply; effects=state; role=callback
def apply() -> None:
    import torch
    from vllm import _custom_ops as ops
    import vllm.model_executor.models.qwen3_dflash as module

    linear_backend = os.environ.get(_DRAFT_LINEAR_BACKEND_ENV)
    if linear_backend:
        from vllm.config import replace
        import vllm.v1.worker.gpu.spec_decode.dflash.speculator as speculator

        load_draft_model = speculator.DFlashSpeculator.load_draft_model
    if linear_backend and not getattr(
        load_draft_model, "_inference_manager_configured_dflash", False
    ):

        # audit: purpose=patch.transform; effects=filesystem,state,gpu,unknown; role=callback
        @wraps(load_draft_model)
        def load_quantized_draft(self, target_model, target_attn_layer_names):
            draft_config = _draft_vllm_config(self.vllm_config, replace, linear_backend)
            return speculator.load_dflash_model(target_model, draft_config)

        load_quantized_draft._inference_manager_configured_dflash = True
        speculator.DFlashSpeculator.load_draft_model = load_quantized_draft

    cls = module.DFlashQwen3Model
    if getattr(cls, "_inference_manager_quantized_context_kv", False):
        return

    # DFlash is Qwen3-shaped but does not declare this mapping itself.  The
    # compressed-tensors loader needs it to construct fused QKV/MLP modules.
    mapping = dict(module.Qwen3ForCausalLM.packed_modules_mapping)
    cls.packed_modules_mapping = mapping
    original_get_quant_config = module.get_draft_quant_config

    # audit: purpose=config.resolve; effects=state,unknown; role=callback
    @wraps(original_get_quant_config)
    def get_draft_quant_config(vllm_config):
        return _with_packed_mapping(original_get_quant_config(vllm_config), mapping)

    # qwen3_dflash imported this helper by name. Patch that binding so the
    # mapping exists before its quantized layers are constructed.
    module.get_draft_quant_config = get_draft_quant_config
    original_build = cls._build_context_kv_buffers
    original_project = cls._project_context_kv

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_build)
    def build_buffers(self, layers_attn, has_bias):
        if self.quant_config is None:
            return original_build(self, layers_attn, has_bias)
        self._hidden_norm_weight = self.hidden_norm.weight.data
        self._k_norm_weights = torch.stack(
            [attn.k_norm.weight.data for attn in layers_attn]
        ).contiguous()
        self._inference_manager_context_attn = layers_attn

    # audit: purpose=patch.transform; effects=gpu,unknown; role=callback
    @wraps(original_project)
    def project(self, context_states, num_ctx, num_layers, num_kv_heads, head_dim):
        if self.quant_config is None:
            return original_project(
                self, context_states, num_ctx, num_layers, num_kv_heads, head_dim
            )
        normed = torch.empty_like(context_states)
        ops.rms_norm(
            normed,
            context_states,
            self._hidden_norm_weight,
            self._rms_norm_eps,
        )
        all_k = []
        all_v = []
        for attn in self._inference_manager_context_attn:
            qkv, _ = attn.qkv_proj(normed)
            k, v = _split_context_kv(qkv, attn)
            all_k.append(k)
            all_v.append(v)
        return torch.stack(all_k), torch.stack(all_v)

    cls._build_context_kv_buffers = build_buffers
    cls._project_context_kv = project
    cls._inference_manager_quantized_context_kv = True


if __name__ == "__main__":
    class _Attention:
        q_size = 2
        kv_size = 2
        num_kv_heads = 1
        head_dim = 2

    import torch

    qkv = torch.arange(6).view(1, 6)
    k, v = _split_context_kv(qkv, _Attention())
    assert k.flatten().tolist() == [2, 3]
    assert v.flatten().tolist() == [4, 5]
