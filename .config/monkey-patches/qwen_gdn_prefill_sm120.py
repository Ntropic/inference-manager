# PR: https://github.com/vllm-project/vllm/pull/50288; deviation: selector-only v0.27.1 port narrowed to SM120/CUDA>=13/head_dim==128 and omitting its cu_seqlens int64 cast.
"""Enable FlashInfer GDN prefill on SM120 with CUDA 13.

Runtime adaptation of https://github.com/vllm-project/vllm/pull/50288.
"""


def apply() -> None:
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as module

    original = module._resolve_gdn_prefill_backend

    def resolve(vllm_config):
        requested, selected = original(vllm_config)
        head_dim = getattr(
            vllm_config.model_config.hf_text_config,
            "linear_key_head_dim",
            None,
        )
        if (
            requested in ("auto", "flashinfer")
            and module.current_platform.is_cuda()
            and module.current_platform.is_device_capability_family(120)
            and module.current_platform.get_cuda_runtime_major() >= 13
            and head_dim == 128
        ):
            return requested, "flashinfer"
        return requested, selected

    module._resolve_gdn_prefill_backend = resolve
