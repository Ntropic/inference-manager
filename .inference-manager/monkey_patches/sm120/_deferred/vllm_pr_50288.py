"""Deferred, incomplete PR #50288 port: do not expose an apply() entrypoint.

Source: https://github.com/vllm-project/vllm/pull/50288
Reviewed head: 8275b36b9e734d8437893707aa79d216dfb1711c (closed).
Only the historical GDN routing fragment was ported; the rest of this umbrella
PR is not implemented here. Its shared NVFP4 work belongs to #46329.
"""
from functools import wraps

_MARKER = "_inference_manager_fa2_nvfp4"


# audit: purpose=patch.transform; effects=state; role=internal
def _patch_gdn_prefill() -> None:
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as module

    original = module._resolve_gdn_prefill_backend
    if getattr(original, _MARKER, False):
        return

    # audit: purpose=config.resolve; effects=gpu,unknown; role=callback
    @wraps(original)
    def resolve(vllm_config):
        requested, active = original(vllm_config)
        head_k_dim = getattr(
            vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
        )
        if (
            active == "triton"
            and requested in ("flashinfer", "auto")
            and module.current_platform.is_cuda()
            and module.current_platform.is_device_capability_family(120)
            and head_k_dim is not None
            and head_k_dim <= 128
        ):
            return requested, "flashinfer"
        return requested, active

    setattr(resolve, _MARKER, True)
    module._resolve_gdn_prefill_backend = resolve

