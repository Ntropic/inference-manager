"""Opt-in SM120 NVFP4 XQA decode from the first commit of vLLM #53543.

The later isolated-stream experiment is deliberately omitted.  This composes
with ``nvfp4_kv_sm120`` and passes packed data and scale caches separately.
"""

from __future__ import annotations

import inspect
from functools import partial, wraps

from ..._rewrite import rewrite_function


NAME = "nvfp4_xqa_decode"
_rewrite = partial(rewrite_function, name=NAME)
PATCH_VERSION = "1"
TARGET_PACKAGES = {"vllm": "0.28.0"}
_BASE_MARKER = "_inference_manager_fa2_nvfp4"
_MARKER = "_inference_manager_nvfp4_xqa_decode"


# audit: purpose=patch.apply; effects=filesystem,state,unknown; role=callback
def apply() -> None:
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    import vllm.v1.attention.backends.flashinfer as module

    builder = module.FlashInferMetadataBuilder
    impl = module.FlashInferImpl
    if getattr(impl, _MARKER, False):
        return
    if not getattr(impl, _BASE_MARKER, False):
        raise RuntimeError(f"{NAME} requires nvfp4_kv_sm120 to be applied first")
    if "kv_cache_sf" not in inspect.signature(
        xqa_batch_decode_with_kv_cache
    ).parameters:
        raise RuntimeError(f"{NAME} requires FlashInfer XQA NVFP4 scale support")

    original_init = builder.__init__

    # audit: purpose=patch.transform; effects=state,gpu,unknown; role=callback
    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not getattr(self, "use_fa2_nvfp4_kv", False):
            return
        if self.use_dcp:
            raise RuntimeError("NVFP4 XQA decode does not support DCP")
        kernel = self._get_flashinfer_trtllm_api_decode_kernel()
        if kernel != module.FlashInferDecodeKernel.XQA:
            raise RuntimeError("NVFP4 XQA decode requires the SM120 XQA kernel")
        self.q_data_type_decode = self.model_config.dtype
        self.use_trtllm_decode_attention = True
        self.flashinfer_trtllm_api_decode_kernel = kernel
        self.use_dedicated_xqa = True
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    builder.__init__ = init

    forced_cg = builder.get_cudagraph_support
    forced_cg_func = getattr(forced_cg, "__func__", forced_cg)
    native_cg = getattr(forced_cg_func, "_inference_manager_original", None)
    if native_cg is None:
        raise RuntimeError(f"{NAME} cannot recover the native cudagraph policy")

    # audit: purpose=config.resolve; effects=gpu,unknown; role=callback
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        cache = getattr(vllm_config, "cache_config", None)
        dtype = getattr(getattr(cache, "cache_dtype", None), "value", None)
        if dtype is None:
            dtype = getattr(cache, "cache_dtype", None)
        if (
            module.current_platform.is_device_capability_family(120)
            and dtype == "nvfp4"
        ):
            return native_cg(vllm_config, kv_cache_spec)
        return forced_cg(vllm_config, kv_cache_spec)

    builder.get_cudagraph_support = classmethod(get_cudagraph_support)

    impl.forward = _rewrite(
        impl.forward,
        [
            (
                "        assert not self.is_kvcache_nvfp4\n",
                "",
                1,
            ),
            (
                "                    kv_cache=kv_cache_tuple,\n",
                "                    kv_cache=(\n"
                "                        nvfp4_kv_data\n"
                "                        if self.is_kvcache_nvfp4\n"
                "                        else kv_cache_tuple\n"
                "                    ),\n",
                1,
            ),
            (
                "                    q_cu_seq_lens=attn_metadata.decode.q_cu_seq_lens,\n"
                "                )\n",
                "                    q_cu_seq_lens=attn_metadata.decode.q_cu_seq_lens,\n"
                "                    kv_cache_sf=(\n"
                "                        nvfp4_kv_block_scales\n"
                "                        if self.is_kvcache_nvfp4\n"
                "                        else None\n"
                "                    ),\n"
                "                )\n",
                1,
            ),
        ],
    )
    setattr(impl, _MARKER, True)
