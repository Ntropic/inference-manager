# Source port: https://github.com/hikarioyama/vllm-nvfp4-kv-sm120/commit/f6156ee3b22b24885a52c02bdafb34a9c201fe86 with routing from PR https://github.com/vllm-project/vllm/pull/50288; deviations: retains vLLM's swizzled V scales and de-swizzles them in an isolated FlashInfer overlay, requires HND, and uses FA2 for both prefill and decode.
"""SM120 NVFP4 KV via FlashInfer FA2 prefill and decode.

Runtime adaptation of https://github.com/hikarioyama/vllm-nvfp4-kv-sm120
(commit f6156ee), with the phase routing from
https://github.com/vllm-project/vllm/pull/50288. Installed vLLM and
FlashInfer files are never modified.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import shutil
import tempfile
import textwrap
from functools import wraps
from pathlib import Path


_OLD_KERNEL = """      const size_t sf_gmem_offset =
          static_cast<size_t>(packed_block_iter < packed_kv_bound ? indices[page_iter] : 0) *
              sf_stride_page +
          kv_head_idx * sf_stride_h + entry_idx * sf_stride_n + sf_smem_col;

      // V SF must zero-fill out-of-bounds entries: compute_sfm_v reads SF for all CTA_TILE_KV rows
      // including padding, and 0 (softmax weight) * NaN (uninitialized SF) = NaN (IEEE 754).
      // K SF can use kNoFill since NaN K scores are replaced by -inf via logits_mask before
      // update_mdo_states, so they never reach the accumulator.
      constexpr auto fill_mode =
          produce_v ? cp_async::SharedMemFillMode::kFillZero : cp_async::SharedMemFillMode::kNoFill;
      cp_async::pred_load_32b<fill_mode>(reinterpret_cast<uint32_t*>(sf_smem + flat_byte),
                                         reinterpret_cast<const uint32_t*>(sf_ptr + sf_gmem_offset),
                                         in_bounds);"""

_NEW_KERNEL = """      // B2: K scales are linear. vLLM writes V scales in TRT-LLM's
      // four-token swizzle, so gather and de-swizzle them directly into smem.
      const size_t page_head_base =
          static_cast<size_t>(packed_block_iter < packed_kv_bound ? indices[page_iter] : 0) *
              sf_stride_page +
          kv_head_idx * sf_stride_h;

      if constexpr (produce_v) {
        static_assert(SF_COLS % 4 == 0,
                      "B2 V-SF de-swizzle requires HEAD_DIM_VO divisible by 64");
        uint32_t packed = 0;
        if (in_bounds) {
          constexpr uint32_t SF_GROUPS = SF_COLS / 4;
          const uint32_t a4 = entry_idx & ~3u;
          const uint32_t e = entry_idx & 3u;
          uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t dcol = sf_smem_col + j;
            const uint32_t swz_entry = a4 + dcol / SF_GROUPS;
            const uint32_t swz_sd = (dcol % SF_GROUPS) * 4 + e;
            pb[j] = sf_ptr[page_head_base + static_cast<size_t>(swz_entry) * sf_stride_n + swz_sd];
          }
        }
        *reinterpret_cast<uint32_t*>(sf_smem + flat_byte) = packed;
      } else {
        const size_t sf_gmem_offset =
            page_head_base + entry_idx * sf_stride_n + sf_smem_col;
        cp_async::pred_load_32b<cp_async::SharedMemFillMode::kNoFill>(
            reinterpret_cast<uint32_t*>(sf_smem + flat_byte),
            reinterpret_cast<const uint32_t*>(sf_ptr + sf_gmem_offset), in_bounds);
      }"""


def _patch_kernel(source: str) -> str:
    count = source.count(_OLD_KERNEL)
    if count != 1:
        raise RuntimeError(
            "NVFP4 B2 patch does not support this FlashInfer source: "
            f"expected one kernel pattern, found {count}"
        )
    return source.replace(_OLD_KERNEL, _NEW_KERNEL)


def _install_flashinfer_overlay() -> None:
    import flashinfer.jit.env as jit_env

    include = Path(jit_env.FLASHINFER_INCLUDE_DIR)
    header = include / "flashinfer/attention/prefill.cuh"
    source = header.read_text()
    patched = _patch_kernel(source)
    key = hashlib.sha256((source + _NEW_KERNEL).encode()).hexdigest()[:12]
    root = Path(__file__).resolve().parents[2] / "run" / f"flashinfer-nvfp4-b2-{key}"
    overlay = root / "include"
    target = overlay / "flashinfer/attention/prefill.cuh"

    if not target.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent))
        try:
            shutil.copytree(include, temporary / "include")
            (temporary / "include/flashinfer/attention/prefill.cuh").write_text(patched)
            try:
                os.replace(temporary, root)
            except FileExistsError:
                pass
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    # A separate cache makes the modified header part of a reproducible JIT build
    # without poisoning FlashInfer's normal cache.
    workspace = root / "jit"
    jit_env.FLASHINFER_INCLUDE_DIR = overlay
    jit_env.FLASHINFER_WORKSPACE_DIR = workspace
    jit_env.FLASHINFER_JIT_DIR = workspace / "cached_ops"
    jit_env.FLASHINFER_GEN_SRC_DIR = workspace / "generated"


def _rewrite(function, replacements):
    source = getattr(function, "_llm_control_patch_source", None)
    if source is None:
        source = textwrap.dedent(inspect.getsource(function))
    for old, new, expected in replacements:
        count = source.count(old)
        if count != expected:
            raise RuntimeError(
                "NVFP4 B2 patch does not support this vLLM source: "
                f"expected {expected} occurrence(s), found {count}: {old!r}"
            )
        source = source.replace(old, new)
    namespace = dict(function.__globals__)
    exec(source, namespace)
    replacement = namespace[function.__name__]
    replacement.__module__ = function.__module__
    replacement.__qualname__ = function.__qualname__
    replacement._llm_control_patch_source = source
    return replacement


def _required_kv_cache_layout(is_sm120: bool, original) -> str | None:
    return "HND" if is_sm120 else original()


def _install_vllm_wiring(module, fi_utils) -> None:
    backend = module.FlashInferBackend
    builder = module.FlashInferMetadataBuilder
    impl = module.FlashInferImpl
    if getattr(impl, "_llm_control_nvfp4_b2", False):
        return

    def is_sm120() -> bool:
        return module.current_platform.is_device_capability_family(120)

    def enabled() -> bool:
        config = module.get_current_vllm_config_or_none()
        return (
            is_sm120()
            and config is not None
            and config.cache_config is not None
            and config.cache_config.cache_dtype == "nvfp4"
        )

    original_trtllm = fi_utils.supports_trtllm_attention

    @wraps(original_trtllm)
    def supports_trtllm_attention(is_prefill: bool = False) -> bool:
        # NVFP4 on SM120 is served entirely by FA2. XQA/trtllm-gen cannot
        # consume this patched paged-cache representation.
        return False if enabled() else original_trtllm(is_prefill=is_prefill)

    fi_utils.supports_trtllm_attention = supports_trtllm_attention
    module.supports_trtllm_attention = supports_trtllm_attention
    module.can_use_trtllm_attention = fi_utils.can_use_trtllm_attention
    module.use_trtllm_attention = fi_utils.use_trtllm_attention

    original_dtype = backend.supports_kv_cache_dtype
    original_layout = backend.get_required_kv_cache_layout

    @classmethod
    def supports_kv_cache_dtype(cls, dtype):
        return True if dtype == "nvfp4" and is_sm120() else original_dtype(dtype)

    @classmethod
    def get_required_kv_cache_layout(cls):
        return _required_kv_cache_layout(is_sm120(), original_layout)

    backend.supports_kv_cache_dtype = supports_kv_cache_dtype
    backend.get_required_kv_cache_layout = get_required_kv_cache_layout

    original_init = builder.__init__

    @wraps(original_init)
    def builder_init(self, *args, **kwargs):
        old = module.supports_trtllm_attention
        if is_sm120():
            module.supports_trtllm_attention = lambda is_prefill=False: True
        try:
            original_init(self, *args, **kwargs)
        finally:
            module.supports_trtllm_attention = old
        if is_sm120() and self.is_kvcache_nvfp4:
            self.kv_cache_dtype = module.torch.uint8
            self.use_trtllm_decode_attention = False
            self.flashinfer_trtllm_api_decode_kernel = None

    original_q_dtype = builder.get_q_data_type

    @wraps(original_q_dtype)
    def get_q_data_type(self, is_prefill: bool):
        if is_sm120() and self.cache_dtype == "nvfp4":
            return self.model_config.dtype
        return original_q_dtype(self, is_prefill)

    builder.__init__ = builder_init
    builder.get_q_data_type = get_q_data_type

    original_cudagraph_support = builder.get_cudagraph_support

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        cache = getattr(vllm_config, "cache_config", None)
        dtype = getattr(cache, "cache_dtype", None)
        dtype = getattr(dtype, "value", dtype)
        if is_sm120() and dtype == "nvfp4":
            return module.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return original_cudagraph_support(vllm_config, kv_cache_spec)

    builder.get_cudagraph_support = get_cudagraph_support
    builder.build = _rewrite(
        builder.build,
        [
            (
                "FP8_DTYPE if self.is_kvcache_nvfp4 else self.model_config.dtype",
                "FP8_DTYPE if self.is_kvcache_nvfp4 "
                "and not current_platform.is_device_capability_family(120) "
                "else self.model_config.dtype",
                2,
            ),
        ],
    )
    backend_replacement = (
        '"fa2" if current_platform.is_device_capability_family(120) '
        'and self.is_kvcache_nvfp4 else "trtllm-gen" '
        'if self.is_kvcache_nvfp4 else "auto"'
    )
    builder._get_prefill_wrapper = _rewrite(
        builder._get_prefill_wrapper,
        [
            (
                '"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"',
                backend_replacement,
                1,
            )
        ],
    )
    builder._get_decode_wrapper = _rewrite(
        builder._get_decode_wrapper,
        [
            (
                '"trtllm-gen" if self.is_kvcache_nvfp4 else "auto"',
                backend_replacement,
                1,
            )
        ],
    )

    original_impl_init = impl.__init__

    @wraps(original_impl_init)
    def impl_init(self, *args, **kwargs):
        original_impl_init(self, *args, **kwargs)
        if is_sm120() and self.is_kvcache_nvfp4:
            self._nvfp4_fp8_out = None

    impl.__init__ = impl_init
    module.nvfp4_split_data_scale = module.torch._dynamo.disable(
        module.nvfp4_split_data_scale
    )
    impl.forward = _rewrite(
        impl.forward,
        [
            (
                "self.is_kvcache_nvfp4 and output.dtype != FP8_DTYPE",
                "self.is_kvcache_nvfp4 "
                "and not current_platform.is_device_capability_family(120) "
                "and output.dtype != FP8_DTYPE",
                4,
            ),
            (
                "nvfp4_kv_block_scales = (k_sf, v_sf)",
                "nvfp4_kv_block_scales = ("
                "k_sf.view(torch.float8_e4m3fn), "
                "v_sf.view(torch.float8_e4m3fn))",
                1,
            ),
            (
                "q_scale=layer._q_scale_float",
                "q_scale=(None if current_platform.is_device_capability_family(120) "
                "and self.is_kvcache_nvfp4 else layer._q_scale_float)",
                3,
            ),
        ],
    )
    # Deliberately retain upstream do_kv_cache_update: B2 consumes its swizzled V scales.
    impl._llm_control_nvfp4_b2 = True


def apply() -> None:
    _install_flashinfer_overlay()
    import vllm.utils.flashinfer as fi_utils
    import vllm.v1.attention.backends.flashinfer as module

    _install_vllm_wiring(module, fi_utils)


if __name__ == "__main__":
    assert _NEW_KERNEL in _patch_kernel("before\n" + _OLD_KERNEL + "\nafter")
