# No direct upstream PR; source port: https://github.com/fitmentcolubridae625/keys-vLLM.0.27-Qwen3.8-27B-ADay777Ablit-NVFP4-A4Q-NVFP4-KV-4M-KV-token-pool-MTP3-Single-DGX-Spark/commit/5d5ddf93403bfc096feae798ad64f014a25e44ee; deviates from https://github.com/flashinfer-ai/flashinfer/pull/3640 by using native NVFP4 QK only in paged FA2 prefill, retaining BF16 PV/output and XQA decode, and leaving explicit non-NVFP4 KV launches unpatched.
"""Native SM120 NVFP4 QK inside FlashInfer's mature paged FA2 prefill.

This is a source-overlay port of the A4Q design from
https://github.com/fitmentcolubridae625/keys-vLLm.0.27-Qwen3.8-27B-ADay777Ablit-NVFP4-A4Q-NVFP4-KV-4M-KV-token-pool-MTP3-Single-DGX-Spark
(commit 5d5ddf93403bfc096feae798ad64f014a25e44ee), including its two
documented fixes: dispatch must propagate USE_NVF4_QK and packed Q must be
viewed through its original 16-bit dtype. Installed packages are never edited.

The existing nvfp4_kv_sm120 patch supplies cache routing and V-scale layout.
This selectable replacement invokes it internally, then adds native QK only;
paging, packed GQA, split-KV, masking, online softmax, BF16 PV, and merging stay
on FlashInfer's optimized FA2 path. Decode remains the explicit XQA path.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import importlib.util
import inspect
import logging
import os
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path


NAME = "nvfp4_a4q_sm120"
ASSETS = Path(__file__).with_suffix("")
_LOG = logging.getLogger(__name__)

_ADDITIONAL_TENSORS = [
    "maybe_custom_mask",
    "maybe_mask_indptr",
    "maybe_alibi_slopes",
    "maybe_prefix_len_ptr",
    "maybe_token_pos_in_items_ptr",
    "maybe_max_item_len_ptr",
    "maybe_k_cache_sf",
    "maybe_v_cache_sf",
    "maybe_q_bf16",
    "maybe_q_packed",
    "maybe_q_sf",
]
_ADDITIONAL_DTYPES = [
    "uint8_t",
    "int32_t",
    "float",
    "uint32_t",
    "uint16_t",
    "uint16_t",
    "uint8_t",
    "uint8_t",
    "uint16_t",
    "uint8_t",
    "uint8_t",
]

_STATE = {
    "overlay": None,
    "specialization": None,
    "attention_library": None,
    "quantizer_library": None,
    "native_prefill_attempts": 0,
    "native_prefill_calls": 0,
    "decode_backend": "xqa",
    "q_quantization": "fused_up_to_4x_cta_work_else_same_ffi_prelaunch",
    "precision": {
        "qk_operands": "nvfp4_e2m1",
        "qk_accum": "float32",
        "softmax_state": "float32",
        "pv_operands": "bfloat16",
        "pv_accum": "float32",
        "output": "bfloat16",
    },
}
_ATTENTION_MODULES = {}


def _uses_nvfp4_kv_cache(argv: list[str]) -> bool:
    for index, arg in enumerate(argv):
        if arg == "--kv-cache-dtype":
            return index + 1 < len(argv) and argv[index + 1].lower() == "nvfp4"
        if arg.startswith("--kv-cache-dtype="):
            return arg.partition("=")[2].lower() == "nvfp4"
    return True
_QUANTIZER = None


def status() -> dict[str, object]:
    return dict(_STATE)


def _replace(source: str, old: str, new: str, *, count: int = 1) -> str:
    found = source.count(old)
    if found != count:
        raise RuntimeError(
            f"{NAME} does not support this source: expected {count} occurrence(s), "
            f"found {found}: {old[:100]!r}"
        )
    return source.replace(old, new)


def _replace_last(source: str, old: str, new: str, *, count: int) -> str:
    found = source.count(old)
    if found != count:
        raise RuntimeError(
            f"{NAME} does not support this source: expected {count} occurrence(s), "
            f"found {found}: {old[:100]!r}"
        )
    before, match, after = source.rpartition(old)
    assert match
    return before + new + after


_DENSE_K = """  if constexpr (KTraits::kDenseKFp4 && !produce_v) {
    constexpr uint32_t ROW_BYTES = KTraits::HEAD_DIM_QK / 2;
    constexpr uint32_t NUM_D_ITERS = NUM_MMA_D / (8 / sizeof(DType));
    uint8_t* dense_base = reinterpret_cast<uint8_t*>(smem_storage->k_smem);
    const uint32_t lane_col = lane_idx % 8;
    const uint32_t row0 = warp_idx * 4 + lane_idx / 8;
    uint32_t kv_idx = kv_idx_base + row0;
    static_assert(NUM_MMA_KV * 4 % NUM_WARPS_Q == 0);
#pragma unroll
    for (uint32_t i = 0; i < NUM_MMA_KV * 4 / NUM_WARPS_Q; ++i) {
      DType* gptr = kv_ptr + thr_local_kv_offset[i];
      const uint32_t row = row0 + i * NUM_WARPS * 4;
#pragma unroll
      for (uint32_t j = 0; j < NUM_D_ITERS; ++j) {
        const uint32_t logical_byte = j * 64 + lane_col * 8;
        const uint32_t smem_byte =
            sizeof(b128_t) *
                get_permuted_offset<SwizzleMode::k128B,
                                    ROW_BYTES / sizeof(b128_t)>(
                    row, logical_byte / sizeof(b128_t)) +
            logical_byte % sizeof(b128_t);
        cp_async::pred_load_128b_from_64b<cp_async::PrefetchMode::kPrefetch,
                                           fill_mode>(
            reinterpret_cast<DType*>(dense_base + smem_byte), gptr,
            kv_idx < kv_len);
        gptr += 4 * upcast_size<DType>();
      }
      kv_idx += NUM_WARPS * 4;
    }
    return;
  }
"""

_Q_LOAD = """      if constexpr (KTraits::USE_NVF4_QK) {
        static_assert(has_maybe_q_sf_v<Params>,
                      "USE_NVF4_QK requires maybe_q_sf");
        static_assert(has_maybe_q_bf16_v<Params>,
                      "USE_NVF4_QK requires maybe_q_bf16");
        static_assert(has_a4q_fuse_q_v<Params>,
                      "USE_NVF4_QK requires a4q_fuse_q");
        if (!params.a4q_fuse_q) {
          constexpr uint32_t Q_SF_COLS =
              KTraits::HEAD_DIM_QK / NVFP4_SF_VEC_SIZE;
          const uint32_t q_sf_stride_n = num_qo_heads * Q_SF_COLS;
          const uint8_t* q_sf_ptr_base =
              params.maybe_q_sf + q_indptr[request_idx] * q_sf_stride_n +
              (kv_head_idx * group_size) * Q_SF_COLS;
          load_q_packed_global_smem<KTraits>(
              qo_tile_idx * CTA_TILE_Q, qo_upper_bound, q_ptr_base, q_stride_n,
              q_stride_h, q_sf_ptr_base, q_sf_stride_n, group_size,
              reinterpret_cast<uint8_t*>(smem_storage.q_smem), tid);
          cp_async::commit_group();
        }
      } else {
        load_q_global_smem<KTraits>(qo_packed_idx_base, qo_upper_bound,
                                    q_ptr_base, q_stride_n, q_stride_h,
                                    group_size, &qo_smem, tid);
        cp_async::commit_group();
      }
"""

_FUSED_Q_AFTER_KV = """        cp_async::commit_group();
      }

      if constexpr (KTraits::USE_NVF4_QK) {
        if (params.a4q_fuse_q) {
          constexpr uint32_t BF16_Q_STRIDE_H = KTraits::HEAD_DIM_QK;
          const uint32_t bf16_q_stride_n = num_qo_heads * BF16_Q_STRIDE_H;
          const __nv_bfloat16* q_bf16_ptr_base =
              reinterpret_cast<const __nv_bfloat16*>(params.maybe_q_bf16) +
              q_indptr[request_idx] * bf16_q_stride_n +
              (kv_head_idx * group_size) * BF16_Q_STRIDE_H;
          quantize_q_global_smem<KTraits>(
              qo_tile_idx * CTA_TILE_Q, qo_upper_bound, q_bf16_ptr_base,
              bf16_q_stride_n, BF16_Q_STRIDE_H, group_size,
              reinterpret_cast<uint8_t*>(smem_storage.q_smem), tid);
        }
      }

      uint32_t num_iterations_prefix;
"""

_QK_BRANCH = """        if constexpr (KTraits::USE_NVF4_QK) {
          compute_qk_nvf4<KTraits>(
              reinterpret_cast<const uint8_t*>(smem_storage.q_smem),
              &k_smem,
              smem_storage.k_sf_smem_ptr(
                  get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                  16 * KTraits::NUM_MMA_D_QK),
              lane_idx, s_frag, tid);
        } else if constexpr (
            KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
            is_fp4_type_v<DTypeKV>) {
"""


def _patch_header(source: str) -> str:
    source = _replace(
        source,
        "DEFINE_HAS_MEMBER(maybe_v_cache_sf)\n",
        "DEFINE_HAS_MEMBER(maybe_v_cache_sf)\n"
        "DEFINE_HAS_MEMBER(maybe_q_bf16)\n"
        "DEFINE_HAS_MEMBER(a4q_fuse_q)\n"
        "DEFINE_HAS_MEMBER(maybe_q_sf)\n",
    )
    source = _replace(
        source,
        "          typename AttentionVariant_>\nstruct KernelTraits {\n"
        "  static constexpr uint32_t NUM_STAGES = 1;  // used for BatchAttention Template\n",
        "          typename AttentionVariant_, bool USE_NVF4_QK_ = false>\n"
        "struct KernelTraits {\n"
        "  static constexpr uint32_t NUM_STAGES = 1;  // used for BatchAttention Template\n"
        "  static constexpr bool USE_NVF4_QK = USE_NVF4_QK_;\n"
        "  static constexpr bool kDenseKFp4 =\n"
        "      USE_NVF4_QK_ && is_fp4_type_v<DTypeKV_>;\n",
    )
    source = _replace(
        source,
        "  // amount, while SMEM addressing remains unchanged.\n"
        "  constexpr bool IS_FP4 = is_fp4_type_v<DType>;\n"
        "  if constexpr (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B) {\n",
        "  // amount, while SMEM addressing remains unchanged.\n"
        "  constexpr bool IS_FP4 = is_fp4_type_v<DType>;\n" + _DENSE_K +
        "  if constexpr (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B) {\n",
    )
    source = _replace(
        source,
        "      const uint32_t sf_smem_col = flat_byte % SF_COLS;\n",
        "      const uint32_t sf_smem_col = flat_byte % SF_COLS;\n"
        "      constexpr uint32_t ROWS_PER_KV_WARP = KTraits::NUM_MMA_KV * 16;\n"
        "      const uint32_t sf_smem_byte =\n"
        "          KTraits::USE_NVF4_QK && !produce_v\n"
        "              ? (sf_smem_row / ROWS_PER_KV_WARP) *\n"
        "                        ROWS_PER_KV_WARP * SF_COLS +\n"
        "                    ((sf_smem_col / 4) * ROWS_PER_KV_WARP +\n"
        "                     sf_smem_row % ROWS_PER_KV_WARP) * 4\n"
        "              : flat_byte;\n",
        count=2,
    )
    source = _replace(
        source,
        "reinterpret_cast<uint32_t*>(sf_smem + flat_byte),\n",
        "reinterpret_cast<uint32_t*>(sf_smem + sf_smem_byte),\n",
        count=2,
    )
    source = _replace(
        source,
        "template <typename KTraits, bool REPACK_BF16 = false>\n"
        "__device__ __forceinline__ void compute_qk(\n",
        "#include <flashinfer/attention/nvfp4_a4q_qk_sm120.cuh>\n\n"
        "template <typename KTraits, bool REPACK_BF16 = false>\n"
        "__device__ __forceinline__ void compute_qk(\n",
    )
    source = _replace_last(
        source,
        "      load_q_global_smem<KTraits>(qo_packed_idx_base, qo_upper_bound, q_ptr_base, q_stride_n,\n"
        "                                  q_stride_h, group_size, &qo_smem, tid);\n\n"
        "      cp_async::commit_group();\n",
        _Q_LOAD,
        count=2,
    )
    source = _replace_last(
        source,
        "        if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&\n"
        "                      is_fp4_type_v<DTypeKV>) {\n",
        _QK_BRANCH,
        count=3,
    )
    source = _replace(
        source,
        "        cp_async::commit_group();\n"
        "      }\n\n"
        "      uint32_t num_iterations_prefix;\n",
        _FUSED_Q_AFTER_KV,
    )
    source = _replace_last(
        source,
        "          typename AttentionVariant, typename Params>\n"
        "cudaError_t BatchPrefillWithPagedKVCacheDispatched(Params params,",
        "          typename AttentionVariant, typename Params,\n"
        "          bool USE_NVF4_QK = false>\n"
        "cudaError_t BatchPrefillWithPagedKVCacheDispatched(Params params,",
        count=1,
    )
    source = _replace_last(
        source,
        "                         DTypeQKAccum, typename Params::IdType, AttentionVariant>;\n",
        "                         DTypeQKAccum, typename Params::IdType, AttentionVariant,\n"
        "                         USE_NVF4_QK>;\n",
        count=3,
    )
    return source


def _patch_batch_source(source: str) -> str:
    source = _replace(
        source,
        '#include "tvm_ffi_utils.h"\n',
        '#include "tvm_ffi_utils.h"\n'
        '#include <flashinfer/attention/nvfp4_q_quant_sm120.cuh>\n',
    )
    source = _replace(
        source,
        "          typename AttentionVariant, typename Params>\n"
        "cudaError_t BatchPrefillWithPagedKVCacheDispatched(Params params,",
        "          typename AttentionVariant, typename Params,\n"
        "          bool USE_NVF4_QK = false>\n"
        "cudaError_t BatchPrefillWithPagedKVCacheDispatched(Params params,",
    )
    source = _replace(
        source,
        "              PagedParams>(params, tmp_v, tmp_s, enable_pdl, stream);",
        "              PagedParams, USE_NVF4_QK>(params, tmp_v, tmp_s, enable_pdl, stream);",
    )
    source = _replace_last(
        source,
        "  const cudaStream_t stream = get_stream(float_workspace_buffer.device());\n\n"
        "  DISPATCH_context(\n",
        "  const cudaStream_t stream = get_stream(float_workspace_buffer.device());\n\n"
        "  if constexpr (USE_NVF4_QK) {\n"
        "    TVM_FFI_ICHECK(q.ndim() == 3 && q.size(2) == HEAD_DIM_QK);\n"
        "    if (!a4q_fuse_q) {\n"
        "      TVM_FFI_ICHECK(maybe_q_packed && maybe_q_sf)\n"
        "          << \"native NVFP4 QK requires Q data and scale buffers\";\n"
        "      const auto& packed = maybe_q_packed.value();\n"
        "      const auto& scales = maybe_q_sf.value();\n"
        "      TVM_FFI_ICHECK(packed.ndim() == 3 && packed.size(0) == q.size(0) &&\n"
        "                     packed.size(1) == q.size(1) &&\n"
        "                     packed.size(2) == HEAD_DIM_QK / 2);\n"
        "      TVM_FFI_ICHECK(scales.ndim() == 3 && scales.size(0) == q.size(0) &&\n"
        "                     scales.size(1) == q.size(1) &&\n"
        "                     scales.size(2) == HEAD_DIM_QK / 16);\n"
        "      const cudaError_t quant_status = launch_nvfp4_a4q_q_quant_bf16(\n"
        "          static_cast<const DTypeQ*>(q.data_ptr()),\n"
        "          static_cast<uint8_t*>(packed.data_ptr()),\n"
        "          static_cast<uint8_t*>(scales.data_ptr()),\n"
        "          q.size(0) * q.size(1), HEAD_DIM_QK, stream);\n"
        "      TVM_FFI_ICHECK(quant_status == cudaSuccess)\n"
        "          << \"NVFP4 Q quantization failed: \"\n"
        "          << cudaGetErrorString(quant_status);\n"
        "    }\n"
        "  }\n\n"
        "  DISPATCH_context(\n",
        count=2,
    )
    source = _replace_last(
        source,
        "        params.q = static_cast<DTypeQ*>(q.data_ptr());\n",
        "        params.q = USE_NVF4_QK && !a4q_fuse_q\n"
        "                       ? reinterpret_cast<DTypeQ*>(\n"
        "                             maybe_q_packed.value().data_ptr())\n"
        "                       : static_cast<DTypeQ*>(q.data_ptr());\n",
        count=2,
    )
    return _replace(
        source,
        "  const auto q_stride_n = q.stride(0);\n"
        "  const auto q_stride_h = q.stride(1);\n",
        "  const auto q_stride_n =\n"
        "      USE_NVF4_QK && !a4q_fuse_q\n"
        "          ? num_qo_heads * HEAD_DIM_QK / 2 / sizeof(DTypeQ)\n"
        "                    : q.stride(0);\n"
        "  const auto q_stride_h =\n"
        "      USE_NVF4_QK && !a4q_fuse_q\n"
        "          ? HEAD_DIM_QK / 2 / sizeof(DTypeQ)\n"
        "          : q.stride(1);\n",
    )


def _patch_config_template(source: str) -> str:
    return _replace(
        source,
        "constexpr auto USE_SLIDING_WINDOW = {{ use_sliding_window }};\n",
        "constexpr auto USE_SLIDING_WINDOW = {{ use_sliding_window }};\n"
        "constexpr bool USE_NVF4_QK = false;\n",
    )


def _patch_paged_template(source: str) -> str:
    return _replace(
        source,
        "    {{ variant_name }}, PagedParams>(PagedParams params,",
        "    {{ variant_name }}, PagedParams, USE_NVF4_QK>(PagedParams params,",
    )


def _load_baseline_patch():
    path = Path(__file__).with_name("nvfp4_kv_sm120.py")
    spec = importlib.util.spec_from_file_location(
        "_vllm_control_patch_nvfp4_kv_sm120_for_a4q", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the NVFP4 KV baseline patch")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import vllm.v1.attention.backends.flashinfer as flashinfer_backend

    if getattr(flashinfer_backend.FlashInferImpl, "_control_nvfp4_b2", False):
        return
    module.apply()


def _overlay_key(paths: list[Path]) -> str:
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(importlib.metadata.version("flashinfer-python").encode())
    digest.update(importlib.metadata.version("torch").encode())
    for path in [*paths, *sorted(ASSETS.iterdir())]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _install_overlay() -> str:
    import flashinfer.jit.env as jit_env

    include = Path(jit_env.FLASHINFER_INCLUDE_DIR)
    csrc = Path(jit_env.FLASHINFER_CSRC_DIR)
    inputs = [
        include / "flashinfer/attention/prefill.cuh",
        csrc / "batch_prefill.cu",
        csrc / "batch_prefill_customize_config.jinja",
        csrc / "batch_prefill_paged_kernel_inst.jinja",
    ]
    key = _overlay_key(inputs)
    root = Path(__file__).resolve().parents[2] / "run" / f"{NAME}-{key}"
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent))
        try:
            shutil.copytree(include, temporary / "include")
            shutil.copytree(csrc, temporary / "csrc")
            header = temporary / "include/flashinfer/attention/prefill.cuh"
            header.write_text(_patch_header(header.read_text()))
            shutil.copy2(
                ASSETS / "a4q_qk.cuh",
                temporary / "include/flashinfer/attention/nvfp4_a4q_qk_sm120.cuh",
            )
            shutil.copy2(
                ASSETS / "nvfp4_q_quant.cuh",
                temporary / "include/flashinfer/attention/nvfp4_q_quant_sm120.cuh",
            )
            batch = temporary / "csrc/batch_prefill.cu"
            batch.write_text(_patch_batch_source(batch.read_text()))
            config = temporary / "csrc/batch_prefill_customize_config.jinja"
            config.write_text(_patch_config_template(config.read_text()))
            paged = temporary / "csrc/batch_prefill_paged_kernel_inst.jinja"
            paged.write_text(_patch_paged_template(paged.read_text()))
            try:
                os.replace(temporary, root)
            except FileExistsError:
                pass
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    workspace = root / "jit"
    jit_env.FLASHINFER_INCLUDE_DIR = root / "include"
    jit_env.FLASHINFER_CSRC_DIR = root / "csrc"
    jit_env.FLASHINFER_WORKSPACE_DIR = workspace
    jit_env.FLASHINFER_JIT_DIR = workspace / "cached_ops"
    jit_env.FLASHINFER_GEN_SRC_DIR = workspace / "generated"
    _STATE["overlay"] = str(root)
    return key


def _sm120_flags(flags: list[str] | None, macro: str | None = None) -> list[str]:
    result = [
        flag
        for flag in (flags or [])
        if not flag.startswith(("-gencode", "--generate-code", "-arch="))
    ]
    result.append("-gencode=arch=compute_120f,code=sm_120f")
    if macro:
        result.append(macro)
    return result


def _quantizer_module():
    global _QUANTIZER
    if _QUANTIZER is not None:
        return _QUANTIZER
    import flashinfer.jit.env as jit_env
    from flashinfer.jit.core import gen_jit_spec

    spec = gen_jit_spec(
        f"{NAME}_q_quant",
        [ASSETS / "nvfp4_q_quant.cu"],
        extra_cuda_cflags=_sm120_flags(
            [
                "-DFLASHINFER_ENABLE_BF16",
                "-DFLASHINFER_ENABLE_F16",
                "--expt-relaxed-constexpr",
            ]
        ),
        extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
    )
    _QUANTIZER = spec.build_and_load()
    _STATE["quantizer_library"] = str(spec.get_library_path())
    return _QUANTIZER


def _quantize_q(q, buffers=None):
    import torch
    from tvm_ffi import use_torch_stream

    if q.dtype not in (torch.bfloat16, torch.float16) or q.shape[-1] != 256:
        raise RuntimeError(f"{NAME} requires BF16/FP16 D256 Q, got {q.dtype} {q.shape}")
    shape = q.shape
    flat = q.reshape(-1, 256).contiguous()
    rows = flat.shape[0]
    if (
        buffers is None
        or buffers[0].device != q.device
        or buffers[0].reshape(-1, 128).shape[0] < rows
    ):
        packed = torch.empty((rows, 128), dtype=torch.uint8, device=q.device)
        scales = torch.empty((rows, 16), dtype=torch.uint8, device=q.device)
    else:
        packed = buffers[0].reshape(-1, 128)[:rows]
        scales = buffers[1].reshape(-1, 16)[:rows]
    with use_torch_stream():
        _quantizer_module().nvfp4_q_quant(flat, packed, scales)
    return packed.reshape(*shape[:-1], 128), scales.reshape(*shape[:-1], 16)


def _q_buffers(q, buffers=None):
    import torch

    if q.dtype != torch.bfloat16 or q.shape[-1] != 256 or not q.is_contiguous():
        raise RuntimeError(f"{NAME} requires contiguous BF16 D256 Q, got {q.dtype} {q.shape}")
    shape = q.shape
    rows = q.numel() // 256
    if (
        buffers is None
        or buffers[0].device != q.device
        or buffers[0].reshape(-1, 128).shape[0] < rows
    ):
        packed = torch.empty((rows, 128), dtype=torch.uint8, device=q.device)
        scales = torch.empty((rows, 16), dtype=torch.uint8, device=q.device)
    else:
        packed = buffers[0].reshape(-1, 128)[:rows]
        scales = buffers[1].reshape(-1, 16)[:rows]
    return packed.reshape(*shape[:-1], 128), scales.reshape(*shape[:-1], 16)


def _attention_module(prefill, jit_modules, values: dict[str, object]):
    import torch

    key = (
        values["q_data_type"],
        values["o_data_type"],
        values["idtype"],
        values["causal"],
    )
    if key in _ATTENTION_MODULES:
        return _ATTENTION_MODULES[key]
    uri = (
        f"{NAME}_d256_{str(values['q_data_type']).replace('torch.', '')}_"
        f"{str(values['o_data_type']).replace('torch.', '')}_"
        f"{str(values['idtype']).replace('torch.', '')}_"
        f"causal_{int(bool(values['causal']))}"
    )
    variant = "DefaultAttention<use_custom_mask, false, false, false>"
    spec = jit_modules.gen_customize_batch_prefill_module(
        "fa2",
        uri,
        values["q_data_type"],
        torch.uint8,
        values["o_data_type"],
        values["idtype"],
        256,
        256,
        _ADDITIONAL_TENSORS,
        _ADDITIONAL_DTYPES,
        [
            "logits_soft_cap",
            "sm_scale",
            "rope_rcp_scale",
            "rope_rcp_theta",
            "token_pos_in_items_len",
            "a4q_fuse_q",
        ],
        ["double", "double", "double", "double", "int64_t", "bool"],
        variant,
        "#include<flashinfer/attention/variants.cuh>",
        pos_encoding_mode=0,
        use_sliding_window=False,
        use_logits_soft_cap=False,
        use_fp16_qk_reduction=False,
    )
    generated = Path(spec.sources[0]).parent
    config = generated / "batch_prefill_config.inc"
    config.write_text(
        _replace(
            config.read_text(),
            "constexpr bool USE_NVF4_QK = false;",
            "constexpr bool USE_NVF4_QK = true;",
        )
    )
    spec.extra_cuda_cflags = _sm120_flags(
        spec.extra_cuda_cflags, "-DFLASHINFER_ENABLE_NVF4_QK_MMA"
    )
    spec.sources.append(ASSETS / "nvfp4_q_quant.cu")
    raw = spec.build_and_load()
    module = prefill.get_batch_prefill_jit_module(uri, raw)
    _ATTENTION_MODULES[key] = module
    _STATE["attention_library"] = str(spec.get_library_path())
    return module


def _rewrite(function, replacements):
    function = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(function))
    for old, new, count in replacements:
        source = _replace(source, old, new, count=count)
    namespace = dict(function.__globals__)
    namespace["_control_nvfp4_a4q_q_buffers"] = _q_buffers
    namespace["_control_nvfp4_a4q_state"] = _STATE
    exec(source, namespace)
    replacement = namespace[function.__name__]
    replacement.__module__ = function.__module__
    replacement.__qualname__ = function.__qualname__
    return replacement


_RUN_QUANT = """        maybe_q_packed = None
        maybe_q_sf = None
        if getattr(self, "_control_nvfp4_a4q_sm120", False):
            if key_block_scales is None or value_block_scales is None:
                raise RuntimeError("nvfp4_a4q_sm120 requires NVFP4 K/V scale tensors")
            if not self._control_nvfp4_a4q_fuse_q:
                maybe_q_packed, maybe_q_sf = _control_nvfp4_a4q_q_buffers(
                    q, getattr(self, "_control_nvfp4_a4q_q_buffers", None)
                )
                self._control_nvfp4_a4q_q_buffers = (maybe_q_packed, maybe_q_sf)
            _control_nvfp4_a4q_state["native_prefill_attempts"] += 1

"""

_RUN_SUCCEEDED = """        self._cached_module.paged_run(*run_args)
        if getattr(self, "_control_nvfp4_a4q_sm120", False):
            _control_nvfp4_a4q_state["native_prefill_calls"] += 1
"""

_RUN_BUFFERS_OLD = """                        "maybe_alibi_slopes": lambda: _get_cache_alibi_slopes_buf(
                            q.shape[1], q.device
                        ),
"""

_RUN_BUFFERS_NEW = _RUN_BUFFERS_OLD + """                        "maybe_prefix_len_ptr": self._prefix_len_ptr,
                        "maybe_token_pos_in_items_ptr": self._token_pos_in_items_ptr,
                        "maybe_max_item_len_ptr": self._max_item_len_ptr,
                        "maybe_k_cache_sf": key_block_scales,
                        "maybe_v_cache_sf": value_block_scales,
                        "maybe_q_bf16": q,
                        "maybe_q_packed": maybe_q_packed,
                        "maybe_q_sf": maybe_q_sf,
"""

_RUN_SCALARS = """            if getattr(self, "_control_nvfp4_a4q_sm120", False):
                run_args.extend(
                    [
                        logits_soft_cap,
                        sm_scale,
                        1.0 / rope_scale,
                        1.0 / rope_theta,
                        self._token_pos_in_items_len,
                        self._control_nvfp4_a4q_fuse_q,
                    ]
                )
"""

_RUN_SCALARS_ANCHOR = """                )
            )
        else:
"""

def _install_python_wiring() -> None:
    import torch
    import flashinfer.jit.attention.modules as jit_modules
    import flashinfer.prefill as prefill

    cls = prefill.BatchPrefillWithPagedKVCacheWrapper
    if getattr(cls, "_control_nvfp4_a4q_installed", False):
        return
    original_plan = cls.plan
    signature = inspect.signature(original_plan)

    @functools.wraps(original_plan)
    def plan(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        kv_dtype = values["kv_data_type"] or values["q_data_type"]
        kv_dtype = prefill.canonicalize_torch_dtype(kv_dtype)
        if kv_dtype == torch.uint8:
            q_dtype = prefill.canonicalize_torch_dtype(values["q_data_type"])
            o_dtype = prefill.canonicalize_torch_dtype(
                values["o_data_type"] or q_dtype
            )
            head_vo = values["head_dim_vo"] or values["head_dim_qk"]
            capability = torch.cuda.get_device_capability(self.device)
            supported = {
                "backend": self._backend,
                "capability": capability,
                "q_dtype": q_dtype,
                "o_dtype": o_dtype,
                "head_dim_qk": values["head_dim_qk"],
                "head_dim_vo": head_vo,
                "pos_encoding_mode": values["pos_encoding_mode"],
                "window_left": values["window_left"],
                "logits_soft_cap": values["logits_soft_cap"] or 0.0,
                "use_fp16_qk_reduction": values["use_fp16_qk_reduction"],
            }
            if supported != {
                "backend": "fa2",
                "capability": (12, 0),
                "q_dtype": torch.bfloat16,
                "o_dtype": torch.bfloat16,
                "head_dim_qk": 256,
                "head_dim_vo": 256,
                "pos_encoding_mode": "NONE",
                "window_left": -1,
                "logits_soft_cap": 0.0,
                "use_fp16_qk_reduction": False,
            }:
                raise RuntimeError(f"unsupported {NAME} specialization: {supported}")
            module_values = {
                "q_data_type": q_dtype,
                "o_data_type": o_dtype,
                "idtype": values["paged_kv_indptr"].dtype,
                "causal": values["causal"],
            }
            self._jit_module = _attention_module(prefill, jit_modules, module_values)
            self._jit_additional_tensor_names = list(_ADDITIONAL_TENSORS)
            self._control_nvfp4_a4q_sm120 = True
            _STATE["specialization"] = {
                "sm": "120f",
                "q": "bfloat16",
                "kv": "nvfp4",
                "head_dim": 256,
                "phase": "prefill",
                "causal": bool(values["causal"]),
            }
        result = original_plan(self, *args, **kwargs)
        if getattr(self, "_control_nvfp4_a4q_sm120", False):
            plan = self._plan_info
            fused_rows = plan[0] * plan[3] * values["num_kv_heads"]
            unique_rows = plan[1] * values["num_qo_heads"]
            self._control_nvfp4_a4q_fuse_q = (
                not bool(plan[13]) and fused_rows <= 4 * unique_rows
            )
        return result

    cls.plan = plan
    cls.begin_forward = plan
    cls.run = _rewrite(
        cls.run,
        [
            (
                "        run_args = [\n",
                _RUN_QUANT + "        run_args = [\n",
                1,
            ),
            (_RUN_BUFFERS_OLD, _RUN_BUFFERS_NEW, 1),
            (
                _RUN_SCALARS_ANCHOR,
                "                )\n            )\n" + _RUN_SCALARS + "        else:\n",
                1,
            ),
            (
                "        self._cached_module.paged_run(*run_args)\n",
                _RUN_SUCCEEDED,
                1,
            ),
        ],
    )
    cls.run_return_lse = functools.partialmethod(cls.run, return_lse=True)
    cls._control_nvfp4_a4q_installed = True
    prefill.nvfp4_a4q_sm120_status = status


def apply() -> None:
    if not _uses_nvfp4_kv_cache(sys.argv):
        _LOG.info("NVFP4 A4Q SM120 skipped for non-NVFP4 KV cache")
        return

    import flashinfer.prefill as prefill

    if getattr(
        prefill.BatchPrefillWithPagedKVCacheWrapper,
        "_control_nvfp4_a4q_installed",
        False,
    ):
        return
    _load_baseline_patch()
    key = _install_overlay()
    _install_python_wiring()
    _LOG.info(
        "NVFP4 A4Q SM120 enabled: native NVFP4 QK/FP32 accumulate, "
        "FP32 softmax, BF16 PV/FP32 accumulate and BF16 output "
        "(overlay=%s, decode=XQA)",
        key,
    )


if __name__ == "__main__":
    assert "compute_qk_nvf4" in (ASSETS / "a4q_qk.cuh").read_text()
    assert "nvfp4_q_quant" in (ASSETS / "nvfp4_q_quant.cu").read_text()
