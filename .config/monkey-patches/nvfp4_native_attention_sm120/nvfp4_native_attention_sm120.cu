// Strict SM120 paged-NVFP4 attention ABI plus a correctness-only reference.
//
// This compile unit intentionally owns no Python/configuration policy.  It
// exposes the smallest TVM-FFI ABI needed by the runtime overlay.  The required
// prefill/decode entry points launch the native SM120 block-scaled MMA kernel.
// reference_prefill/reference_decode consume vLLM's zero-copy HND views
// directly, but are validation-only and must never be selected at runtime.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/float8.h>
#include <flashinfer/math.cuh>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#include <cmath>
#include <cstdint>

#include "dlpack/dlpack.h"
#include "native_warp.cuh"

namespace ffi = tvm::ffi;
using ffi::Array;
using ffi::TensorView;

namespace flashinfer::nvfp4_native_attention_sm120 {
namespace {

#if !defined(NATIVE_HEAD_DIM) || !defined(NATIVE_NUM_Q_HEADS) || \
    !defined(NATIVE_NUM_KV_HEADS) || !defined(NATIVE_PAGE_SIZE)
#error "native attention specialization macros are required"
#endif

constexpr int kHeadDim = NATIVE_HEAD_DIM;
constexpr int kPackedHeadDim = kHeadDim / 2;
constexpr int kScaleCols = kHeadDim / 16;
constexpr int kNumQHeads = NATIVE_NUM_Q_HEADS;
constexpr int kNumKVHeads = NATIVE_NUM_KV_HEADS;
constexpr int kGroupSize = kNumQHeads / kNumKVHeads;
constexpr int kPageSize = NATIVE_PAGE_SIZE;
constexpr int kThreads = kHeadDim;
constexpr float kLog2E = 1.4426950408889634f;

static_assert(kHeadDim == 256 && kNumQHeads == 24 && kNumKVHeads == 4 &&
              kPageSize == 32 && kGroupSize == 6,
              "only the Qwen D256/H24/KV4/GQA6/page32 specialization is implemented");

constexpr DLDataType kUInt8 = DLDataType{kDLUInt, 8, 1};
constexpr DLDataType kInt32 = DLDataType{kDLInt, 32, 1};
constexpr DLDataType kFloat32 = DLDataType{kDLFloat, 32, 1};
constexpr DLDataType kBFloat16 = DLDataType{kDLBfloat, 16, 1};
constexpr DLDataType kFloat8E4M3 = DLDataType{kDLFloat8_e4m3fn, 8, 1};

struct CacheView {
  const uint8_t* data;
  int64_t stride_page;
  int64_t stride_head;
  int64_t stride_token;
};

struct ScaleView {
  const uint8_t* data;
  int64_t stride_page;
  int64_t stride_head;
  int64_t stride_token;
};

struct AttentionParams {
  const __nv_bfloat16* q;
  __nv_bfloat16* out;
  float* lse;
  float* partial_out;
  float* partial_lse;
  int64_t q_stride_token;
  int64_t q_stride_head;
  int64_t out_stride_token;
  int64_t out_stride_head;
  int64_t lse_stride_token;
  CacheView k;
  CacheView v;
  ScaleView k_sf;
  ScaleView v_sf;
  const int32_t* q_indptr;
  const int32_t* kv_indptr;
  const int32_t* kv_indices;
  const int32_t* kv_last_page_len;
  const int32_t* split_counts;
  int32_t batch_size;
  int32_t num_q_tokens;
  float qk_scale;
  float v_scale;
};

__device__ __forceinline__ float decode_e2m1(uint8_t code) {
  float magnitude;
  switch (code & 0x7) {
    case 0:
      magnitude = 0.0f;
      break;
    case 1:
      magnitude = 0.5f;
      break;
    case 2:
      magnitude = 1.0f;
      break;
    case 3:
      magnitude = 1.5f;
      break;
    case 4:
      magnitude = 2.0f;
      break;
    case 5:
      magnitude = 3.0f;
      break;
    case 6:
      magnitude = 4.0f;
      break;
    default:
      magnitude = 6.0f;
      break;
  }
  return (code & 0x8) ? -magnitude : magnitude;
}

__device__ __forceinline__ float decode_ue4m3(uint8_t bits) {
  cutlass::float_ue4m3_t value;
  value.storage = bits;
  return static_cast<float>(value);
}

__device__ __forceinline__ int find_request(const int32_t* indptr, int batch_size,
                                             int q_idx) {
  int lo = 0;
  int hi = batch_size;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (indptr[mid] <= q_idx) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ float load_fp4(const CacheView& view, int page, int head,
                                          int token, int dim) {
  const int64_t offset = static_cast<int64_t>(page) * view.stride_page +
                         static_cast<int64_t>(head) * view.stride_head +
                         static_cast<int64_t>(token) * view.stride_token + (dim >> 1);
  const uint8_t packed = view.data[offset];
  return decode_e2m1((dim & 1) ? packed >> 4 : packed & 0xf);
}

__device__ __forceinline__ float load_k_scale(const ScaleView& view, int page, int head,
                                              int token, int scale_col) {
  const int64_t offset = static_cast<int64_t>(page) * view.stride_page +
                         static_cast<int64_t>(head) * view.stride_head +
                         static_cast<int64_t>(token) * view.stride_token + scale_col;
  return decode_ue4m3(view.data[offset]);
}

// TensorRT-LLM/XQA stores V scale factors with a four-token B2 swizzle.  K
// scale factors are linear.  This is the inverse mapping used by the existing
// FlashInfer prefill overlay.
__device__ __forceinline__ float load_v_scale(const ScaleView& view, int page, int head,
                                              int token, int scale_col) {
  constexpr int kGroups = kScaleCols / 4;
  const int swizzled_token = (token & ~3) + scale_col / kGroups;
  const int swizzled_col = (scale_col % kGroups) * 4 + (token & 3);
  const int64_t offset = static_cast<int64_t>(page) * view.stride_page +
                         static_cast<int64_t>(head) * view.stride_head +
                         static_cast<int64_t>(swizzled_token) * view.stride_token +
                         swizzled_col;
  return decode_ue4m3(view.data[offset]);
}

__device__ __forceinline__ void reduce_six(float (&values)[kGroupSize],
                                            float* warp_sums, float* scores) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int h = 0; h < kGroupSize; ++h) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      values[h] += __shfl_down_sync(0xffffffff, values[h], delta);
    }
    if (lane == 0) {
      warp_sums[h * 8 + warp] = values[h];
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int h = 0; h < kGroupSize; ++h) {
      float sum = lane < 8 ? warp_sums[h * 8 + lane] : 0.0f;
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, delta);
      }
      if (lane == 0) {
        scores[h] = sum;
      }
    }
  }
  __syncthreads();
}

template <bool Decode>
__global__ __launch_bounds__(kThreads, 1) void reference_paged_attention_kernel(AttentionParams p) {
  const int q_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int dim = threadIdx.x;

  int request;
  int q_local;
  int q_len;
  if constexpr (Decode) {
    request = q_idx;
    q_local = 0;
    q_len = 1;
  } else {
    request = find_request(p.q_indptr, p.batch_size, q_idx);
    q_local = q_idx - p.q_indptr[request];
    q_len = p.q_indptr[request + 1] - p.q_indptr[request];
  }

  const int page_begin = p.kv_indptr[request];
  const int page_end = p.kv_indptr[request + 1];
  const int num_pages = page_end - page_begin;
  const int kv_len = num_pages > 0
                         ? (num_pages - 1) * kPageSize + p.kv_last_page_len[request]
                         : 0;
  const int visible_kv = Decode ? kv_len : max(0, min(kv_len, kv_len - q_len + q_local + 1));

  float q_value[kGroupSize];
  float output[kGroupSize] = {};
  float row_max[kGroupSize];
  float row_sum[kGroupSize] = {};
#pragma unroll
  for (int h = 0; h < kGroupSize; ++h) {
    const int q_head = kv_head * kGroupSize + h;
    q_value[h] = __bfloat162float(
        p.q[static_cast<int64_t>(q_idx) * p.q_stride_token +
            static_cast<int64_t>(q_head) * p.q_stride_head + dim]);
    row_max[h] = -INFINITY;
  }

  __shared__ float warp_sums[kGroupSize * 8];
  __shared__ float scores[kGroupSize];

  for (int logical_token = 0; logical_token < visible_kv; ++logical_token) {
    const int page_slot = page_begin + logical_token / kPageSize;
    const int page = p.kv_indices[page_slot];
    const int token = logical_token % kPageSize;
    const float k_value =
        load_fp4(p.k, page, kv_head, token, dim) *
        load_k_scale(p.k_sf, page, kv_head, token, dim / 16);

    float products[kGroupSize];
#pragma unroll
    for (int h = 0; h < kGroupSize; ++h) {
      products[h] = q_value[h] * k_value;
    }
    reduce_six(products, warp_sums, scores);

    const float v_value =
        load_fp4(p.v, page, kv_head, token, dim) *
        load_v_scale(p.v_sf, page, kv_head, token, dim / 16) * p.v_scale;
#pragma unroll
    for (int h = 0; h < kGroupSize; ++h) {
      const float score = scores[h] * p.qk_scale;
      const float next_max = fmaxf(row_max[h], score);
      const float old_weight = row_sum[h] == 0.0f
                                   ? 0.0f
                                   : flashinfer::math::ptx_exp2((row_max[h] - next_max) * kLog2E);
      const float new_weight = flashinfer::math::ptx_exp2((score - next_max) * kLog2E);
      output[h] = output[h] * old_weight + v_value * new_weight;
      row_sum[h] = row_sum[h] * old_weight + new_weight;
      row_max[h] = next_max;
    }
  }

#pragma unroll
  for (int h = 0; h < kGroupSize; ++h) {
    const int q_head = kv_head * kGroupSize + h;
    const int64_t out_offset = static_cast<int64_t>(q_idx) * p.out_stride_token +
                               static_cast<int64_t>(q_head) * p.out_stride_head + dim;
    p.out[out_offset] = __float2bfloat16_rn(row_sum[h] > 0.0f ? output[h] / row_sum[h] : 0.0f);
    if (dim == 0) {
      p.lse[static_cast<int64_t>(q_idx) * p.lse_stride_token + q_head] =
          row_sum[h] > 0.0f ? row_max[h] + logf(row_sum[h]) : -INFINITY;
    }
  }
}

#define CHECK_CUDA(x) \
  TVM_FFI_ICHECK_EQ((x).device().device_type, kDLCUDA) << #x " must be a CUDA tensor"
#define CHECK_CONTIGUOUS(x) TVM_FFI_ICHECK((x).IsContiguous()) << #x " must be contiguous"
#define CHECK_DIM(x, d) TVM_FFI_ICHECK_EQ((x).ndim(), (d)) << #x " must be " #d "D"

void check_same_device(TensorView ref, TensorView value, const char* name) {
  TVM_FFI_ICHECK_EQ(ref.device().device_type, value.device().device_type)
      << name << " must be on the same device as q";
  TVM_FFI_ICHECK_EQ(ref.device().device_id, value.device().device_id)
      << name << " must be on the same device as q";
}

void check_metadata(TensorView q, TensorView value, const char* name, int64_t size) {
  CHECK_CUDA(value);
  CHECK_CONTIGUOUS(value);
  TVM_FFI_ICHECK_EQ(value.dtype(), kInt32) << name << " must be int32";
  TVM_FFI_ICHECK_EQ(value.ndim(), 1) << name << " must be 1D";
  TVM_FFI_ICHECK_EQ(value.size(0), size) << name << " has the wrong length";
  check_same_device(q, value, name);
}

void check_cache_data(TensorView q, TensorView value, const char* name, int64_t num_pages) {
  CHECK_CUDA(value);
  TVM_FFI_ICHECK_EQ(value.dtype(), kUInt8) << name << " must be uint8 packed E2M1";
  TVM_FFI_ICHECK_EQ(value.ndim(), 4) << name << " must be 4D HND";
  TVM_FFI_ICHECK_EQ(value.size(0), num_pages);
  TVM_FFI_ICHECK_EQ(value.size(1), kNumKVHeads);
  TVM_FFI_ICHECK_EQ(value.size(2), kPageSize);
  TVM_FFI_ICHECK_EQ(value.size(3), kPackedHeadDim);
  TVM_FFI_ICHECK_EQ(value.stride(3), 1) << name << " packed dimension must be contiguous";
  TVM_FFI_ICHECK_EQ(value.stride(2), kPackedHeadDim)
      << name << " must use HND token-major storage";
  TVM_FFI_ICHECK_EQ(value.stride(1), kPageSize * kPackedHeadDim)
      << name << " must use HND head-major storage";
  check_same_device(q, value, name);
}

void check_cache_scale(TensorView q, TensorView value, const char* name, int64_t num_pages) {
  CHECK_CUDA(value);
  TVM_FFI_ICHECK_EQ(value.dtype(), kFloat8E4M3) << name << " must be float8_e4m3fn";
  TVM_FFI_ICHECK_EQ(value.ndim(), 4) << name << " must be 4D HND";
  TVM_FFI_ICHECK_EQ(value.size(0), num_pages);
  TVM_FFI_ICHECK_EQ(value.size(1), kNumKVHeads);
  TVM_FFI_ICHECK_EQ(value.size(2), kPageSize);
  TVM_FFI_ICHECK_EQ(value.size(3), kScaleCols);
  TVM_FFI_ICHECK_EQ(value.stride(3), 1) << name << " scale columns must be contiguous";
  TVM_FFI_ICHECK_EQ(value.stride(2), kScaleCols)
      << name << " must use HND token-major storage";
  TVM_FFI_ICHECK_EQ(value.stride(1), kPageSize * kScaleCols)
      << name << " must use HND head-major storage";
  check_same_device(q, value, name);
}

void check_decode_scratch(TensorView q, TensorView partial_out,
                          TensorView partial_lse) {
  CHECK_CUDA(partial_out);
  CHECK_CONTIGUOUS(partial_out);
  CHECK_DIM(partial_out, 4);
  TVM_FFI_ICHECK_EQ(partial_out.dtype(), kFloat32)
      << "partial_out must be float32";
  TVM_FFI_ICHECK_EQ(partial_out.size(0), q.size(0));
  TVM_FFI_ICHECK_EQ(partial_out.size(1), kNumQHeads);
  TVM_FFI_ICHECK_EQ(partial_out.size(2), native_warp::kDecodeSplits);
  TVM_FFI_ICHECK_EQ(partial_out.size(3), kHeadDim);
  check_same_device(q, partial_out, "partial_out");

  CHECK_CUDA(partial_lse);
  CHECK_CONTIGUOUS(partial_lse);
  CHECK_DIM(partial_lse, 3);
  TVM_FFI_ICHECK_EQ(partial_lse.dtype(), kFloat32)
      << "partial_lse must be float32";
  TVM_FFI_ICHECK_EQ(partial_lse.size(0), q.size(0));
  TVM_FFI_ICHECK_EQ(partial_lse.size(1), kNumQHeads);
  TVM_FFI_ICHECK_EQ(partial_lse.size(2), native_warp::kDecodeSplits);
  check_same_device(q, partial_lse, "partial_lse");
}

AttentionParams check_common(TensorView q, TensorView k_data, TensorView v_data,
                             TensorView k_sf, TensorView v_sf, TensorView kv_indptr,
                             TensorView kv_indices, TensorView kv_last_page_len, TensorView out,
                             TensorView lse, double sm_scale, double k_scale, double v_scale,
                             bool decode) {
  CHECK_CUDA(q);
  CHECK_CONTIGUOUS(q);
  CHECK_CUDA(out);
  CHECK_CONTIGUOUS(out);
  CHECK_CUDA(lse);
  CHECK_CONTIGUOUS(lse);
  CHECK_DIM(q, 3);
  CHECK_DIM(out, 3);
  CHECK_DIM(lse, 2);
  TVM_FFI_ICHECK_EQ(q.dtype(), kBFloat16) << "q must be bfloat16";
  TVM_FFI_ICHECK_EQ(out.dtype(), kBFloat16) << "out must be bfloat16";
  TVM_FFI_ICHECK_EQ(lse.dtype(), kFloat32) << "lse must be float32";
  TVM_FFI_ICHECK_EQ(q.size(1), kNumQHeads);
  TVM_FFI_ICHECK_EQ(q.size(2), kHeadDim);
  TVM_FFI_ICHECK_EQ(out.size(0), q.size(0));
  TVM_FFI_ICHECK_EQ(out.size(1), kNumQHeads);
  TVM_FFI_ICHECK_EQ(out.size(2), kHeadDim);
  TVM_FFI_ICHECK_EQ(lse.size(0), q.size(0));
  TVM_FFI_ICHECK_EQ(lse.size(1), kNumQHeads);
  check_same_device(q, out, "out");
  check_same_device(q, lse, "lse");

  const int64_t batch_size = kv_last_page_len.size(0);
  TVM_FFI_ICHECK(!decode || q.size(0) == batch_size)
      << "decode requires exactly one query token per request";
  check_metadata(q, kv_indptr, "kv_indptr", batch_size + 1);
  check_metadata(q, kv_last_page_len, "kv_last_page_len", batch_size);
  CHECK_CUDA(kv_indices);
  CHECK_CONTIGUOUS(kv_indices);
  TVM_FFI_ICHECK_EQ(kv_indices.dtype(), kInt32) << "kv_indices must be int32";
  TVM_FFI_ICHECK_EQ(kv_indices.ndim(), 1) << "kv_indices must be 1D";
  check_same_device(q, kv_indices, "kv_indices");

  const int64_t num_pages = k_data.size(0);
  check_cache_data(q, k_data, "k_data", num_pages);
  check_cache_data(q, v_data, "v_data", num_pages);
  check_cache_scale(q, k_sf, "k_sf", num_pages);
  check_cache_scale(q, v_sf, "v_sf", num_pages);

  TVM_FFI_ICHECK(std::isfinite(sm_scale) && sm_scale > 0.0) << "sm_scale must be finite and > 0";
  TVM_FFI_ICHECK(std::isfinite(k_scale) && k_scale > 0.0) << "k_scale must be finite and > 0";
  TVM_FFI_ICHECK(std::isfinite(v_scale) && v_scale > 0.0) << "v_scale must be finite and > 0";
  TVM_FFI_ICHECK_LE(q.size(0), static_cast<int64_t>(INT32_MAX));
  TVM_FFI_ICHECK_LE(batch_size, static_cast<int64_t>(INT32_MAX));

  return {
      static_cast<const __nv_bfloat16*>(q.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<float*>(lse.data_ptr()),
      nullptr,
      nullptr,
      q.stride(0),
      q.stride(1),
      out.stride(0),
      out.stride(1),
      lse.stride(0),
      {static_cast<const uint8_t*>(k_data.data_ptr()), k_data.stride(0), k_data.stride(1),
       k_data.stride(2)},
      {static_cast<const uint8_t*>(v_data.data_ptr()), v_data.stride(0), v_data.stride(1),
       v_data.stride(2)},
      {static_cast<const uint8_t*>(k_sf.data_ptr()), k_sf.stride(0), k_sf.stride(1),
       k_sf.stride(2)},
      {static_cast<const uint8_t*>(v_sf.data_ptr()), v_sf.stride(0), v_sf.stride(1),
       v_sf.stride(2)},
      nullptr,
      static_cast<const int32_t*>(kv_indptr.data_ptr()),
      static_cast<const int32_t*>(kv_indices.data_ptr()),
      static_cast<const int32_t*>(kv_last_page_len.data_ptr()),
      nullptr,
      static_cast<int32_t>(batch_size),
      static_cast<int32_t>(q.size(0)),
      static_cast<float>(sm_scale * k_scale),
      static_cast<float>(v_scale),
  };
}

cudaStream_t current_stream(TensorView q) {
  return static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));
}

template <bool Decode>
void launch_reference(AttentionParams params, cudaStream_t stream) {
  if (params.num_q_tokens == 0) {
    return;
  }
  const dim3 grid(params.num_q_tokens, kNumKVHeads);
  reference_paged_attention_kernel<Decode><<<grid, kThreads, 0, stream>>>(params);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "paged NVFP4 attention launch failed: " << cudaGetErrorString(status);
}

native_warp::Params to_native_params(const AttentionParams& p) {
  return {
      p.q,
      p.out,
      p.lse,
      p.partial_out,
      p.partial_lse,
      p.q_stride_token,
      p.q_stride_head,
      p.out_stride_token,
      p.out_stride_head,
      p.lse_stride_token,
      {p.k.data, p.k.stride_page, p.k.stride_head, p.k.stride_token},
      {p.v.data, p.v.stride_page, p.v.stride_head, p.v.stride_token},
      {p.k_sf.data, p.k_sf.stride_page, p.k_sf.stride_head, p.k_sf.stride_token},
      {p.v_sf.data, p.v_sf.stride_page, p.v_sf.stride_head, p.v_sf.stride_token},
      p.q_indptr,
      p.kv_indptr,
      p.kv_indices,
      p.kv_last_page_len,
      p.split_counts,
      p.batch_size,
      p.num_q_tokens,
      p.qk_scale,
      p.v_scale,
  };
}

template <bool Decode>
void launch_native(const AttentionParams& params, cudaStream_t stream) {
  if (params.num_q_tokens == 0) {
    return;
  }
  const cudaError_t status = native_warp::launch<Decode>(to_native_params(params), stream);
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native SM120 NVFP4 attention launch failed: " << cudaGetErrorString(status);
}

}  // namespace

void reference_prefill(TensorView q, TensorView k_data, TensorView v_data, TensorView k_sf,
                       TensorView v_sf, TensorView q_indptr, TensorView kv_indptr,
                       TensorView kv_indices, TensorView kv_last_page_len, TensorView out,
                       TensorView lse, double sm_scale, double k_scale, double v_scale) {
  ffi::CUDADeviceGuard guard(q.device().device_id);
  AttentionParams params = check_common(q, k_data, v_data, k_sf, v_sf, kv_indptr, kv_indices,
                                        kv_last_page_len, out, lse, sm_scale, k_scale, v_scale,
                                        false);
  check_metadata(q, q_indptr, "q_indptr", params.batch_size + 1);
  params.q_indptr = static_cast<const int32_t*>(q_indptr.data_ptr());
  launch_reference<false>(params, current_stream(q));
}

void reference_decode(TensorView q, TensorView k_data, TensorView v_data, TensorView k_sf,
                      TensorView v_sf, TensorView kv_indptr, TensorView kv_indices,
                      TensorView kv_last_page_len, TensorView out, TensorView lse, double sm_scale,
                      double k_scale, double v_scale) {
  ffi::CUDADeviceGuard guard(q.device().device_id);
  AttentionParams params = check_common(q, k_data, v_data, k_sf, v_sf, kv_indptr, kv_indices,
                                        kv_last_page_len, out, lse, sm_scale, k_scale, v_scale,
                                        true);
  launch_reference<true>(params, current_stream(q));
}

void prefill(TensorView q, TensorView k_data, TensorView v_data, TensorView k_sf,
             TensorView v_sf, TensorView q_indptr, TensorView kv_indptr,
             TensorView kv_indices, TensorView kv_last_page_len, TensorView out,
             TensorView lse, double sm_scale, double k_scale, double v_scale) {
  ffi::CUDADeviceGuard guard(q.device().device_id);
  AttentionParams params = check_common(q, k_data, v_data, k_sf, v_sf, kv_indptr, kv_indices,
                                        kv_last_page_len, out, lse, sm_scale, k_scale, v_scale,
                                        false);
  check_metadata(q, q_indptr, "q_indptr", params.batch_size + 1);
  params.q_indptr = static_cast<const int32_t*>(q_indptr.data_ptr());
  launch_native<false>(params, current_stream(q));
}

void decode(TensorView q, TensorView k_data, TensorView v_data, TensorView k_sf,
            TensorView v_sf, TensorView kv_indptr, TensorView kv_indices,
            TensorView kv_last_page_len, TensorView split_counts, TensorView partial_out,
            TensorView partial_lse, TensorView out, TensorView lse,
            double sm_scale, double k_scale, double v_scale) {
  ffi::CUDADeviceGuard guard(q.device().device_id);
  AttentionParams params = check_common(q, k_data, v_data, k_sf, v_sf, kv_indptr, kv_indices,
                                        kv_last_page_len, out, lse, sm_scale, k_scale, v_scale,
                                        true);
  check_metadata(q, split_counts, "split_counts", params.batch_size);
  check_decode_scratch(q, partial_out, partial_lse);
  params.split_counts = static_cast<const int32_t*>(split_counts.data_ptr());
  params.partial_out = static_cast<float*>(partial_out.data_ptr());
  params.partial_lse = static_cast<float*>(partial_lse.data_ptr());
  launch_native<true>(params, current_stream(q));
}

Array<int64_t> get_launch_counters() {
  unsigned long long prefill = 0;
  unsigned long long decode = 0;
  cudaError_t status = cudaDeviceSynchronize();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native launch-counter synchronization failed: " << cudaGetErrorString(status);
  status = cudaMemcpyFromSymbol(&prefill, native_warp::g_prefill_launches,
                                sizeof(prefill));
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native prefill-counter read failed: " << cudaGetErrorString(status);
  status = cudaMemcpyFromSymbol(&decode, native_warp::g_decode_launches,
                                sizeof(decode));
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native decode-counter read failed: " << cudaGetErrorString(status);
  return {static_cast<int64_t>(prefill), static_cast<int64_t>(decode)};
}

void reset_launch_counters() {
  const unsigned long long zero = 0;
  cudaError_t status = cudaDeviceSynchronize();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native launch-counter reset synchronization failed: "
      << cudaGetErrorString(status);
  status = cudaMemcpyToSymbol(native_warp::g_prefill_launches, &zero,
                              sizeof(zero));
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native prefill-counter reset failed: " << cudaGetErrorString(status);
  status = cudaMemcpyToSymbol(native_warp::g_decode_launches, &zero,
                              sizeof(zero));
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "native decode-counter reset failed: " << cudaGetErrorString(status);
}

}  // namespace flashinfer::nvfp4_native_attention_sm120

TVM_FFI_DLL_EXPORT_TYPED_FUNC(prefill, flashinfer::nvfp4_native_attention_sm120::prefill);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(decode, flashinfer::nvfp4_native_attention_sm120::decode);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(reference_prefill,
                              flashinfer::nvfp4_native_attention_sm120::reference_prefill);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(reference_decode,
                              flashinfer::nvfp4_native_attention_sm120::reference_decode);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(get_launch_counters,
                              flashinfer::nvfp4_native_attention_sm120::get_launch_counters);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(reset_launch_counters,
                              flashinfer::nvfp4_native_attention_sm120::reset_launch_counters);
