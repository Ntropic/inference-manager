/*
 * Apache-2.0. Q quantizer for native SM120 NVFP4 QK.
 * Derived from FlashInfer A4Q commit
 * 5d5ddf93403bfc096feae798ad64f014a25e44ee.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include <flashinfer/attention/nvfp4_q_quant_sm120.cuh>
#include <flashinfer/math.cuh>

#include "tvm_ffi_utils.h"

constexpr int NVFP4_BLOCK_SIZE = 16;

template <typename T>
struct PairType;

template <>
struct PairType<half> {
  using type = half2;
};

template <>
struct PairType<__nv_bfloat16> {
  using type = __nv_bfloat162;
};

template <typename T>
union alignas(16) PackedVec16 {
  uint4 vector[2];
  typename PairType<T>::type values[8];
};

template <typename InType>
__global__ void nvfp4_q_quant_kernel(const InType* __restrict__ input,
                                     uint8_t* __restrict__ fp4_output,
                                     uint8_t* __restrict__ block_scales,
                                     const int rows, const int cols) {
  constexpr int VALUES_PER_THREAD = NVFP4_BLOCK_SIZE;
  const int blocks_per_row = cols / VALUES_PER_THREAD;
  const int block = blockIdx.x * blockDim.x + threadIdx.x;
  if (block >= rows * blocks_per_row) return;

  const int row = block / blocks_per_row;
  const int col_block = block % blocks_per_row;
  const InType* block_in =
      input + static_cast<size_t>(row) * cols + col_block * VALUES_PER_THREAD;
  PackedVec16<InType> values;
  const uint4* source = reinterpret_cast<const uint4*>(block_in);
  values.vector[0] = source[0];
  values.vector[1] = source[1];

  auto local_max = __habs2(values.values[0]);
#pragma unroll
  for (int i = 1; i < 8; ++i) {
    local_max = __hmax2(local_max, __habs2(values.values[i]));
  }
  const float amax = fmaxf(float(local_max.x), float(local_max.y));
  const __nv_fp8_e4m3 sf8(amax / 6.0f);
  const float sf = static_cast<float>(sf8);
  const float sf_inv = sf == 0.f ? 0.f : 1.f / sf;

  float2 normalized[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if constexpr (std::is_same_v<InType, __nv_bfloat16>) {
      normalized[i] = __bfloat1622float2(values.values[i]);
    } else {
      normalized[i] = __half22float2(values.values[i]);
    }
    normalized[i].x *= sf_inv;
    normalized[i].y *= sf_inv;
  }

  const uint32_t packed[2] = {
      flashinfer::math::fp32_vec_to_e2m1(normalized),
      flashinfer::math::fp32_vec_to_e2m1(normalized + 4)};

  uint8_t* row_fp4 = fp4_output + static_cast<size_t>(row) * (cols / 2);
  *reinterpret_cast<uint64_t*>(row_fp4 + col_block * 8) =
      uint64_t(packed[0]) | (uint64_t(packed[1]) << 32);
  block_scales[static_cast<size_t>(row) * blocks_per_row + col_block] = sf8.__x;
}

cudaError_t launch_nvfp4_a4q_q_quant_bf16(
    const __nv_bfloat16* input, uint8_t* fp4_output,
    uint8_t* block_scales, int rows, int cols, cudaStream_t stream) {
  constexpr int threads = 256;
  const dim3 grid((rows * (cols / NVFP4_BLOCK_SIZE) + threads - 1) / threads);
  nvfp4_q_quant_kernel<<<grid, threads, 0, stream>>>(
      input, fp4_output, block_scales, rows, cols);
  return cudaPeekAtLastError();
}

void nvfp4_q_quant(TensorView input, TensorView fp4_output,
                    TensorView block_scales) {
  CHECK_INPUT(input);
  CHECK_INPUT(fp4_output);
  CHECK_INPUT(block_scales);
  TVM_FFI_ICHECK(input.ndim() == 2) << "input must be 2D";
  const int rows = input.size(0);
  const int cols = input.size(1);
  TVM_FFI_ICHECK(cols % 128 == 0) << "head dimension must be divisible by 128";
  TVM_FFI_ICHECK(fp4_output.ndim() == 2 && fp4_output.size(0) == rows &&
                 fp4_output.size(1) == cols / 2)
      << "packed Q shape mismatch";
  TVM_FFI_ICHECK(block_scales.ndim() == 2 &&
                 block_scales.size(0) == rows &&
                 block_scales.size(1) == cols / NVFP4_BLOCK_SIZE)
      << "Q scale shape mismatch";
  TVM_FFI_ICHECK(fp4_output.device().device_id == input.device().device_id &&
                 block_scales.device().device_id == input.device().device_id)
      << "Q outputs must be on the input device";

  ffi::CUDADeviceGuard guard(input.device().device_id);
  const cudaStream_t stream = get_stream(input.device());
  constexpr int threads = 256;
  const dim3 grid((rows * (cols / NVFP4_BLOCK_SIZE) + threads - 1) / threads);
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, [&] {
    nvfp4_q_quant_kernel<c_type><<<grid, threads, 0, stream>>>(
        static_cast<const c_type*>(input.data_ptr()),
        static_cast<uint8_t*>(fp4_output.data_ptr()),
        static_cast<uint8_t*>(block_scales.data_ptr()), rows, cols);
    return true;
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(nvfp4_q_quant, nvfp4_q_quant);
