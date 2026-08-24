#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

cudaError_t launch_nvfp4_a4q_q_quant_bf16(
    const __nv_bfloat16* input, uint8_t* fp4_output,
    uint8_t* block_scales, int rows, int cols, cudaStream_t stream);
