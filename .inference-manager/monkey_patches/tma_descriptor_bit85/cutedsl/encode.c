/* Process-local CuTe DSL tiled-map helper; not an LD_PRELOAD interception. */
#include <cuda.h>
#include <stdatomic.h>
#include <stdio.h>
#include "tma_bit85.h"

/* CuTe DSL 4.7.1 exports this CUDA-ABI forwarding helper. */
extern CUresult _cuTensorMapEncodeTiled(
    CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
    const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
    const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

CUresult im_cutedsl_encode_tiled_bit85(
    CUtensorMap *map, CUtensorMapDataType dtype, cuuint32_t rank, void *address,
    const cuuint64_t *dims, const cuuint64_t *strides, const cuuint32_t *box,
    const cuuint32_t *steps, CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2,
    CUtensorMapFloatOOBfill oob) {
  unsigned bits;
  switch (dtype) {
  case CU_TENSOR_MAP_DATA_TYPE_UINT8: bits = 8; break;
  case CU_TENSOR_MAP_DATA_TYPE_UINT16:
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
  case CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: bits = 16; break;
  case CU_TENSOR_MAP_DATA_TYPE_UINT32:
  case CU_TENSOR_MAP_DATA_TYPE_INT32:
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
  case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
  case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ: bits = 32; break;
  case CU_TENSOR_MAP_DATA_TYPE_UINT64:
  case CU_TENSOR_MAP_DATA_TYPE_INT64:
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT64: bits = 64; break;
  case CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B:
  case CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B: bits = 4; break;
  case CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B: bits = 6; break;
  default: return CUDA_ERROR_INVALID_VALUE;
  }
  if (!map || !dims || !rank || rank > 5 || (rank > 1 && !strides))
    return CUDA_ERROR_INVALID_VALUE;
  CUresult result = _cuTensorMapEncodeTiled(map, dtype, rank, address, dims,
      strides, box, steps, interleave, swizzle, l2, oob);
  if (result != CUDA_SUCCESS) return result;
  static atomic_flag seen = ATOMIC_FLAG_INIT, corrected = ATOMIC_FLAG_INIT;
  if (!atomic_flag_test_and_set(&seen))
    fputs("[tma-bit85-cutedsl] tiled descriptor hook executed\n", stderr);
  uint64_t before = ((uint64_t *)map)[1];
  im_tma_fix_bit85(map, rank, (const uint64_t *)dims,
                  (const uint64_t *)strides, bits);
  if (before != ((uint64_t *)map)[1] && !atomic_flag_test_and_set(&corrected))
    fprintf(stderr, "[tma-bit85-cutedsl] cleared bit85: rank=%u dtype=%u\n",
            rank, (unsigned)dtype);
  return result;
}
