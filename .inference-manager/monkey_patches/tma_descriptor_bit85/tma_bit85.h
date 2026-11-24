/* Conservative 128-KiB contiguous-prefix check, adapted from NVIDIA CUTLASS
 * cdcf8d86daa9 (copy_sm90_desc.hpp). No driver-version cutoff.
 * NVIDIA workaround: clear descriptor bit 85 when safe coverage is unproven.
 * This header is used by both C (Triton) and C++ (FlashInfer/CUTLASS).
 */
#ifndef INFERENCE_MANAGER_TMA_BIT85_H
#define INFERENCE_MANAGER_TMA_BIT85_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Host-only, optional counters. No GPU synchronization or tensor reads.
 * At most 21 lines per translation unit, even for an indefinitely long run.
 * Counts are snapshots, not a guarantee that other constructors are covered.
 */
static inline void im_tma_count(int corrected) {
  const char *enabled = getenv("INFERENCE_MANAGER_TMA_COVERAGE");
  if (!enabled || enabled[0] != '1' || enabled[1] != '\0') return;
  static unsigned long long calls = 0, corrections = 0;
  if (corrected) __atomic_add_fetch(&corrections, 1, __ATOMIC_RELAXED);
  unsigned long long n = __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED);
  if (n <= (1ULL << 20) && !(n & (n - 1)))
    fprintf(stderr, "[tma-bit85-coverage] source=%s calls=%llu corrected=%llu\n",
            __BASE_FILE__, n, __atomic_load_n(&corrections, __ATOMIC_RELAXED));
}

static inline int im_tma_prefix_contiguous(unsigned rank, const uint64_t *dims,
                                         const uint64_t *strides, unsigned bits) {
  if (!rank || rank > 5 || !bits) return 0;
  uint64_t shape[5], stride[5];
  unsigned count = 0;
  for (unsigned i = 1; i < rank; ++i) {
    if (dims[i] > 1 && strides[i - 1]) {
      unsigned j = count++;
      while (j && stride[j - 1] > strides[i - 1]) {
        shape[j] = shape[j - 1]; stride[j] = stride[j - 1]; --j;
      }
      shape[j] = dims[i]; stride[j] = strides[i - 1];
    }
  }
  /* CUDA dimensions are bounded by 2^32; this product fits uint64_t. */
  uint64_t covered = dims[0] * bits / 8;
  for (unsigned i = 0; i < count; ++i) {
    if (covered >= 131072) return 1;
    if (stride[i] != covered) break;
    if (shape[i] && covered > UINT64_MAX / shape[i]) return 1;
    covered *= shape[i];
  }
  return covered >= 131072;
}

static inline void im_tma_fix_bit85(void *descriptor, unsigned rank,
                                   const uint64_t *dims, const uint64_t *strides,
                                   unsigned bits) {
  uint64_t before = ((uint64_t *)descriptor)[1];
  if (!im_tma_prefix_contiguous(rank, dims, strides, bits))
    ((uint64_t *)descriptor)[1] &= ~(UINT64_C(1) << 21);
  im_tma_count(before != ((uint64_t *)descriptor)[1]);
}
#endif
