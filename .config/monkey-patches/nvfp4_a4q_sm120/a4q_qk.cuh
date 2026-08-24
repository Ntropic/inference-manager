/*
 * Apache-2.0. Native SM120 NVFP4 QK graft for FlashInfer FA2.
 *
 * Ported from the A4Q implementation and fixes documented at:
 * https://github.com/fitmentcolubridae625/keys-vLLm.0.27-Qwen3.8-27B-ADay777Ablit-NVFP4-A4Q-NVFP4-KV-4M-KV-token-pool-MTP3-Single-DGX-Spark
 * commit 5d5ddf93403bfc096feae798ad64f014a25e44ee.
 *
 * This header is included from inside namespace flashinfer after KernelTraits,
 * cp.async helpers, and shared-memory layouts have been defined.
 */

#pragma once

union alignas(16) A4QPackedBF16x16 {
  uint4 vector[2];
  __nv_bfloat162 values[8];
};

template <uint32_t ROW_BYTES>
__device__ __forceinline__ uint32_t a4q_permuted_smem_byte_offset(
    const uint32_t row, const uint32_t logical_byte) {
  static_assert(ROW_BYTES % sizeof(b128_t) == 0);
  return sizeof(b128_t) *
             get_permuted_offset<SwizzleMode::k128B,
                                 ROW_BYTES / sizeof(b128_t)>(
                 row, logical_byte / sizeof(b128_t)) +
         logical_byte % sizeof(b128_t);
}

/* Quantize one unsplit BF16 Q tile directly into the compact Q shared memory. */
template <typename KTraits>
__device__ __forceinline__ void quantize_q_global_smem(
    const uint32_t cta_packed_base, const uint32_t qo_upper_bound,
    const __nv_bfloat16* q_ptr_base, const uint32_t q_stride_n,
    const uint32_t q_stride_h, const uint_fastdiv group_size,
    uint8_t* q_smem_bytes, const dim3 tid = threadIdx) {
  constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t ROW_BYTES = HEAD_DIM_QK / 2;
  constexpr uint32_t SF_COLS = HEAD_DIM_QK / NVFP4_SF_VEC_SIZE;
  constexpr uint32_t TOTAL_BLOCKS = CTA_TILE_Q * SF_COLS;
  static_assert(HEAD_DIM_QK == 256);
  uint8_t* q_sf_smem = q_smem_bytes + CTA_TILE_Q * ROW_BYTES;
  const uint32_t thread_id = get_warp_idx<KTraits>(tid.y, tid.z) * WARP_SIZE + tid.x;

  for (uint32_t block = thread_id; block < TOTAL_BLOCKS;
       block += KTraits::NUM_THREADS) {
    const uint32_t row = block / SF_COLS;
    const uint32_t col_block = block % SF_COLS;
    uint32_t q, r;
    group_size.divmod(cta_packed_base + row, q, r);
    A4QPackedBF16x16 values{};
    if (q < qo_upper_bound) {
      const uint4* source = reinterpret_cast<const uint4*>(
          q_ptr_base + q * q_stride_n + r * q_stride_h + col_block * 16);
      values.vector[0] = source[0];
      values.vector[1] = source[1];
    }

    auto local_max = __habs2(values.values[0]);
#pragma unroll
    for (uint32_t i = 1; i < 8; ++i) {
      local_max = __hmax2(local_max, __habs2(values.values[i]));
    }
    const float amax = fmaxf(float(local_max.x), float(local_max.y));
    const __nv_fp8_e4m3 sf8(amax / 6.0f);
    const float sf = static_cast<float>(sf8);
    const float sf_inv = sf == 0.f ? 0.f : 1.f / sf;
    float2 normalized[8];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      normalized[i] = __bfloat1622float2(values.values[i]);
      normalized[i].x *= sf_inv;
      normalized[i].y *= sf_inv;
    }

    const uint32_t packed[2] = {math::fp32_vec_to_e2m1(normalized),
                                math::fp32_vec_to_e2m1(normalized + 4)};
    *reinterpret_cast<uint64_t*>(
        q_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES>(
                           row, col_block * 8)) =
        uint64_t(packed[0]) | (uint64_t(packed[1]) << 32);
    q_sf_smem[(col_block / 4 * CTA_TILE_Q + row) * 4 + col_block % 4] =
        sf8.__x;
  }
}

/* Load packed E2M1 Q and its linear per-16 UE4M3 scale factors. */
template <typename KTraits>
__device__ __forceinline__ void load_q_packed_global_smem(
    const uint32_t cta_packed_base, const uint32_t qo_upper_bound,
    typename KTraits::DTypeQ* q_ptr_base, const uint32_t q_stride_n,
    const uint32_t q_stride_h, const uint8_t* q_sf_ptr_base,
    const uint32_t q_sf_stride_n, const uint_fastdiv group_size,
    uint8_t* q_smem_bytes, const dim3 tid = threadIdx) {
  constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t ROW_BYTES = HEAD_DIM_QK / 2;
  constexpr uint32_t SF_COLS = HEAD_DIM_QK / NVFP4_SF_VEC_SIZE;
  constexpr uint32_t NUM_LOAD_THREADS = KTraits::NUM_WARPS_Q * WARP_SIZE;
  static_assert(CTA_TILE_Q * (ROW_BYTES + SF_COLS) <=
                    CTA_TILE_Q * HEAD_DIM_QK *
                        sizeof(typename KTraits::DTypeQ),
                "packed Q and scales must fit in q_smem");
  uint8_t* q_sf_smem = q_smem_bytes + CTA_TILE_Q * ROW_BYTES;

  if (get_warp_idx_kv<KTraits>(tid.z) == 0) {
    const uint32_t thread_id =
        get_warp_idx_q<KTraits>(tid.y) * WARP_SIZE + tid.x;
    constexpr uint32_t CHUNKS_PER_ROW = ROW_BYTES / 16;
    constexpr uint32_t NUM_CHUNKS = CTA_TILE_Q * CHUNKS_PER_ROW;
    for (uint32_t i = thread_id; i < NUM_CHUNKS; i += NUM_LOAD_THREADS) {
      const uint32_t row = i / CHUNKS_PER_ROW;
      const uint32_t chunk = i % CHUNKS_PER_ROW;
      uint32_t q, r;
      group_size.divmod(cta_packed_base + row, q, r);
      const uint8_t* gptr =
          reinterpret_cast<const uint8_t*>(q_ptr_base + q * q_stride_n +
                                           r * q_stride_h) +
          chunk * 16;
      cp_async::pred_load_128b<cp_async::PrefetchMode::kPrefetch,
                               SharedMemFillMode::kFillZero>(
          reinterpret_cast<b128_t*>(
              q_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES>(
                                 row, chunk * sizeof(b128_t))),
          reinterpret_cast<const b128_t*>(gptr), q < qo_upper_bound);
    }

    constexpr uint32_t NUM_SF_WORDS = CTA_TILE_Q * SF_COLS / 4;
    static_assert(SF_COLS % 4 == 0, "Q scale row must be 4-byte aligned");
    for (uint32_t i = thread_id; i < NUM_SF_WORDS;
         i += NUM_LOAD_THREADS) {
      const uint32_t row = i / (SF_COLS / 4);
      const uint32_t word = i % (SF_COLS / 4);
      uint32_t q, r;
      group_size.divmod(cta_packed_base + row, q, r);
      const uint8_t* gptr =
          q_sf_ptr_base + q * q_sf_stride_n + r * SF_COLS + word * 4;
      cp_async::pred_load_32b<SharedMemFillMode::kFillZero>(
          reinterpret_cast<uint32_t*>(
              q_sf_smem + (word * CTA_TILE_Q + row) * 4),
          reinterpret_cast<const uint32_t*>(gptr), q < qo_upper_bound);
    }
  }
}

/* One native m16n8k64 block-scaled NVFP4 sub-MMA. */
template <int TIDB>
__device__ __forceinline__ void mma_nvf4_m16n8k64(
    float* d, const uint32_t* a, const uint32_t b0, const uint32_t b1,
    const uint32_t sfa, const uint32_t sfb) {
#if defined(FLASHINFER_ENABLE_NVF4_QK_MMA) && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ >= 1200)
  static constexpr uint16_t bidA = 0;
  static constexpr uint16_t tidA = 0;
  static constexpr uint16_t bidB = 0;
  static constexpr uint16_t tidB = TIDB;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
      "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},"
      "{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0),
        "r"(b1), "r"(sfa), "h"(bidA), "h"(tidA), "r"(sfb),
        "h"(bidB), "h"(tidB));
#else
  FLASHINFER_RUNTIME_ASSERT(
      "native NVFP4 QK requires an sm_120f/sm_120a build");
#endif
}

/*
 * Native NVFP4 Q.K^T. Q and K are dense packed by the patched producers;
 * PV, masking, softmax, paging, and split-KV remain FlashInfer's FA2 path.
 */
template <typename KTraits>
__device__ __forceinline__ void compute_qk_nvf4(
    const uint8_t* q_smem_bytes,
    smem_t<KTraits::SWIZZLE_MODE_KV>* k_smem,
    const uint8_t* k_sf_smem, const uint32_t lane_idx,
    float (*s_frag)[KTraits::NUM_MMA_KV][8],
    const dim3 tid = threadIdx) {
  constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
  constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t ROW_BYTES_Q = HEAD_DIM_QK / 2;
  constexpr uint32_t ROW_BYTES_K = HEAD_DIM_QK / 2;
  constexpr uint32_t SF_COLS = HEAD_DIM_QK / NVFP4_SF_VEC_SIZE;
  static_assert(is_fp4_type_v<typename KTraits::DTypeKV>,
                "native NVFP4 QK requires FP4 KV");
  static_assert(std::is_same_v<typename KTraits::DTypeQ, __nv_bfloat16>,
                "native NVFP4 prefill requires BF16 Q/PV operands");
  static_assert(std::is_same_v<typename KTraits::DTypeQKAccum, float>,
                "native NVFP4 prefill requires FP32 QK/softmax state");
  static_assert(std::is_same_v<typename KTraits::DTypeO, __nv_bfloat16>,
                "native NVFP4 prefill requires BF16 output");
  static_assert(HEAD_DIM_QK == 256,
                "this patch intentionally compiles only D256");
  static_assert(KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B,
                "D256 FP4 KV must use k128B staging");

  const uint8_t* q_sf_smem =
      q_smem_bytes + KTraits::CTA_TILE_Q * ROW_BYTES_Q;
  const uint8_t* k_smem_bytes =
      reinterpret_cast<const uint8_t*>(k_smem->base);
  const uint32_t warp_q_row_base =
      get_warp_idx_q<KTraits>(tid.y) * NUM_MMA_Q * 16;
  const uint32_t warp_kv_row_base =
      get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16;
  const uint32_t tq = lane_idx >> 2;
  const uint32_t tr = lane_idx & 3;
  const uint32_t am = ((lane_idx & 1) << 3) + tq;
  const uint32_t bn = ((lane_idx & 3) << 3) + tq;

#pragma unroll
  for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < NUM_MMA_KV; ++mma_kv) {
#pragma unroll
      for (uint32_t reg_id = 0; reg_id < 8; ++reg_id) {
        s_frag[mma_q][mma_kv][reg_id] = 0.f;
      }
    }
  }

#pragma unroll
  for (uint32_t kb = 0; kb < HEAD_DIM_QK / 64; ++kb) {
    uint32_t a_frag[NUM_MMA_Q][4];
    uint32_t sfa[NUM_MMA_Q];
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
      const uint32_t r0 = warp_q_row_base + mma_q * 16 + tq;
      const uint32_t q_byte = kb * 32 + tr * 4;
      a_frag[mma_q][0] = *reinterpret_cast<const uint32_t*>(
          q_smem_bytes +
          a4q_permuted_smem_byte_offset<ROW_BYTES_Q>(r0, q_byte));
      a_frag[mma_q][1] = *reinterpret_cast<const uint32_t*>(
          q_smem_bytes +
          a4q_permuted_smem_byte_offset<ROW_BYTES_Q>(r0 + 8, q_byte));
      a_frag[mma_q][2] = *reinterpret_cast<const uint32_t*>(
          q_smem_bytes +
          a4q_permuted_smem_byte_offset<ROW_BYTES_Q>(r0, q_byte + 16));
      a_frag[mma_q][3] = *reinterpret_cast<const uint32_t*>(
          q_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES_Q>(
                             r0 + 8, q_byte + 16));
      sfa[mma_q] = *reinterpret_cast<const uint32_t*>(
          q_sf_smem +
          (kb * KTraits::CTA_TILE_Q + warp_q_row_base + mma_q * 16 + am) * 4);
    }

#pragma unroll
    for (uint32_t p = 0; p < NUM_MMA_KV / 2; ++p) {
      const uint32_t dbyte = tr * 4;
      uint32_t b[8];
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t row = warp_kv_row_base + p * 32 + tq + 8 * j;
        b[2 * j] = *reinterpret_cast<const uint32_t*>(
            k_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES_K>(
                               row, (kb * 2) * 16 + dbyte));
        b[2 * j + 1] = *reinterpret_cast<const uint32_t*>(
            k_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES_K>(
                               row, (kb * 2 + 1) * 16 + dbyte));
      }
      const uint32_t sfb = *reinterpret_cast<const uint32_t*>(
          k_sf_smem +
          (kb * (NUM_MMA_KV * 16) + p * 32 + bn) * 4);

#pragma unroll
      for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
        mma_nvf4_m16n8k64<0>(&s_frag[mma_q][2 * p][0], a_frag[mma_q],
                              b[0], b[1], sfa[mma_q], sfb);
        mma_nvf4_m16n8k64<1>(&s_frag[mma_q][2 * p][4], a_frag[mma_q],
                              b[2], b[3], sfa[mma_q], sfb);
        mma_nvf4_m16n8k64<2>(&s_frag[mma_q][2 * p + 1][0],
                              a_frag[mma_q], b[4], b[5], sfa[mma_q],
                              sfb);
        mma_nvf4_m16n8k64<3>(&s_frag[mma_q][2 * p + 1][4],
                              a_frag[mma_q], b[6], b[7], sfa[mma_q],
                              sfb);
      }
    }

    if constexpr (NUM_MMA_KV % 2 == 1) {
      const uint32_t p = NUM_MMA_KV / 2;
      const uint32_t dbyte = tr * 4;
      uint32_t b[4];
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t row = warp_kv_row_base + p * 32 + tq + 8 * j;
        b[2 * j] = *reinterpret_cast<const uint32_t*>(
            k_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES_K>(
                               row, (kb * 2) * 16 + dbyte));
        b[2 * j + 1] = *reinterpret_cast<const uint32_t*>(
            k_smem_bytes + a4q_permuted_smem_byte_offset<ROW_BYTES_K>(
                               row, (kb * 2 + 1) * 16 + dbyte));
      }
      const uint32_t sfb = *reinterpret_cast<const uint32_t*>(
          k_sf_smem +
          (kb * (NUM_MMA_KV * 16) + p * 32 + (bn & 15u)) * 4);
#pragma unroll
      for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
        mma_nvf4_m16n8k64<0>(&s_frag[mma_q][2 * p][0], a_frag[mma_q],
                              b[0], b[1], sfa[mma_q], sfb);
        mma_nvf4_m16n8k64<1>(&s_frag[mma_q][2 * p][4], a_frag[mma_q],
                              b[2], b[3], sfa[mma_q], sfb);
      }
    }
  }
}
