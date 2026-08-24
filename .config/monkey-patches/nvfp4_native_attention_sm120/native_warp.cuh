// Copyright (c) 2026.  Native SM120 NVFP4 paged-attention warp kernel.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cute/arch/mma_sm120.hpp>
#include <cute/atom/mma_traits_sm120.hpp>
#include <cutlass/float8.h>
#include <cutlass/numeric_types.h>
#include <flashinfer/math.cuh>

#include <cstdint>

namespace flashinfer::nvfp4_native_attention_sm120::native_warp {

static __device__ unsigned long long g_prefill_launches = 0;
static __device__ unsigned long long g_decode_launches = 0;

#if !defined(NATIVE_HEAD_DIM) || !defined(NATIVE_NUM_Q_HEADS) || \
    !defined(NATIVE_NUM_KV_HEADS) || !defined(NATIVE_PAGE_SIZE)
#error "native NVFP4 specialization macros are mandatory"
#endif

constexpr int kHeadDim = NATIVE_HEAD_DIM;
constexpr int kPackedHeadDim = kHeadDim / 2;
constexpr int kScaleCols = kHeadDim / 16;
constexpr int kNumQHeads = NATIVE_NUM_Q_HEADS;
constexpr int kNumKVHeads = NATIVE_NUM_KV_HEADS;
constexpr int kGroupSize = kNumQHeads / kNumKVHeads;
constexpr int kPageSize = NATIVE_PAGE_SIZE;
constexpr int kTileTokens = 64;
constexpr int kPrefillQTile = 8;
constexpr int kPrefillRows = kPrefillQTile * kGroupSize;
constexpr int kPrefillWarps = 8;
constexpr int kPrefillRowGroups = kPrefillRows / 8;
constexpr int kPrefillDimGroups = kHeadDim / 16;
constexpr int kPrefillPvWaves = kPrefillDimGroups / kPrefillWarps;
constexpr int kDecodeSplits = 64;
constexpr int kSharedPad = 4;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kFp4ScaleTarget = 448.0f * 6.0f;

static_assert(kHeadDim == 256 && kNumQHeads == 24 && kNumKVHeads == 4 &&
                  kGroupSize == 6 && kPageSize == 32,
              "this native kernel is specialized for D256/H24/KV4/GQA6/P32");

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

struct Params {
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

namespace detail {

using Nvfp4Mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
    cutlass::float_e2m1_t, cutlass::float_e2m1_t, float,
    cutlass::float_ue4m3_t, 16>;
using Nvfp4MmaTraits = cute::MMA_Traits<Nvfp4Mma>;

struct PrefillSharedStorage {
  uint8_t q[kPrefillRows][kPackedHeadDim + kSharedPad];
  uint8_t q_sf[kPrefillRows][kScaleCols];
  uint8_t q_res[kPrefillRows][kPackedHeadDim + kSharedPad];
  uint8_t q_res_sf[kPrefillRows][kScaleCols];
  float score[kPrefillRows][kTileTokens];
  uint8_t cache[kTileTokens][kPackedHeadDim + kSharedPad];
  uint8_t cache_sf[kTileTokens][kScaleCols];
  float row_max[kPrefillRows];
  float row_sum[kPrefillRows];
  float row_rescale[kPrefillRows];
  alignas(4) uint8_t p[kPrefillRows][kTileTokens / 2 + kSharedPad];
  uint8_t p_sf[kPrefillRows][kTileTokens / 16];
};

static_assert(kPrefillRowGroups == 6 && kPrefillDimGroups == 16 &&
                  kPrefillPvWaves == 2,
              "prefill PV schedule changed");
static_assert(sizeof(PrefillSharedStorage) <= 48 * 1024,
              "prefill kernel exceeds the portable static shared-memory limit");

struct DecodeSharedStorage {
  uint8_t q[kGroupSize][kPackedHeadDim + kSharedPad];
  uint8_t q_sf[kGroupSize][kScaleCols];
  float score[kGroupSize][kTileTokens];
  uint8_t p[kScaleCols][kGroupSize][kTileTokens / 2 + kSharedPad];
  uint8_t p_sf[kScaleCols][kGroupSize][kTileTokens / 16];
  uint8_t cache[kTileTokens][kPackedHeadDim + kSharedPad];
  uint8_t cache_sf[kTileTokens][kScaleCols];
  float row_max[kGroupSize];
  float row_sum[kGroupSize];
  float row_rescale[kGroupSize];
};

__device__ __forceinline__ uint8_t ue4m3(float x) {
  cutlass::float_ue4m3_t value(x);
  return value.storage;
}

__device__ __forceinline__ float decode_ue4m3(uint8_t bits) {
  cutlass::float_ue4m3_t value;
  value.storage = bits;
  return static_cast<float>(value);
}

__device__ __forceinline__ float decode_e2m1(uint8_t bits) {
  cutlass::float_e2m1_t value;
  value.storage = bits & 0xf;
  return static_cast<float>(value);
}

__device__ __forceinline__ uint8_t one_ue4m3() { return ue4m3(1.0f); }

__device__ __forceinline__ uint8_t nibble(const uint8_t* packed, int index) {
  const uint8_t byte = packed[index >> 1];
  return static_cast<uint8_t>((index & 1) ? byte >> 4 : byte & 0xf);
}

__device__ __forceinline__ uint32_t pack4(const uint8_t* values) {
  return static_cast<uint32_t>(values[0]) |
         (static_cast<uint32_t>(values[1]) << 8) |
         (static_cast<uint32_t>(values[2]) << 16) |
         (static_cast<uint32_t>(values[3]) << 24);
}

template <class Loader>
__device__ __forceinline__ uint32_t pack8(Loader load) {
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    packed |= static_cast<uint32_t>(load(i) & 0xf) << (4 * i);
  }
  return packed;
}

__device__ __forceinline__ int physical_page(const Params& p, int page_begin,
                                              int logical_token) {
  return p.kv_indices[page_begin + logical_token / kPageSize];
}

template <bool LoadV, class Storage>
__device__ __forceinline__ void stage_cache_tile(
    const Params& p, Storage& s, int page_begin, int kv_head,
    int token_base, int token_end) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const CacheView& view = LoadV ? p.v : p.k;
  const ScaleView& sf_view = LoadV ? p.v_sf : p.k_sf;
  for (int tile_token = warp; tile_token < kTileTokens;
       tile_token += blockDim.x / 32) {
    const int logical_token = token_base + tile_token;
    const bool valid = logical_token < token_end;
    int page = valid && lane == 0 ? physical_page(p, page_begin, logical_token) : 0;
    int token = valid && lane == 0 ? logical_token % kPageSize : 0;
    page = __shfl_sync(0xffffffff, page, 0);
    token = __shfl_sync(0xffffffff, token, 0);

    uint32_t value = 0;
    if (valid) {
      const int64_t offset = static_cast<int64_t>(page) * view.stride_page +
                             static_cast<int64_t>(kv_head) * view.stride_head +
                             static_cast<int64_t>(token) * view.stride_token + lane * 4;
      value = *reinterpret_cast<const uint32_t*>(view.data + offset);
    }
    reinterpret_cast<uint32_t*>(s.cache[tile_token])[lane] = value;

    if (lane < kScaleCols) {
      uint8_t scale = 0;
      if (valid) {
        int sf_token = token;
        int sf_col = lane;
        if constexpr (LoadV) {
          constexpr int groups = kScaleCols / 4;
          sf_token = (token & ~3) + lane / groups;
          sf_col = (lane % groups) * 4 + (token & 3);
        }
        const int64_t offset = static_cast<int64_t>(page) * sf_view.stride_page +
                               static_cast<int64_t>(kv_head) * sf_view.stride_head +
                               static_cast<int64_t>(sf_token) * sf_view.stride_token +
                               sf_col;
        scale = sf_view.data[offset];
      }
      s.cache_sf[tile_token][lane] = scale;
    }
  }
}

__device__ __forceinline__ void mma(uint32_t const (&a)[4],
                                    uint32_t const (&b)[2], uint32_t sfa,
                                    uint32_t sfb, float (&acc)[4]) {
  float out[4];
  Nvfp4Mma::fma(out[0], out[1], out[2], out[3], a[0], a[1], a[2], a[3],
                b[0], b[1], acc[0], acc[1], acc[2], acc[3], sfa, sfb);
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i] = out[i];
}

constexpr int a_row(int lane, int reg) {
  return lane / 4 + ((reg & 1) ? 8 : 0);
}

constexpr int a_k(int lane, int reg, int element) {
  return (lane & 3) * 8 + (reg / 2) * 32 + element;
}

constexpr int b_col(int lane) { return lane / 4; }

constexpr int b_k(int lane, int reg, int element) {
  return (lane & 3) * 8 + reg * 32 + element;
}

constexpr int sfa_row(int lane) { return (lane & 1) * 8 + lane / 4; }
constexpr int sfb_col(int lane) { return lane / 4; }
constexpr int sf_k(int byte) { return byte * 16; }
__host__ __device__ constexpr int c_row(int lane, int reg) {
  return lane / 4 + (reg >= 2 ? 8 : 0);
}
__host__ __device__ constexpr int c_col(int lane, int reg) {
  return (lane & 3) * 2 + (reg & 1);
}

constexpr int reblocked_v_lane(int dim, int segment) {
  return (dim & 7) * 4 + (segment & 3);
}

constexpr int reblocked_v_reg(int dim, int segment) {
  return (segment >= 4 ? 2 : 0) + (dim >= 8 ? 1 : 0);
}

constexpr bool reblocked_v_mapping_is_exact() {
  for (int dim = 0; dim < 16; ++dim) {
    for (int token = 0; token < kTileTokens; ++token) {
      const int segment = token / 8;
      const int lane = reblocked_v_lane(dim, segment);
      const int reg = reblocked_v_reg(dim, segment);
      if (a_row(lane, reg) != dim ||
          a_k(lane, reg, token & 7) != token) {
        return false;
      }
    }
  }
  return true;
}

static_assert(reblocked_v_mapping_is_exact(),
              "reblocked V does not match the native A fragment");

constexpr auto kAtomALayout = Nvfp4MmaTraits::ALayout{};
constexpr auto kAtomBLayout = Nvfp4MmaTraits::BLayout{};
constexpr auto kAtomSFALayout = Nvfp4MmaTraits::SFALayout{};
constexpr auto kAtomSFBLayout = Nvfp4MmaTraits::SFBLayout{};
constexpr auto kAtomCLayout = Nvfp4MmaTraits::CLayout{};

constexpr bool fragment_mappings_match_cutlass() {
  for (int lane = 0; lane < 32; ++lane) {
    const auto thread = cute::make_coord(lane & 3, lane / 4);
    for (int reg = 0; reg < 4; ++reg) {
      for (int element = 0; element < 8; ++element) {
        const auto value = cute::make_coord(element, reg & 1, reg / 2);
        if (kAtomALayout(cute::make_coord(thread, value)) !=
            a_row(lane, reg) + 16 * a_k(lane, reg, element)) {
          return false;
        }
      }
      if (kAtomCLayout(cute::make_coord(thread,
                                        cute::make_coord(reg & 1, reg / 2))) !=
          c_row(lane, reg) + 16 * c_col(lane, reg)) {
        return false;
      }
    }
    for (int reg = 0; reg < 2; ++reg) {
      for (int element = 0; element < 8; ++element) {
        if (kAtomBLayout(cute::make_coord(
                thread, cute::make_coord(element, reg))) !=
            b_col(lane) + 8 * b_k(lane, reg, element)) {
          return false;
        }
      }
    }
    const auto sfa_thread =
        cute::make_coord(lane & 1, (lane / 2) & 1, lane / 4);
    for (int byte = 0; byte < 4; ++byte) {
      if (kAtomSFALayout(cute::make_coord(sfa_thread, sf_k(byte))) !=
              sfa_row(lane) + 16 * sf_k(byte) ||
          kAtomSFBLayout(cute::make_coord(thread, sf_k(byte))) !=
              sfb_col(lane) + 8 * sf_k(byte)) {
        return false;
      }
    }
  }
  return true;
}

static_assert(fragment_mappings_match_cutlass(),
              "native fragment packing disagrees with installed CUTLASS");

static_assert(kAtomALayout(cute::make_coord(cute::make_coord(0, 0),
                                            cute::make_coord(0, 0, 0))) == 0 &&
                  kAtomALayout(cute::make_coord(cute::make_coord(3, 7),
                                               cute::make_coord(7, 1, 1))) == 1023,
              "CUTLASS SM120 ALayout changed");
static_assert(kAtomBLayout(cute::make_coord(cute::make_coord(0, 0),
                                            cute::make_coord(0, 0))) == 0 &&
                  kAtomBLayout(cute::make_coord(cute::make_coord(3, 7),
                                               cute::make_coord(7, 1))) == 511,
              "CUTLASS SM120 BLayout changed");
static_assert(kAtomSFALayout(cute::make_coord(cute::make_coord(0, 0, 0), 0)) == 0 &&
                  kAtomSFALayout(cute::make_coord(cute::make_coord(1, 1, 7), 48)) == 783,
              "CUTLASS SM120 SFALayout changed");
static_assert(kAtomSFBLayout(cute::make_coord(cute::make_coord(0, 0), 0)) == 0 &&
                  kAtomSFBLayout(cute::make_coord(cute::make_coord(3, 7), 48)) == 391,
              "CUTLASS SM120 SFBLayout changed");
static_assert(kAtomCLayout(cute::make_coord(cute::make_coord(0, 0),
                                            cute::make_coord(0, 0))) == 0 &&
                  kAtomCLayout(cute::make_coord(cute::make_coord(3, 7),
                                               cute::make_coord(1, 1))) == 127,
              "CUTLASS SM120 CLayout changed");

static_assert(a_row(0, 0) == 0 && a_k(0, 0, 0) == 0 &&
                  a_row(0, 3) == 8 && a_k(0, 3, 7) == 39 &&
                  a_row(31, 0) == 7 && a_k(31, 0, 0) == 24 &&
                  a_row(31, 3) == 15 && a_k(31, 3, 7) == 63,
              "SM120 m16k64 A-register mapping changed");
static_assert(b_col(0) == 0 && b_k(0, 0, 0) == 0 &&
                  b_k(0, 1, 7) == 39 && b_col(31) == 7 &&
                  b_k(31, 0, 0) == 24 && b_k(31, 1, 7) == 63,
              "SM120 k64n8 B-register mapping changed");
static_assert(sfa_row(0) == 0 && sfa_row(2) == 0 &&
                  sfa_row(29) == 15 && sfa_row(31) == 15 &&
                  sfb_col(0) == 0 && sfb_col(3) == 0 &&
                  sfb_col(28) == 7 && sfb_col(31) == 7 &&
                  sf_k(0) == 0 && sf_k(3) == 48,
              "SM120 UE4M3 scale-register mapping changed");

static_assert(c_row(0, 0) == 0 && c_col(0, 0) == 0 &&
                  c_row(0, 3) == 8 && c_col(0, 3) == 1 &&
                  c_row(31, 0) == 7 && c_col(31, 0) == 6 &&
                  c_row(31, 3) == 15 && c_col(31, 3) == 7,
              "SM120 m16n8 accumulator mapping changed");

template <int Rows>
__device__ __forceinline__ void store_atom(float (&dst)[Rows][kTileTokens],
                                           int row_base, int n_base,
                                           const float (&acc)[4]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = c_row(lane, i);
    if (row_base + row < Rows) {
      dst[row_base + row][n_base + c_col(lane, i)] = acc[i];
    }
  }
}

template <int Rows, class Storage>
__device__ __forceinline__ void qk_atom(Storage& s, int row_base, int n_base) {
  const int lane = threadIdx.x & 31;
  const int a_k_lane = (lane & 3) * 8;
  const int a_row_low = lane >> 2;
  const int b_col = lane >> 2;
  const int tile_token = n_base + b_col;
  uint32_t a[4];
  uint32_t b[2];
  float acc[4] = {};

#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int d = chunk * 64 + half * 32 + a_k_lane;
      a[half * 2] = pack8([&](int i) {
        return row_base + a_row_low < Rows
                   ? nibble(s.q[row_base + a_row_low], d + i)
                   : uint8_t{0};
      });
      a[half * 2 + 1] = pack8([&](int i) {
        return row_base + a_row_low + 8 < Rows
                   ? nibble(s.q[row_base + a_row_low + 8], d + i)
                   : uint8_t{0};
      });
      b[half] = pack8([&](int i) {
        return nibble(s.cache[tile_token], d + i);
      });
    }

    uint8_t sf_a[4];
    uint8_t sf_b[4];
    const int sf_row = (lane & 1) * 8 + (lane >> 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sf_a[i] = row_base + sf_row < Rows
                    ? s.q_sf[row_base + sf_row][chunk * 4 + i]
                    : one_ue4m3();
      sf_b[i] = s.cache_sf[tile_token][chunk * 4 + i];
    }
    mma(a, b, pack4(sf_a), pack4(sf_b), acc);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int d = chunk * 64 + half * 32 + a_k_lane;
      a[half * 2] = pack8([&](int i) {
        return row_base + a_row_low < Rows
                   ? nibble(s.q_res[row_base + a_row_low], d + i)
                   : uint8_t{0};
      });
      a[half * 2 + 1] = pack8([&](int i) {
        return row_base + a_row_low + 8 < Rows
                   ? nibble(s.q_res[row_base + a_row_low + 8], d + i)
                   : uint8_t{0};
      });
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sf_a[i] = row_base + sf_row < Rows
                    ? s.q_res_sf[row_base + sf_row][chunk * 4 + i]
                    : one_ue4m3();
    }
    mma(a, b, pack4(sf_a), pack4(sf_b), acc);
  }
  store_atom(s.score, row_base, n_base, acc);
}

__device__ __forceinline__ void quantize_prefill_p(PrefillSharedStorage& s) {
  constexpr int kBlocks = kTileTokens / 16;
  for (int item = threadIdx.x; item < kPrefillRows * kBlocks;
       item += blockDim.x) {
    const int row = item / kBlocks;
    const int block = item % kBlocks;
    const int token_base = block * 16;
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      maximum = fmaxf(maximum, s.score[row][token_base + i]);
    }
    uint8_t sf =
        ue4m3(maximum > 0.0f ? maximum * kFp4ScaleTarget / 6.0f : 1.0f);
    float scale = decode_ue4m3(sf);
    if (!(scale > 0.0f)) {
      sf = one_ue4m3();
      scale = 1.0f;
    }
    s.p_sf[row][block] = sf;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float normalized[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        normalized[i] =
            s.score[row][token_base + half * 8 + i] * kFp4ScaleTarget /
            scale;
      }
      reinterpret_cast<uint32_t*>(s.p[row] + block * 8)[half] =
          flashinfer::math::fp32_vec_to_e2m1(normalized);
    }
  }
}

__device__ __forceinline__ uint32_t load_prefill_v_fragment(
    PrefillSharedStorage& s, int dim_group, uint32_t (&a)[4]) {
  const int lane = threadIdx.x & 31;
  uint8_t local_sf[4];
#pragma unroll
  for (int reg = 0; reg < 4; ++reg) {
    const int dim = dim_group * 16 + a_row(lane, reg);
    const int token_base = a_k(lane, reg, 0);
    float values[8];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int token = token_base + i;
      values[i] = decode_e2m1(nibble(s.cache[token], dim)) *
                  decode_ue4m3(s.cache_sf[token][dim_group]);
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
    maximum = fmaxf(
        maximum, __shfl_xor_sync(0xffffffff, maximum, 1, 4));
    uint8_t sf = ue4m3(maximum > 0.0f ? maximum / 6.0f : 1.0f);
    float scale = decode_ue4m3(sf);
    if (!(scale > 0.0f)) {
      sf = one_ue4m3();
      scale = 1.0f;
    }
    float normalized[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) normalized[i] = values[i] / scale;
    a[reg] = flashinfer::math::fp32_vec_to_e2m1(normalized);
    local_sf[reg] = sf;
  }

  uint8_t sf_a[4];
  const int dim_half = lane & 1;
#pragma unroll
  for (int block = 0; block < 4; ++block) {
    const int source_lane = 2 * (block & 1) + dim_half;
    const int source_reg = 2 * (block / 2) + dim_half;
    sf_a[block] = static_cast<uint8_t>(__shfl_sync(
        0xffffffff, local_sf[source_reg], source_lane, 4));
  }
  return pack4(sf_a);
}

__device__ __forceinline__ void prefill_pv_atom(
    PrefillSharedStorage& s, int row_group, const uint32_t (&a)[4],
    uint32_t packed_sf_a, float (&acc)[4]) {
  const int lane = threadIdx.x & 31;
  const int row = row_group * 8 + b_col(lane);
  uint32_t b[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int token = half * 32 + (lane & 3) * 8;
    b[half] = *reinterpret_cast<const uint32_t*>(s.p[row] + token / 2);
  }
  uint8_t sf_b[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sf_b[i] = s.p_sf[row][i];
    acc[i] = 0.0f;
  }
  mma(a, b, packed_sf_a, pack4(sf_b), acc);
}

__device__ __forceinline__ void decode_qk_atom(DecodeSharedStorage& s,
                                                int token_base) {
  const int lane = threadIdx.x & 31;
  const int a_k_lane = (lane & 3) * 8;
  const int a_row_low = lane >> 2;
  const int q_head = lane >> 2;
  uint32_t a[4];
  uint32_t b[2];
  float acc[4] = {};

#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int d = chunk * 64 + half * 32 + a_k_lane;
      a[half * 2] = pack8([&](int i) {
        return nibble(s.cache[token_base + a_row_low], d + i);
      });
      a[half * 2 + 1] = pack8([&](int i) {
        return nibble(s.cache[token_base + a_row_low + 8], d + i);
      });
      b[half] = pack8([&](int i) {
        return q_head < kGroupSize ? nibble(s.q[q_head], d + i) : uint8_t{0};
      });
    }

    uint8_t sf_a[4];
    uint8_t sf_b[4];
    const int sf_row = (lane & 1) * 8 + (lane >> 2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sf_a[i] = s.cache_sf[token_base + sf_row][chunk * 4 + i];
      sf_b[i] = q_head < kGroupSize ? s.q_sf[q_head][chunk * 4 + i]
                                    : one_ue4m3();
    }
    mma(a, b, pack4(sf_a), pack4(sf_b), acc);
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int token = token_base + c_row(lane, i);
    const int head = c_col(lane, i);
    if (head < kGroupSize) s.score[head][token] = acc[i];
  }
}

__device__ __forceinline__ void decode_pv_atom(DecodeSharedStorage& s,
                                                int dim_group,
                                                float (&acc)[4]) {
  const int lane = threadIdx.x & 31;
  const int a_k_lane = (lane & 3) * 8;
  const int a_row_low = lane >> 2;
  const int head = lane >> 2;
  const int dim_base = dim_group * 16;
  uint32_t a[4];
  uint32_t b[2];

#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int k = half * 32 + a_k_lane;
    a[half * 2] = pack8([&](int i) {
      return nibble(s.cache[k + i], dim_base + a_row_low);
    });
    a[half * 2 + 1] = pack8([&](int i) {
      return nibble(s.cache[k + i], dim_base + a_row_low + 8);
    });
    b[half] = pack8([&](int i) {
      return head < kGroupSize ? nibble(s.p[dim_group][head], k + i)
                               : uint8_t{0};
    });
  }

  uint8_t sf_a[4];
  uint8_t sf_b[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sf_a[i] = one_ue4m3();
    sf_b[i] = head < kGroupSize ? s.p_sf[dim_group][head][i]
                                : one_ue4m3();
  }
  acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
  mma(a, b, pack4(sf_a), pack4(sf_b), acc);
}

__global__ __launch_bounds__(256, 2) void decode_kernel(Params p) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
    atomicAdd(&g_decode_launches, 1ULL);
  }
  __shared__ DecodeSharedStorage s;
  const int q_idx = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int active_splits = p.split_counts[q_idx];
  if (active_splits < 1 || active_splits > kDecodeSplits ||
      split >= active_splits) {
    return;
  }
  const int page_begin = p.kv_indptr[q_idx];
  const int page_end = p.kv_indptr[q_idx + 1];
  const int num_pages = page_end - page_begin;
  const int kv_len = num_pages
                         ? (num_pages - 1) * kPageSize + p.kv_last_page_len[q_idx]
                         : 0;
  const int num_tiles = (kv_len + kTileTokens - 1) / kTileTokens;
  const int tiles_per_split =
      (num_tiles + active_splits - 1) / active_splits;
  const int token_begin = min(kv_len, split * tiles_per_split * kTileTokens);
  const int token_end =
      min(kv_len, token_begin + tiles_per_split * kTileTokens);
  if (token_begin == token_end) {
    if (tid < kGroupSize) {
      const int q_head = kv_head * kGroupSize + tid;
      p.partial_lse[(static_cast<int64_t>(q_idx) * kNumQHeads + q_head) *
                        kDecodeSplits +
                    split] = -CUDART_INF_F;
    }
    return;
  }

  if (tid < kGroupSize * kScaleCols) {
    const int head = tid / kScaleCols;
    const int block = tid % kScaleCols;
    const int q_head = kv_head * kGroupSize + head;
    float values[16];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      values[i] = __bfloat162float(
          p.q[static_cast<int64_t>(q_idx) * p.q_stride_token +
              static_cast<int64_t>(q_head) * p.q_stride_head + block * 16 + i]);
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
    uint8_t sf = ue4m3(maximum > 0.0f ? maximum / 6.0f : 1.0f);
    float scale = decode_ue4m3(sf);
    if (!(scale > 0.0f)) {
      sf = one_ue4m3();
      scale = 1.0f;
    }
    s.q_sf[head][block] = sf;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float normalized[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        normalized[i] = values[half * 8 + i] / scale;
      }
      reinterpret_cast<uint32_t*>(s.q[head] + block * 8)[half] =
          flashinfer::math::fp32_vec_to_e2m1(normalized);
    }
  }
  if (tid < kGroupSize) {
    s.row_max[tid] = -CUDART_INF_F;
    s.row_sum[tid] = 0.0f;
  }
  float out_acc[2][4] = {};
  __syncthreads();

  for (int token_base = token_begin; token_base < token_end;
       token_base += kTileTokens) {
    stage_cache_tile<false>(p, s, page_begin, kv_head, token_base, token_end);
    __syncthreads();
    if (warp < 4) decode_qk_atom(s, warp * 16);
    __syncthreads();

    if (warp < kGroupSize) {
      const int tile_len = min(kTileTokens, token_end - token_base);
      const int t0 = lane;
      const int t1 = lane + 32;
      float score0 = t0 < tile_len ? s.score[warp][t0] * p.qk_scale
                                   : -CUDART_INF_F;
      float score1 = t1 < tile_len ? s.score[warp][t1] * p.qk_scale
                                   : -CUDART_INF_F;
      float tile_max = fmaxf(score0, score1);
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        tile_max = fmaxf(tile_max,
                         __shfl_down_sync(0xffffffff, tile_max, delta));
      }
      tile_max = __shfl_sync(0xffffffff, tile_max, 0);
      const float previous_max = s.row_max[warp];
      const float next_max = fmaxf(previous_max, tile_max);
      const float old_scale =
          isfinite(previous_max)
              ? flashinfer::math::ptx_exp2(
                    (previous_max - next_max) * kLog2E)
              : 0.0f;
      const float weight0 =
          t0 < tile_len
              ? flashinfer::math::ptx_exp2(
                    (score0 - next_max) * kLog2E)
              : 0.0f;
      const float weight1 =
          t1 < tile_len
              ? flashinfer::math::ptx_exp2(
                    (score1 - next_max) * kLog2E)
              : 0.0f;
      s.score[warp][t0] = weight0;
      s.score[warp][t1] = weight1;
      float tile_sum = weight0 + weight1;
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        tile_sum += __shfl_down_sync(0xffffffff, tile_sum, delta);
      }
      if (lane == 0) {
        s.row_rescale[warp] = old_scale;
        s.row_sum[warp] = s.row_sum[warp] * old_scale + tile_sum;
        s.row_max[warp] = next_max;
      }
    }
    __syncthreads();

#pragma unroll
    for (int wave = 0; wave < 2; ++wave) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int head = c_col(lane, i);
        if (head < kGroupSize) out_acc[wave][i] *= s.row_rescale[head];
      }
    }

    stage_cache_tile<true>(p, s, page_begin, kv_head, token_base, token_end);
    __syncthreads();
    constexpr int kPBlocks = kScaleCols * kGroupSize * (kTileTokens / 16);
    for (int item = tid; item < kPBlocks; item += blockDim.x) {
      const int token_group = item % (kTileTokens / 16);
      const int head = (item / (kTileTokens / 16)) % kGroupSize;
      const int dim_group = item / ((kTileTokens / 16) * kGroupSize);
      float values[16];
      float maximum = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int t = token_group * 16 + i;
        values[i] = s.score[head][t] *
                    decode_ue4m3(s.cache_sf[t][dim_group]) * p.v_scale;
        maximum = fmaxf(maximum, values[i]);
      }
      uint8_t sf = ue4m3(maximum > 0.0f ? maximum / 6.0f : 1.0f);
      float scale = decode_ue4m3(sf);
      if (!(scale > 0.0f)) {
        sf = one_ue4m3();
        scale = 1.0f;
      }
      s.p_sf[dim_group][head][token_group] = sf;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float normalized[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          normalized[i] = values[half * 8 + i] / scale;
        }
        reinterpret_cast<uint32_t*>(
            s.p[dim_group][head] + token_group * 8)[half] =
            flashinfer::math::fp32_vec_to_e2m1(normalized);
      }
    }
    __syncthreads();

#pragma unroll
    for (int wave = 0; wave < 2; ++wave) {
      float acc[4];
      decode_pv_atom(s, wave * 8 + warp, acc);
#pragma unroll
      for (int i = 0; i < 4; ++i) out_acc[wave][i] += acc[i];
    }
    __syncthreads();
  }

#pragma unroll
  for (int wave = 0; wave < 2; ++wave) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int head = c_col(lane, i);
      if (head < kGroupSize) {
        const int q_head = kv_head * kGroupSize + head;
        const int dim = (wave * 8 + warp) * 16 + c_row(lane, i);
        const int64_t base =
            ((static_cast<int64_t>(q_idx) * kNumQHeads + q_head) *
                 kDecodeSplits +
             split) *
            kHeadDim;
        p.partial_out[base + dim] =
            s.row_sum[head] > 0.0f ? out_acc[wave][i] / s.row_sum[head]
                                   : 0.0f;
      }
    }
  }
  if (tid < kGroupSize) {
    const int q_head = kv_head * kGroupSize + tid;
    p.partial_lse[(static_cast<int64_t>(q_idx) * kNumQHeads + q_head) *
                      kDecodeSplits +
                  split] = s.row_sum[tid] > 0.0f
                               ? s.row_max[tid] + logf(s.row_sum[tid])
                               : -CUDART_INF_F;
  }
}

__global__ __launch_bounds__(256, 1) void prefill_kernel(Params p) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
    atomicAdd(&g_prefill_launches, 1ULL);
  }
  __shared__ PrefillSharedStorage s;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int kv_head = blockIdx.y;

  int tile_ordinal = blockIdx.x;
  int request = 0;
  int q_len = 0;
  for (; request < p.batch_size; ++request) {
    q_len = p.q_indptr[request + 1] - p.q_indptr[request];
    const int request_tiles = (q_len + kPrefillQTile - 1) / kPrefillQTile;
    if (tile_ordinal < request_tiles) break;
    tile_ordinal -= request_tiles;
  }
  if (request == p.batch_size) return;

  const int q_local = tile_ordinal * kPrefillQTile;
  const int q_count = min(kPrefillQTile, q_len - q_local);
  const int q_idx = p.q_indptr[request] + q_local;
  const int page_begin = p.kv_indptr[request];
  const int page_end = p.kv_indptr[request + 1];
  const int num_pages = page_end - page_begin;
  const int kv_len = num_pages
                         ? (num_pages - 1) * kPageSize + p.kv_last_page_len[request]
                         : 0;
  const int visible_last =
      max(0, min(kv_len, kv_len - q_len + q_local + q_count));

  for (int item = tid; item < kPrefillRows * kScaleCols; item += blockDim.x) {
    const int row = item / kScaleCols;
    const int block = item % kScaleCols;
    const int query = row / kGroupSize;
    const int q_head = kv_head * kGroupSize + row % kGroupSize;
    float values[16];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      values[i] = query < q_count
                      ? __bfloat162float(
                            p.q[static_cast<int64_t>(q_idx + query) * p.q_stride_token +
                                static_cast<int64_t>(q_head) * p.q_stride_head +
                                block * 16 + i])
                      : 0.0f;
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
    uint8_t sf = ue4m3(maximum > 0.0f ? maximum / 6.0f : 1.0f);
    float scale = decode_ue4m3(sf);
    if (!(scale > 0.0f)) {
      sf = one_ue4m3();
      scale = 1.0f;
    }
    s.q_sf[row][block] = sf;
    uint32_t packed[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float normalized[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        normalized[i] = values[half * 8 + i] / scale;
      }
      packed[half] = flashinfer::math::fp32_vec_to_e2m1(normalized);
      reinterpret_cast<uint32_t*>(s.q[row] + block * 8)[half] = packed[half];
    }
    maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      values[i] -= decode_e2m1(static_cast<uint8_t>(
                       packed[i / 8] >> (4 * (i % 8)))) *
                   scale;
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
    sf = ue4m3(maximum > 0.0f ? maximum / 6.0f : 1.0f);
    scale = decode_ue4m3(sf);
    if (!(scale > 0.0f)) {
      sf = one_ue4m3();
      scale = 1.0f;
    }
    s.q_res_sf[row][block] = sf;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float normalized[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        normalized[i] = values[half * 8 + i] / scale;
      }
      reinterpret_cast<uint32_t*>(s.q_res[row] + block * 8)[half] =
          flashinfer::math::fp32_vec_to_e2m1(normalized);
    }
  }
  if (tid < kPrefillRows) {
    s.row_max[tid] = -CUDART_INF_F;
    s.row_sum[tid] = 0.0f;
    s.row_rescale[tid] = 1.0f;
  }

  constexpr int kPvTasks = kPrefillDimGroups * kPrefillRowGroups;
  constexpr int kPvTasksPerWarp = kPrefillPvWaves * kPrefillRowGroups;
  static_assert(kPvTasks == 96 && kPvTasksPerWarp == 12);
  float out_acc[kPvTasksPerWarp][4] = {};
  __syncthreads();

  for (int token_base = 0; token_base < visible_last; token_base += kTileTokens) {
    stage_cache_tile<false>(p, s, page_begin, kv_head, token_base, visible_last);
    __syncthreads();
#pragma unroll
    for (int row_group = 0; row_group < kPrefillRows / 16; ++row_group) {
      qk_atom<kPrefillRows>(s, row_group * 16, warp * 8);
    }
    __syncthreads();

#pragma unroll
    for (int row_group = 0; row_group < kPrefillRows / 16; ++row_group) {
      const int row_in_group = tid / 16;
      const int sublane = tid & 15;
      const int row = row_group * 16 + row_in_group;
      const int query = row / kGroupSize;
      const int row_visible =
          query < q_count
              ? max(0, min(kv_len, kv_len - q_len + q_local + query + 1))
              : 0;
      if (query < q_count && token_base < row_visible) {
        float local_max = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = sublane + i * 16;
          const int logical_token = token_base + t;
          const float value = logical_token < row_visible
                                  ? s.score[row][t] * p.qk_scale
                                  : -CUDART_INF_F;
          local_max = fmaxf(local_max, value);
        }
        const unsigned subgroup_mask =
            0xffffu << (((threadIdx.x & 31) >> 4) * 16);
#pragma unroll
        for (int delta = 8; delta > 0; delta >>= 1) {
          local_max = fmaxf(
              local_max,
              __shfl_down_sync(subgroup_mask, local_max, delta, 16));
        }
        const float tile_max =
            __shfl_sync(subgroup_mask, local_max, 0, 16);
        const float previous_max = s.row_max[row];
        const float next_max = fmaxf(previous_max, tile_max);
        const float old_scale =
            isfinite(previous_max)
                ? flashinfer::math::ptx_exp2(
                      (previous_max - next_max) * kLog2E)
                : 0.0f;
        float local_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int t = sublane + i * 16;
          const int logical_token = token_base + t;
          const float weight =
              logical_token < row_visible
                  ? flashinfer::math::ptx_exp2(
                        (s.score[row][t] * p.qk_scale - next_max) * kLog2E)
                  : 0.0f;
          s.score[row][t] = weight;
          local_sum += weight;
        }
#pragma unroll
        for (int delta = 8; delta > 0; delta >>= 1) {
          local_sum += __shfl_down_sync(subgroup_mask, local_sum, delta, 16);
        }
        if (sublane == 0) {
          s.row_rescale[row] = old_scale;
          s.row_sum[row] = s.row_sum[row] * old_scale + local_sum;
          s.row_max[row] = next_max;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          s.score[row][sublane + i * 16] = 0.0f;
        }
        if (sublane == 0) s.row_rescale[row] = 1.0f;
      }
      __syncthreads();
    }

    quantize_prefill_p(s);
#pragma unroll
    for (int slot = 0; slot < kPvTasksPerWarp; ++slot) {
      const int row_group = slot % kPrefillRowGroups;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = row_group * 8 + c_col(lane, i);
        out_acc[slot][i] *= s.row_rescale[row];
      }
    }

    stage_cache_tile<true>(p, s, page_begin, kv_head, token_base, visible_last);
    __syncthreads();
#pragma unroll
    for (int wave = 0; wave < kPrefillPvWaves; ++wave) {
      const int dim_group = warp + wave * kPrefillWarps;
      uint32_t v_fragment[4];
      const uint32_t packed_v_sf =
          load_prefill_v_fragment(s, dim_group, v_fragment);
#pragma unroll
      for (int row_group = 0; row_group < kPrefillRowGroups; ++row_group) {
        const int slot = wave * kPrefillRowGroups + row_group;
        float acc[4];
        prefill_pv_atom(s, row_group, v_fragment, packed_v_sf, acc);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          out_acc[slot][i] += acc[i];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int slot = 0; slot < kPvTasksPerWarp; ++slot) {
    const int wave = slot / kPrefillRowGroups;
    const int dim_group = warp + wave * kPrefillWarps;
    const int row_group = slot % kPrefillRowGroups;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = row_group * 8 + c_col(lane, i);
      const int query = row / kGroupSize;
      if (query < q_count) {
        const int q_head = kv_head * kGroupSize + row % kGroupSize;
        const int out_dim = dim_group * 16 + c_row(lane, i);
        const float value =
            s.row_sum[row] > 0.0f
                ? out_acc[slot][i] * p.v_scale /
                      (s.row_sum[row] * kFp4ScaleTarget)
                : 0.0f;
        p.out[static_cast<int64_t>(q_idx + query) * p.out_stride_token +
              static_cast<int64_t>(q_head) * p.out_stride_head + out_dim] =
            __float2bfloat16_rn(value);
      }
    }
  }
  if (tid < kPrefillRows) {
    const int query = tid / kGroupSize;
    if (query < q_count) {
      const int q_head = kv_head * kGroupSize + tid % kGroupSize;
      p.lse[static_cast<int64_t>(q_idx + query) * p.lse_stride_token + q_head] =
          s.row_sum[tid] > 0.0f
              ? s.row_max[tid] + logf(s.row_sum[tid])
              : -CUDART_INF_F;
    }
  }
}

__global__ __launch_bounds__(64) void merge_decode_kernel(Params p) {
  const int q_idx = blockIdx.x;
  const int q_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int dim = threadIdx.x * 4;
  const int64_t lse_base =
      (static_cast<int64_t>(q_idx) * kNumQHeads + q_head) * kDecodeSplits;
  const int active_splits = p.split_counts[q_idx];
  if (active_splits < 1 || active_splits > kDecodeSplits) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p.out[static_cast<int64_t>(q_idx) * p.out_stride_token +
            static_cast<int64_t>(q_head) * p.out_stride_head + dim + i] =
          __float2bfloat16_rn(CUDART_NAN_F);
    }
    if (tid == 0) {
      p.lse[static_cast<int64_t>(q_idx) * p.lse_stride_token + q_head] =
          CUDART_NAN_F;
    }
    return;
  }
  __shared__ float reduction[kDecodeSplits];
  __shared__ float weight[kDecodeSplits];
  __shared__ float merged_lse;

  reduction[tid] = tid < active_splits ? p.partial_lse[lse_base + tid]
                                       : -CUDART_INF_F;
  __syncthreads();
  for (int stride = kDecodeSplits / 2; stride > 0; stride >>= 1) {
    if (tid < stride) reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
    __syncthreads();
  }
  const float maximum = reduction[0];
  const float value = tid < active_splits ? p.partial_lse[lse_base + tid]
                                          : -CUDART_INF_F;
  const float unnormalized = isfinite(value)
                                 ? flashinfer::math::ptx_exp2(
                                       (value - maximum) * kLog2E)
                                 : 0.0f;
  weight[tid] = unnormalized;
  reduction[tid] = unnormalized;
  __syncthreads();
  for (int stride = kDecodeSplits / 2; stride > 0; stride >>= 1) {
    if (tid < stride) reduction[tid] += reduction[tid + stride];
    __syncthreads();
  }
  const float total = reduction[0];
  weight[tid] = total > 0.0f ? weight[tid] / total : 0.0f;
  if (tid == 0) {
    merged_lse = total > 0.0f ? maximum + logf(total) : -CUDART_INF_F;
  }
  __syncthreads();

  float output[4] = {};
#pragma unroll 1
  for (int split = 0; split < active_splits; ++split) {
    const float scale = weight[split];
    if (scale > 0.0f) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        output[i] += p.partial_out[(lse_base + split) * kHeadDim + dim + i] * scale;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p.out[static_cast<int64_t>(q_idx) * p.out_stride_token +
          static_cast<int64_t>(q_head) * p.out_stride_head + dim + i] =
        __float2bfloat16_rn(output[i]);
  }
  if (tid == 0) {
    p.lse[static_cast<int64_t>(q_idx) * p.lse_stride_token + q_head] = merged_lse;
  }
}

}  // namespace detail

template <bool Decode>
inline cudaError_t launch(const Params& params, cudaStream_t stream) {
  if (params.num_q_tokens == 0) return cudaSuccess;
  if constexpr (Decode) {
    detail::decode_kernel
        <<<dim3(params.num_q_tokens, kNumKVHeads, kDecodeSplits), 256, 0,
           stream>>>(params);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    detail::merge_decode_kernel
        <<<dim3(params.num_q_tokens, kNumQHeads), 64, 0, stream>>>(params);
    return cudaGetLastError();
  } else {
    const int max_tiles =
        (params.num_q_tokens + (kPrefillQTile - 1) * params.batch_size) /
        kPrefillQTile;
    detail::prefill_kernel
        <<<dim3(max_tiles, kNumKVHeads), 256, 0, stream>>>(params);
    return cudaGetLastError();
  }
}

}  // namespace flashinfer::nvfp4_native_attention_sm120::native_warp
