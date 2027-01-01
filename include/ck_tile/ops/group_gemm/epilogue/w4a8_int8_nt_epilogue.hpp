// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nt_epilogue.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_pipeline.hpp"

#include <cstdint>
#include <type_traits>

namespace ck_tile {

using W4a8KernelArgs  = GemmTransKernelArg;
using W4a8ScaleArgs   = ck_tile_hcu_grouped_gemm_int8_scale_v2;
using W4a8Mmac        = WarpGemmAttributeMmacImplI8I8I32M16N16K32;
using W4a8MmacTransC  = WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC;

constexpr int W4a8WaveSize      = 64;
constexpr int W4a8WavesPerBlock = 4;
constexpr int W4a8FallbackBlockN = W4a8WavesPerBlock * W4a8Mmac::kN;

/// Unpacks 4 pairs of K-contiguous signed INT4 values into MMAC INT8 B fragment pairs
/// scaled by 16 (sign-aligned in the upper nibble of each byte).
CK_TILE_DEVICE W4a8Mmac::BVecType w4a8_unpack_nibble_pair(uint32_t packed)
{
    constexpr uint32_t HighNibble = 0xf0f0f0f0u;
    const uint32_t high           = packed & HighNibble;
    const uint32_t low            = (packed << 4) & HighNibble;
    const ext_vector_t<uint32_t, 2> bytes{__builtin_amdgcn_perm(low, high, 0x05010400u),
                                          __builtin_amdgcn_perm(low, high, 0x07030602u)};
    return bit_cast<W4a8Mmac::BVecType>(bytes);
}

/// Unpacks a 32-bit packed INT4 register into an MMAC B operand fragment.
/// When SwizzleABytes is enabled, A bytes are already grouped even/odd in LDS, so no perm is needed.
template <bool SwizzleABytes = false>
CK_TILE_DEVICE grouped_int8_nt_wasp_core_detail::frag_a_t w4a8_unpack_b_frag(uint32_t raw)
{
    using grouped_int8_nt_wasp_core_detail::frag_a_t;
    const uint32_t evens = raw & 0xf0f0f0f0u;
    const uint32_t odds  = (raw << 4) & 0xf0f0f0f0u;
    if constexpr(SwizzleABytes)
        return frag_a_t{int32_t(evens), int32_t(odds)};
    else
        return frag_a_t{int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                        int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
}

/// Removes the 16x nibble-unpack factor and applies per-row A and per-column B FP32 scales.
template <typename C>
CK_TILE_DEVICE C w4a8_dequantize(int32_t value, float scale_a, float scale_b)
{
    return type_convert<C>((static_cast<float>(value / 16) * scale_a) * scale_b);
}

CK_TILE_DEVICE uint32_t w4a8_round_bf16_high_bits(float value)
{
    using int8_nt_paired_fast::bf16_add_rne;
    using int8_nt_paired_fast::bf16_lsb;
    const uint32_t bits    = bit_cast<uint32_t>(value);
    const uint32_t rounded = bf16_add_rne(bits, bf16_lsb(bits));
    const uint32_t nan     = bits | ((bits & 0xffffu) ? 0x10000u : 0u);
    return value != value ? nan : rounded;
}

/// Converts and stores 4 adjacent transposed MMAC accumulators using packed FP32 muls
/// and optional dwordx2 coalesced BF16/FP16 global writeback.
template <class C, bool PackBf16, bool GlobalStore = false, bool StreamC = false>
CK_TILE_DEVICE void w4a8_store_mmac_packed(void* dst_ptr,
                                           int r0,
                                           int r1,
                                           int r2,
                                           int r3,
                                           float sa,
                                           const float (&sb)[4])
{
    auto* dst = __builtin_assume_aligned(dst_ptr, 8);
    uint32_t out[2];
    if constexpr(std::is_same_v<C, bf16_t>)
    {
        using int8_nt_paired_fast::FloatPair;
        using int8_nt_paired_fast::pk_mul;
        const FloatPair scale_a{sa, sa};
        const auto low  = pk_mul(pk_mul(FloatPair{float(r0 >> 4), float(r1 >> 4)}, scale_a),
                                 FloatPair{sb[0], sb[1]});
        const auto high = pk_mul(pk_mul(FloatPair{float(r2 >> 4), float(r3 >> 4)}, scale_a),
                                 FloatPair{sb[2], sb[3]});
        if constexpr(PackBf16 &&
                     CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
        {
            using int8_nt_paired_fast::bf16_pack_halves;
            out[0] = bf16_pack_halves(w4a8_round_bf16_high_bits(low[0]),
                                      w4a8_round_bf16_high_bits(low[1]));
            out[1] = bf16_pack_halves(w4a8_round_bf16_high_bits(high[0]),
                                      w4a8_round_bf16_high_bits(high[1]));
        }
        else
        {
            const C vals[] = {type_convert<C>(low[0]),
                              type_convert<C>(low[1]),
                              type_convert<C>(high[0]),
                              type_convert<C>(high[1])};
            __builtin_memcpy(out, vals, sizeof(out));
        }
    }
    else
    {
        // Use scalar FP32 multiplies for FP16 so rounding matches IEEE scalar reference
        // (gfx936 v_pk_mul_f32 can differ by 1 ULP on random FP32 scales).
        const C vals[] = {type_convert<C>((static_cast<float>(r0 >> 4) * sa) * sb[0]),
                          type_convert<C>((static_cast<float>(r1 >> 4) * sa) * sb[1]),
                          type_convert<C>((static_cast<float>(r2 >> 4) * sa) * sb[2]),
                          type_convert<C>((static_cast<float>(r3 >> 4) * sa) * sb[3])};
        __builtin_memcpy(out, vals, sizeof(out));
    }
    if constexpr(GlobalStore)
    {
        uint64_t packed64;
        __builtin_memcpy(&packed64, out, sizeof(packed64));
        if constexpr(StreamC)
            asm volatile(
                "global_store_dwordx2 %0, %1, off glc slc\n" ::"v"(dst), "v"(packed64) : "memory");
        else
            asm volatile("global_store_dwordx2 %0, %1, off\n" ::"v"(dst), "v"(packed64) : "memory");
    }
    else
    {
        __builtin_memcpy(dst, out, sizeof(out));
    }
}

/// Reduces KParts > 1 INT32 accumulators through shared memory into k_part == 0.
/// Returns true if the calling wave is a non-zero partition that may immediately exit.
template <int MIters, int N16Tiles, int WavesN, int KParts>
CK_TILE_DEVICE bool w4a8_reduce_kparts_smem(
    void* smem,
    int k_part,
    int n_wave,
    int lane,
    grouped_int8_nt_wasp_core_detail::frag_c_t (&acc)[MIters][N16Tiles])
{
    if constexpr(KParts <= 1)
        return k_part > 0;

    __syncthreads();
    auto* red_base         = static_cast<int32_t*>(smem);
    constexpr int Slice    = MIters * N16Tiles * WavesN * W4a8WaveSize * 4;
    const int wave_lane_4  = (n_wave * W4a8WaveSize + lane) * 4;
    if(k_part > 0)
    {
        auto* dst = red_base + (k_part - 1) * Slice + wave_lane_4;
        #pragma unroll
        for(int i = 0; i < MIters; ++i)
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const int idx = (i * N16Tiles + nt) * WavesN * W4a8WaveSize * 4;
                dst[idx + 0]  = acc[i][nt][0];
                dst[idx + 1]  = acc[i][nt][1];
                dst[idx + 2]  = acc[i][nt][2];
                dst[idx + 3]  = acc[i][nt][3];
            }
    }
    __syncthreads();
    if(k_part > 0)
        return true;

    #pragma unroll
    for(int kp = 1; kp < KParts; ++kp)
    {
        const auto* src = red_base + (kp - 1) * Slice + wave_lane_4;
        #pragma unroll
        for(int i = 0; i < MIters; ++i)
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const int idx = (i * N16Tiles + nt) * WavesN * W4a8WaveSize * 4;
                acc[i][nt][0] += src[idx + 0];
                acc[i][nt][1] += src[idx + 1];
                acc[i][nt][2] += src[idx + 2];
                acc[i][nt][3] += src[idx + 3];
            }
    }
    return false;
}

/// Scale pairs follow the same linear row-major ownership as the reduction.
/// The last iteration can have fewer elements than threads.
template <int N16Tiles, int WavesN, int KParts, int Rows>
struct W4a8KPartScales
{
    static constexpr int BN      = WavesN * N16Tiles * 16;
    static constexpr int Threads = W4a8WaveSize * KParts * WavesN;
    static constexpr int Count   = (Rows * BN + Threads - 1) / Threads;
    float a[Count];
    float b[Count];

    CK_TILE_DEVICE void load(const W4a8ScaleArgs& scale, int mb, int nb, int valid_m, int n)
    {
        #pragma unroll
        for(int j = 0; j < Count; ++j)
        {
            const int pos = j * Threads + threadIdx.x;
            const int row = pos / BN;
            const int col = nb + pos % BN;
            const bool valid = row < valid_m && col < n;
            a[j] = valid && scale.a ? scale.a[int64_t(mb + row) * scale.a_stride] : 1.f;
            b[j] = valid && scale.b ? scale.b[int64_t(col) * scale.b_stride] : 1.f;
        }
    }
};

/// Reduce transposed M16 accumulators in parallel across all waves.
/// The caller ensures that each K partition can overwrite its own LDS slot.
template <typename C, int N16Tiles, int WavesN, int KParts, int SlotBytes, int OutputRows = 16>
CK_TILE_DEVICE void w4a8_store_kparts_parallel(
    void* smem,
    const UniversalGemmKernelArgs<>& arg,
    const W4a8ScaleArgs& scale,
    const grouped_int8_nt_wasp_core_detail::frag_c_t (&acc)[1][N16Tiles],
    int k_part,
    int n_wave,
    int mb,
    int nb,
    int valid_m,
    int n,
    const W4a8KPartScales<N16Tiles, WavesN, KParts, OutputRows>* prefetched = nullptr)
{
    static_assert(OutputRows == 8 || OutputRows == 16);
    constexpr int BM = OutputRows;
    constexpr int BN = WavesN * N16Tiles * 16;
    static_assert(KParts > 1 && SlotBytes >= BM * BN * sizeof(int32_t));
    const int tid  = threadIdx.x;
    const int lane = tid % W4a8WaveSize;
    constexpr int SlotInts = SlotBytes / sizeof(int32_t);
    auto* partial           = reinterpret_cast<int32_t*>(smem);
    #pragma unroll
    for(int nt = 0; nt < N16Tiles; ++nt)
        #pragma unroll
        for(int j = 0; j < BM / 4; ++j)
        {
            const int row = lane / 16 + j * 4;
            const int col = (n_wave * N16Tiles + nt) * 16 + lane % 16;
            partial[k_part * SlotInts + row * BN + col] = acc[0][nt][j];
        }
    __syncthreads();

    #pragma unroll
    for(int off = 0; off < BM * BN; off += W4a8WaveSize * KParts * WavesN)
    {
        const int row = (off + tid) / BN;
        const int col = (off + tid) % BN;
        if(row < valid_m && nb + col < n)
        {
            int32_t sum = 0;
            #pragma unroll
            for(int p = 0; p < KParts; ++p)
                sum += partial[p * SlotInts + off + tid];
            constexpr int Threads = W4a8WaveSize * KParts * WavesN;
            const float sa = prefetched
                                 ? prefetched->a[off / Threads]
                                 : (scale.a ? scale.a[int64_t(mb + row) * scale.a_stride] : 1.f);
            const float sb = prefetched
                                 ? prefetched->b[off / Threads]
                                 : (scale.b ? scale.b[int64_t(nb + col) * scale.b_stride] : 1.f);
            static_cast<C*>(arg.e_ptr)[int64_t(mb + row) * arg.stride_E + nb + col] =
                w4a8_dequantize<C>(sum, sa, sb);
        }
    }
}

/// Two K partitions use B-first MMAC. Each owns one N16 tile, so its scales
/// are independent of its peer and can be prefetched before entering the K loop.
template <int Rows = 8>
struct W4a8PairScales
{
    static constexpr int VecN = Rows / 4;
    float a[VecN];
    float b;

    CK_TILE_DEVICE void load(
        const W4a8ScaleArgs& scale, int mb, int first_n, int lane, int m)
    {
        const int col = first_n + lane % 16;
        b = scale.b ? scale.b[int64_t(col) * scale.b_stride] : 1.f;
        #pragma unroll
        for(int j = 0; j < VecN; ++j)
        {
            const int row = mb + lane / 16 + j * 4;
            a[j] = scale.a && row < m ? scale.a[int64_t(row) * scale.a_stride] : 1.f;
        }
    }

    template <typename C, int WavesN>
    CK_TILE_DEVICE void store(
        int8_t* smem,
        const UniversalGemmKernelArgs<>& arg,
        const grouped_int8_nt_wasp_core_detail::frag_c_t (&acc)[2],
        int part, int n_wave, int mb, int first_n, int lane) const
    {
        using Vec = int __attribute__((ext_vector_type(VecN)));
        constexpr int Slice = WavesN * W4a8WaveSize;
        const int off       = n_wave * W4a8WaveSize + lane;
        auto* partial       = reinterpret_cast<Vec*>(smem);
        // Drain all A reads before reusing LDS. Only the peer's tile goes to LDS.
        __syncthreads();
        Vec own{}, peer{};
        #pragma unroll
        for(int j = 0; j < VecN; ++j)
        {
            own[j]  = part == 0 ? acc[0][j] : acc[1][j];
            peer[j] = part == 0 ? acc[1][j] : acc[0][j];
        }
        partial[part * Slice + off] = peer;
        __syncthreads();
        const Vec sum = own + partial[(1 - part) * Slice + off];
        const int col = first_n + lane % 16;
        #pragma unroll
        for(int j = 0; j < VecN; ++j)
        {
            const int row = mb + lane / 16 + j * 4;
            if(row < arg.M)
                static_cast<C*>(arg.e_ptr)[int64_t(row) * arg.stride_E + col] =
                    w4a8_dequantize<C>(sum[j], a[j], b);
        }
    }
};

/// Scale registers for MMAC with B as the left operand. Each lane writes
/// one column per N tile and four strided rows per M tile.
template <int MIters, int N16Tiles>
struct W4a8ColumnScales
{
    float a[MIters][4];
    float b[N16Tiles];

    template <bool MaskNTail>
    CK_TILE_DEVICE void load(const W4a8ScaleArgs& scale, int mb, int first_n, int lane, int n)
    {
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            const int col = first_n + nt * 16 + lane % 16;
            b[nt] = scale.b && (!MaskNTail || col < n)
                        ? scale.b[int64_t(col) * scale.b_stride]
                        : 1.f;
        }
        #pragma unroll
        for(int m = 0; m < MIters; ++m)
            #pragma unroll
            for(int j = 0; j < 4; ++j)
            {
                const int row = mb + m * 16 + lane / 16 + j * 4;
                a[m][j]       = scale.a ? scale.a[int64_t(row) * scale.a_stride] : 1.f;
            }
    }

    template <typename C, bool MaskNTail>
    CK_TILE_DEVICE void store(
        const UniversalGemmKernelArgs<>& arg,
        const grouped_int8_nt_wasp_core_detail::frag_c_t (&acc)[MIters][N16Tiles],
        int mb, int first_n, int lane, int n) const
    {
        #pragma unroll
        for(int m = 0; m < MIters; ++m)
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const int col = first_n + nt * 16 + lane % 16;
                if(MaskNTail && col >= n)
                    continue;
                #pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    const int row = mb + m * 16 + lane / 16 + j * 4;
                    static_cast<C*>(arg.e_ptr)[int64_t(row) * arg.stride_E + col] =
                        w4a8_dequantize<C>(acc[m][nt][j], a[m][j], b[nt]);
                }
            }
    }
};

// M16 fixed-tail kernels prefetch one row scale and a complete four-column
// vector per lane. Keep the arrays separate so they stay in registers.
template <bool MaskRows, bool MaskNTail, int N16Tiles>
CK_TILE_DEVICE void w4a8_prefetch_m16_scales(const W4a8ScaleArgs& scale,
                                             float& sa,
                                             float (&sb)[N16Tiles][4],
                                             int row,
                                             int first_col,
                                             int m,
                                             int n)
{
    const bool aligned = scale.b && scale.b_stride == 1 &&
                         (reinterpret_cast<uintptr_t>(scale.b) & 15u) == 0;
    #pragma unroll
    for(int nt = 0; nt < N16Tiles; ++nt)
    {
        const int col = first_col + nt * 16;
        if(aligned && (!MaskNTail || col + 4 <= n))
            __builtin_memcpy(sb[nt], __builtin_assume_aligned(scale.b + col, 16), sizeof(sb[nt]));
        else
        {
            #pragma unroll
            for(int j = 0; j < 4; ++j)
                sb[nt][j] = scale.b && (!MaskNTail || col + j < n)
                                ? scale.b[int64_t(col + j) * scale.b_stride]
                                : 1.0f;
        }
    }
    sa = (!MaskRows || row < m) && scale.a ? scale.a[int64_t(row) * scale.a_stride] : 1.0f;
}

/// Shared scale-prefetch + 4x4 MMAC transpose + coalesced dwordx2 epilogue for wideb_xpose
/// and wave_kparts kernels.
template <typename C, int MIters, int N16Tiles, bool MaskRows, bool MaskNTail, bool StreamC = false,
          bool ContiguousColumns = false>
CK_TILE_DEVICE void w4a8_store_mmac_tile(
    const UniversalGemmKernelArgs<>& arg,
    const W4a8ScaleArgs& scale,
    const grouped_int8_nt_wasp_core_detail::frag_c_t (&acc)[MIters][N16Tiles],
    int mb,
    int nb,
    int n_wave,
    int lane,
    int n)
{
    C* const c_base        = static_cast<C*>(arg.e_ptr);
    const int64_t stride_e = arg.stride_E;
    float sb[N16Tiles][4]{};
    const bool vec_sb = scale.b && scale.b_stride == 1 &&
                        (reinterpret_cast<uintptr_t>(scale.b) & 15u) == 0;
    #pragma unroll
    for(int nt = 0; nt < N16Tiles; ++nt)
    {
        const int col_base = nb + (n_wave * N16Tiles + nt) * 16 + (lane / 16) * 4;
        if(vec_sb && (!MaskNTail || col_base + 4 <= n))
            __builtin_memcpy(sb[nt], __builtin_assume_aligned(scale.b + col_base, 16),
                             sizeof(sb[nt]));
        else
        {
            #pragma unroll
            for(int col = 0; col < 4; ++col)
                sb[nt][col] = scale.b && (!MaskNTail || col_base + col < n)
                                  ? scale.b[int64_t(col_base + col) * scale.b_stride]
                                  : 1.0f;
        }
    }
    float sa[MIters];
    #pragma unroll
    for(int i = 0; i < MIters; ++i)
    {
        const int row        = mb + i * 16 + (lane & 15);
        const bool valid_row = !MaskRows || row < arg.M;
        sa[i] = (valid_row && scale.a) ? scale.a[int64_t(row) * scale.a_stride] : 1.0f;
    }
    #pragma unroll
    for(int i = 0; i < MIters; ++i)
    {
        const int row        = mb + i * 16 + (lane & 15);
        const bool valid_row = !MaskRows || row < arg.M;
        C* const row_ptr     = c_base + int64_t(valid_row ? row : 0) * stride_e;
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            const int col_base = nb + (n_wave * N16Tiles + nt) * 16 + (lane / 16) * 4;
            const auto v       = acc[i][nt];
            int r0 = v[0], r1 = v[1], r2 = v[2], r3 = v[3];
            if constexpr(!ContiguousColumns)
                transpose_mmac_4x4(lane, lane / 16, r0, r1, r2, r3);
            if(!valid_row)
                continue;
            if(MaskNTail && col_base >= n)
                continue;
            w4a8_store_mmac_packed<C, true, true, StreamC>(row_ptr + col_base, r0, r1, r2, r3, sa[i], sb[nt]);
        }
    }
}

template <typename C, bool MaskMN, int MTiles, int NTiles>
CK_TILE_DEVICE void w4a8_store_tile(const UniversalGemmKernelArgs<>& arg,
                                    const W4a8ScaleArgs& scale,
                                    const W4a8Mmac::CVecType (&acc)[MTiles][NTiles],
                                    int first_m,
                                    int first_n,
                                    int lane)
{
    const int row_lane = lane / W4a8MmacTransC::kCNLane;
    auto* c            = static_cast<C*>(arg.e_ptr);
    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        const int col = first_n + lane % W4a8MmacTransC::kCNLane + j * W4a8Mmac::kN;
        if(MaskMN && col >= arg.N)
            continue;
        const float sb = scale.b ? scale.b[int64_t{col} * scale.b_stride] : 1.0f;
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
        {
            #pragma unroll
            for(int r = 0; r < W4a8MmacTransC::kCM0PerLane; ++r)
            {
                const int row = first_m + i * W4a8Mmac::kM + row_lane + r * W4a8MmacTransC::kCMLane;
                if(!MaskMN || row < arg.M)
                {
                    const float sa = scale.a ? scale.a[int64_t{row} * scale.a_stride] : 1.0f;
                    c[int64_t{row} * arg.stride_E + col] =
                        w4a8_dequantize<C>(acc[i][j][r], sa, sb);
                }
            }
        }
    }
}

template <bool Aligned, bool MaskMN, int MTiles, int NTiles>
CK_TILE_DEVICE void w4a8_accumulate_fragments(const int8_t* const (&a_row)[MTiles],
                                              const uint8_t* const (&b_row)[NTiles],
                                              W4a8Mmac::CVecType (&acc)[MTiles][NTiles],
                                              int k,
                                              bool valid_k)
{
    W4a8Mmac::AVecType av[MTiles]{};
    uint32_t packed[NTiles]{};

    #pragma unroll
    for(int i = 0; i < MTiles; ++i)
    {
        if(valid_k && (!MaskMN || a_row[i]))
        {
            const auto* addr = a_row[i] + k;
            if constexpr(Aligned)
                addr = static_cast<const int8_t*>(__builtin_assume_aligned(addr, 8));
            __builtin_memcpy(&av[i], addr, sizeof(av[i]));
        }
    }

    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        if(valid_k && (!MaskMN || b_row[j]))
        {
            const auto* addr = b_row[j] + k / 2;
            if constexpr(Aligned)
                addr = static_cast<const uint8_t*>(__builtin_assume_aligned(addr, 4));
            __builtin_memcpy(&packed[j], addr, sizeof(packed[j]));
        }
    }

    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        const auto bv = w4a8_unpack_nibble_pair(packed[j]);
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
            W4a8MmacTransC{}(acc[i][j], av[i], bv);
    }
}

/// General aligned/unaligned masked tile computation fallback shared across all W4A8 NT kernels.
template <typename C, int MTiles, int NTiles, bool Aligned, bool MaskMN>
CK_TILE_DEVICE void w4a8_compute_tile(const UniversalGemmKernelArgs<>& arg,
                                      const W4a8ScaleArgs& scale,
                                      int first_m,
                                      int first_n,
                                      int lane)
{
    constexpr int KPerLane = W4a8Mmac::kABKPerLane;
    const int lane_k       = lane / W4a8Mmac::kAMLane * KPerLane;
    const int lane_m       = lane % W4a8Mmac::kAMLane;
    const int lane_n       = lane % W4a8Mmac::kBNLane;
    const int m            = first_m + lane_m;
    const int n            = first_n + lane_n;
    const auto* a          = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b          = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const int stride_a     = arg.stride_As[0];
    const int stride_b     = arg.stride_Bs[0];

    const int8_t* a_row[MTiles];
    const uint8_t* b_row[NTiles];
    #pragma unroll
    for(int i = 0; i < MTiles; ++i)
    {
        const int row = m + i * W4a8Mmac::kM;
        a_row[i]      = !MaskMN || row < arg.M ? a + int64_t{row} * stride_a + lane_k : nullptr;
    }
    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        const int col = n + j * W4a8Mmac::kN;
        b_row[j]      = !MaskMN || col < arg.N ? b + int64_t{col} * stride_b + lane_k / 2 : nullptr;
    }

    W4a8Mmac::CVecType acc[MTiles][NTiles]{};
    const int full_k = arg.K / W4a8Mmac::kK * W4a8Mmac::kK;
    for(int k = 0; k < full_k; k += W4a8Mmac::kK)
        w4a8_accumulate_fragments<Aligned, MaskMN>(a_row, b_row, acc, k, true);
    if(full_k < arg.K)
        w4a8_accumulate_fragments<Aligned, MaskMN>(
            a_row, b_row, acc, full_k, lane_k < arg.K - full_k);

    w4a8_store_tile<C, MaskMN>(arg, scale, acc, first_m, first_n, lane);
}

} // namespace ck_tile
