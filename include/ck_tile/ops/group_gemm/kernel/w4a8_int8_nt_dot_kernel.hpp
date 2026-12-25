// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/epilogue/w4a8_int8_nt_epilogue.hpp"

namespace ck_tile {

constexpr int W4a8SharedK = 128;

template <int WaveMTiles,
          int WaveNTiles,
          int WavesN,
          int KParts         = 1,
          int WorkgroupWaves = W4a8WavesPerBlock>
struct W4a8Tile
{
    static_assert(WorkgroupWaves % (WavesN * KParts) == 0);
    static constexpr int BlockWaves  = WorkgroupWaves;
    static constexpr int WaveM       = WaveMTiles * W4a8Mmac::kM;
    static constexpr int WaveN       = WaveNTiles * W4a8Mmac::kN;
    static constexpr int KPartitions = KParts;
    static constexpr int BlockM      = WaveM * (BlockWaves / (WavesN * KParts));
    static constexpr int BlockN      = WaveN * WavesN;
};

using W4a8SharedTile       = W4a8Tile<2, 4, 2>;
using W4a8DirectWeightTile = W4a8Tile<4, 4, 4>;

template <int KLanes>
CK_TILE_DEVICE int32_t w4a8_reduce_klanes_dpp(int32_t value)
{
    static_assert(KLanes == 8 || KLanes == 16 || KLanes == 32);
    value += __builtin_amdgcn_mov_dpp(value, 0x101, 0xf, 0xf, false);
    value += __builtin_amdgcn_mov_dpp(value, 0x102, 0xf, 0xf, false);
    value += __builtin_amdgcn_mov_dpp(value, 0x104, 0xf, 0xf, false);
    if constexpr(KLanes >= 16)
        value += __builtin_amdgcn_mov_dpp(value, 0x108, 0xf, 0xf, false);
    if constexpr(KLanes == 32)
        value += __shfl_down(value, 16, KLanes);
    return value;
}

/// Element-wise MMAC fallback for arbitrary unaligned K.
template <typename C>
__global__ void grouped_w4a8_nt_kernel(const W4a8KernelArgs* args,
                                       const W4a8ScaleArgs* scales,
                                       int common_n,
                                       int common_k)
{
    const auto& arg  = args[blockIdx.z].group_karg;
    const int tile_m = blockIdx.y * W4a8Mmac::kM;
    if(tile_m >= arg.M || arg.N != common_n || arg.K != common_k)
        return;

    const int lane   = threadIdx.x % W4a8WaveSize;
    const int wave   = threadIdx.x / W4a8WaveSize;
    const int tile_n = blockIdx.x * W4a8FallbackBlockN + wave * W4a8Mmac::kN;
    if(tile_n >= common_n)
        return;

    const int m       = tile_m + lane % W4a8Mmac::kAMLane;
    const int load_n  = tile_n + lane % W4a8Mmac::kBNLane;
    const int lane_k  = lane / W4a8Mmac::kAMLane * W4a8Mmac::kABKPerLane;
    const auto* a     = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b     = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const auto* a_row = m < arg.M ? a + int64_t{m} * arg.stride_As[0] : nullptr;
    const auto* b_row = load_n < common_n ? b + int64_t{load_n} * arg.stride_Bs[0] : nullptr;

    const bool aligned_a = (reinterpret_cast<uintptr_t>(a) & 7u) == 0 && arg.stride_As[0] % 8 == 0;
    const bool aligned_b = (reinterpret_cast<uintptr_t>(b) & 3u) == 0 && arg.stride_Bs[0] % 4 == 0;
    W4a8Mmac::CVecType acc{};
    for(int k_tile = 0; k_tile < common_k; k_tile += W4a8Mmac::kK)
    {
        const int k                   = k_tile + lane_k;
        W4a8Mmac::AInt8VecType a_vals = {};
        uint32_t b_packed             = 0;
        if(k + W4a8Mmac::kABKPerLane <= common_k)
        {
            if(a_row)
            {
                const auto* addr = a_row + k;
                if(aligned_a)
                    addr = static_cast<const int8_t*>(__builtin_assume_aligned(addr, 8));
                __builtin_memcpy(&a_vals, addr, sizeof(a_vals));
            }
            if(b_row)
            {
                const auto* addr = b_row + k / 2;
                if(aligned_b)
                    addr = static_cast<const uint8_t*>(__builtin_assume_aligned(addr, 4));
                __builtin_memcpy(&b_packed, addr, sizeof(b_packed));
            }
        }
        else
        {
            #pragma unroll
            for(int i = 0; i < W4a8Mmac::kABKPerLane; ++i)
                if(a_row && k + i < common_k)
                    a_vals[i] = a_row[k + i];

            #pragma unroll
            for(int i = 0; i < W4a8Mmac::kABKPerLane / 2; ++i)
                if(b_row && k + 2 * i < common_k)
                    b_packed |= uint32_t{b_row[k / 2 + i]} << (8 * i);
        }
        W4a8Mmac{}(acc, bit_cast<W4a8Mmac::AVecType>(a_vals), w4a8_unpack_nibble_pair(b_packed));
    }

    if(m >= arg.M)
        return;

    const W4a8ScaleArgs& scale = scales[blockIdx.z];
    const float sa             = scale.a ? scale.a[int64_t{m} * scale.a_stride] : 1.0f;
    auto* c_row                = static_cast<C*>(arg.e_ptr) + int64_t{m} * arg.stride_E;
    #pragma unroll
    for(int i = 0; i < W4a8Mmac::kCN0PerLane; ++i)
    {
        const int n = tile_n + lane / W4a8Mmac::kCMLane + i * W4a8Mmac::kCNLane;
        if(n < common_n)
        {
            const float sb = scale.b ? scale.b[int64_t{n} * scale.b_stride] : 1.0f;
            c_row[n]       = w4a8_dequantize<C>(acc[i], sa, sb);
        }
    }
}

template <typename C, int MTiles, int NTiles, int WavesN>
__global__ void grouped_w4a8_nt_tiled_kernel(const W4a8KernelArgs* args,
                                             const W4a8ScaleArgs* scales,
                                             int n,
                                             int k)
{
    using Tile        = W4a8Tile<MTiles, NTiles, WavesN>;
    const auto& arg   = args[blockIdx.z].group_karg;
    const int block_m = blockIdx.y * Tile::BlockM;
    const int block_n = blockIdx.x * Tile::BlockN;
    if(block_m >= arg.M || arg.N != n || arg.K != k)
        return;

    const int lane    = threadIdx.x % W4a8WaveSize;
    const int wave    = threadIdx.x / W4a8WaveSize;
    const int first_m = block_m + (wave / WavesN) * Tile::WaveM;
    const int first_n = block_n + (wave % WavesN) * Tile::WaveN;
    if(first_m >= arg.M || first_n >= n)
        return;

    const bool aligned_a = (reinterpret_cast<uintptr_t>(arg.as_ptr[0]) & 7u) == 0 &&
                           arg.stride_As[0] % 8 == 0;
    const bool aligned_b = (reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) & 3u) == 0 &&
                           arg.stride_Bs[0] % 4 == 0;
    const auto& scale = scales[blockIdx.z];
    if(aligned_a && aligned_b)
    {
        if(first_m + Tile::WaveM <= arg.M && first_n + Tile::WaveN <= n)
            w4a8_compute_tile<C, MTiles, NTiles, true, false>(arg, scale, first_m, first_n, lane);
        else
            w4a8_compute_tile<C, MTiles, NTiles, true, true>(arg, scale, first_m, first_n, lane);
    }
    else
        w4a8_compute_tile<C, MTiles, NTiles, false, true>(arg, scale, first_m, first_n, lane);
}

// Load the packed K segment in its consuming MMAC lane. The Compact
// reduction already assigns one wave per K partition, so no lane exchange
// or extra storage is needed for these B fragments.
template <int KTile>
CK_TILE_DEVICE auto w4a8_load_compact_b(
    grouped_int8_nt_wasp_core_detail::buffer_rsrc_t descriptor, uint32_t offset, uint32_t k_offset)
{
    static_assert(KTile % 128 == 0);
    ext_vector_t<uint32_t, KTile / W4a8Mmac::kK> packed{};
    #pragma unroll
    for(int i = 0; i < KTile / 128; ++i)
    {
        ext_vector_t<uint32_t, 4> chunk;
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen slc"
                     : "=&v"(chunk)
                     : "v"(offset + i * 16u), "s"(descriptor), "s"(k_offset)
                     : "memory");
        #pragma unroll
        for(int j = 0; j < 4; ++j)
            packed[i * 4 + j] = chunk[j];
    }
    return packed;
}

template <typename C,
          typename Tile,
          bool DirectWeight,
          bool DirectActivation = false,
          int KTile             = W4a8SharedK,
          bool ParallelReduce   = false,
          bool CoalescedWeight  = false,
          bool AllowPackedTail  = false,
          int CompactM          = 0,
          bool AllowNTail       = false>
__global__ void grouped_w4a8_nt_k_tile_kernel(const W4a8KernelArgs* args,
                                              const W4a8ScaleArgs* scales,
                                              int common_n,
                                              int common_k)
{
    static_assert(!DirectActivation || DirectWeight);
    static_assert(!CoalescedWeight || DirectActivation);
    constexpr int KParts = Tile::KPartitions;
    static_assert(KParts == 1 || DirectActivation);
    constexpr int WavesPerK        = Tile::BlockWaves / KParts;
    constexpr int MTiles           = Tile::WaveM / W4a8Mmac::kM;
    constexpr int NTiles           = Tile::WaveN / W4a8Mmac::kN;
    constexpr int WavesN           = Tile::BlockN / Tile::WaveN;
    static_assert(KTile == W4a8SharedK ||
                  (DirectActivation &&
                   (KTile == 2 * W4a8SharedK || KTile == 4 * W4a8SharedK || KTile == 8 * W4a8SharedK)));
    constexpr int AStride          = KTile;
    constexpr int BStride          = KTile / 2;
    constexpr bool DirectCompactB  = CompactM > 0 && !CoalescedWeight;
    using Vec                      = ext_vector_t<uint32_t, 4>;
    using ActivationVector         = ext_vector_t<uint64_t, KTile / W4a8Mmac::kK>;
    using WeightVector             = ext_vector_t<uint32_t, KTile / W4a8Mmac::kK>;
    constexpr auto AAlignment      = KTile == W4a8SharedK ? alignof(Vec) : alignof(ActivationVector);
    static_assert(!AllowPackedTail || (DirectActivation && KTile == W4a8SharedK && !CoalescedWeight));
    constexpr auto BAlignment = AllowPackedTail ? 8 : alignof(WeightVector);
    constexpr int Threads     = Tile::BlockWaves * W4a8WaveSize;
    alignas(16) __shared__ int8_t a_lds[DirectActivation ? 1 : Tile::BlockM][AStride];
    alignas(16) __shared__ uint8_t b_lds[DirectWeight ? 1 : Tile::BlockN][BStride];

    const auto& arg  = args[blockIdx.z].group_karg;
    uint32_t tile_m  = blockIdx.y;
    uint32_t tile_n  = blockIdx.x;
    if constexpr(DirectWeight && !DirectActivation)
    {
        constexpr uint32_t GroupM = 16;
        if(common_k >= 2048 && gridDim.y % GroupM == 0)
        {
            const uint64_t linear     = uint64_t{blockIdx.y} * gridDim.x + blockIdx.x;
            const uint64_t group_span = uint64_t{gridDim.x} * GroupM;
            const uint64_t cluster    = linear / group_span;
            const uint64_t in_cluster = linear - cluster * group_span;
            tile_m                    = cluster * GroupM + in_cluster % GroupM;
            tile_n                    = in_cluster / GroupM;
        }
    }
    const int block_m = tile_m * Tile::BlockM;
    const int block_n = tile_n * Tile::BlockN;
    if(block_m >= arg.M || arg.N != common_n || arg.K != common_k)
        return;
    const int tid       = threadIdx.x;
    const int wave      = tid / W4a8WaveSize % WavesPerK;
    const int k_part    = tid / (W4a8WaveSize * WavesPerK);
    const int lane      = tid % W4a8WaveSize;
    const int local_m   = (wave / WavesN) * Tile::WaveM;
    const int local_n   = (wave % WavesN) * Tile::WaveN;
    const int first_m   = block_m + local_m;
    const int first_n   = block_n + local_n;
    const auto& scale   = scales[blockIdx.z];

    const auto* a       = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b       = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const int stride_a  = arg.stride_As[0];
    const int stride_b  = arg.stride_Bs[0];
    const bool aligned  = ((reinterpret_cast<uintptr_t>(a) | unsigned(stride_a)) % AAlignment == 0) &&
                         ((reinterpret_cast<uintptr_t>(b) | unsigned(stride_b)) % BAlignment == 0);
    constexpr bool CompactNTailFast = AllowNTail && CompactM > 0 && DirectWeight;
    if(!aligned || (DirectCompactB && uint64_t(common_n) * uint32_t(stride_b) > UINT32_MAX) ||
       (!DirectActivation && block_m + Tile::BlockM > arg.M) ||
       (block_n + Tile::BlockN > arg.N && !(CompactNTailFast && arg.N % W4a8Mmac::kN == 0)))
    {
        if(k_part == 0 && first_m < arg.M && first_n < arg.N)
        {
            if(aligned)
                w4a8_compute_tile<C, MTiles, NTiles, true, true>(arg, scale, first_m, first_n, lane);
            else
                w4a8_compute_tile<C, MTiles, NTiles, false, true>(arg, scale, first_m, first_n, lane);
        }
        return;
    }

    constexpr int AVectors = KTile / sizeof(Vec);
    constexpr int BVectors = KTile / (2 * sizeof(Vec));
    static_assert(DirectActivation || Tile::BlockM * AVectors % Threads == 0);
    static_assert(DirectWeight || Tile::BlockN * BVectors % Threads == 0);
    const auto lds_offset = [](int index, int row, int vectors) {
        return (((index >> 4) ^ (row & (vectors - 1))) << 4) | (index & 15);
    };
    const int input_m = local_m + lane % W4a8Mmac::kAMLane;
    const int input_n = local_n + lane % W4a8Mmac::kBNLane;
    const int lane_k  = lane / W4a8Mmac::kAMLane *
                       (DirectWeight ? KTile / W4a8Mmac::kABKLane : W4a8Mmac::kABKPerLane);
    W4a8Mmac::CVecType acc[MTiles][NTiles]{};
    grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_desc{};
    if constexpr(DirectCompactB)
    {
        const uint32_t pitch = uint32_t(stride_b);
        b_desc = grouped_int8_nt_wasp_core_detail::wasp_make_buffer_rsrc(
            b, pitch & (0u - pitch), uint32_t(common_n) * pitch);
    }
    const int full_k = AllowPackedTail ? common_k / KTile * KTile : common_k;
    for(int kb = k_part * KTile; kb < full_k; kb += KParts * KTile)
    {
        WeightVector packed_b[NTiles];
        if constexpr(DirectCompactB)
        {
            const uint32_t start = uint32_t(block_n + input_n) * uint32_t(stride_b) + lane_k / 2;
            const uint32_t ko    = __builtin_amdgcn_readfirstlane(uint32_t(kb / 2));
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                packed_b[j] = w4a8_load_compact_b<KTile>(
                    b_desc, start + uint32_t(j * W4a8Mmac::kN) * uint32_t(stride_b), ko);
        }
        else if constexpr(DirectWeight)
        {
            constexpr int KLanes = W4a8Mmac::kABKLane;
            const int row_n      = CoalescedWeight ? local_n + lane / KLanes : input_n;
            const int row_k      = CoalescedWeight ? (lane % KLanes) * (KTile / KLanes) : lane_k;
            const auto* b_row    = b + int64_t{block_n + row_n} * stride_b + row_k / 2;
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
            {
                if(!CompactNTailFast || block_n + row_n + j * W4a8Mmac::kN < common_n)
                    __builtin_memcpy(
                        &packed_b[j],
                        __builtin_assume_aligned(
                            b_row + int64_t{j * W4a8Mmac::kN} * stride_b + kb / 2, BAlignment),
                        sizeof(WeightVector));
                else
                    packed_b[j] = {};
            }
        }
        ActivationVector a_regs[MTiles]{};
        if constexpr(DirectActivation)
        {
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
            {
                const int row = block_m + input_m + i * W4a8Mmac::kM;
                if(row < arg.M)
                {
                    const auto* src = a + int64_t{row} * stride_a + kb + lane_k;
                    __builtin_memcpy(&a_regs[i], __builtin_assume_aligned(src, AAlignment),
                                     sizeof(ActivationVector));
                }
            }
        }
        else
        {
            #pragma unroll
            for(int v = 0; v < Tile::BlockM * AVectors / Threads; ++v)
            {
                const int i      = tid + v * Threads;
                const int row    = i / AVectors;
                const int offset = i % AVectors * sizeof(Vec);
                const auto* src  = a + int64_t{block_m + row} * stride_a + kb + offset;
                __builtin_memcpy(
                    __builtin_assume_aligned(&a_lds[row][lds_offset(offset, row, AVectors)], 16),
                    __builtin_assume_aligned(src, 16),
                    sizeof(Vec));
            }
        }
        if constexpr(!DirectWeight)
        {
            #pragma unroll
            for(int v = 0; v < Tile::BlockN * BVectors / Threads; ++v)
            {
                const int i      = tid + v * Threads;
                const int col    = i / BVectors;
                const int offset = i % BVectors * sizeof(Vec);
                const auto* src  = b + int64_t{block_n + col} * stride_b + kb / 2 + offset;
                __builtin_memcpy(
                    __builtin_assume_aligned(&b_lds[col][lds_offset(offset, col, BVectors)], 16),
                    __builtin_assume_aligned(src, 16),
                    sizeof(Vec));
            }
        }
        if constexpr(!DirectActivation)
            __syncthreads();
        if constexpr(CoalescedWeight)
        {
            const int source =
                (lane % W4a8Mmac::kBNLane) * W4a8Mmac::kABKLane + lane / W4a8Mmac::kBNLane;
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                #pragma unroll
                for(int step = 0; step < KTile / W4a8Mmac::kK; ++step)
                    packed_b[j][step] =
                        __builtin_amdgcn_ds_bpermute(source * 4, packed_b[j][step]);
        }
        #pragma unroll
        for(int step = 0; step < KTile / W4a8Mmac::kK; ++step)
        {
            const int k = lane_k + step * (DirectWeight ? W4a8Mmac::kABKPerLane : W4a8Mmac::kK);
            W4a8Mmac::AVecType av[MTiles];
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
            {
                if constexpr(DirectActivation)
                {
                    const auto a_word = a_regs[i][step];
                    if constexpr(KParts > 1)
                    {
                        using Words = ext_vector_t<uint32_t, 2>;
                        const auto x = bit_cast<Words>(a_word);
                        const Words packed_a{__builtin_amdgcn_perm(x[1], x[0], 0x06040200u),
                                             __builtin_amdgcn_perm(x[1], x[0], 0x07050301u)};
                        av[i] = bit_cast<W4a8Mmac::AVecType>(packed_a);
                    }
                    else
                        av[i] = bit_cast<W4a8Mmac::AVecType>(a_word);
                }
                else
                {
                    const int row = input_m + i * W4a8Mmac::kM;
                    __builtin_memcpy(
                        &av[i],
                        __builtin_assume_aligned(&a_lds[row][lds_offset(k, row, AVectors)], 8),
                        sizeof(av[i]));
                }
            }
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
            {
                uint32_t packed;
                if constexpr(DirectWeight)
                    packed = packed_b[j][step];
                else
                {
                    const int col = input_n + j * W4a8Mmac::kN;
                    __builtin_memcpy(
                        &packed,
                        __builtin_assume_aligned(&b_lds[col][lds_offset(k / 2, col, BVectors)], 4),
                        sizeof(packed));
                }
                W4a8Mmac::BVecType bv;
                if constexpr(KParts > 1)
                {
                    constexpr uint32_t HighNibble = 0xf0f0f0f0u;
                    const ext_vector_t<uint32_t, 2> split{packed & HighNibble,
                                                          (packed << 4) & HighNibble};
                    bv = bit_cast<W4a8Mmac::BVecType>(split);
                }
                else
                    bv = w4a8_unpack_nibble_pair(packed);
                #pragma unroll
                for(int i = 0; i < MTiles; ++i)
                    W4a8MmacTransC{}(acc[i][j], av[i], bv);
            }
        }
        if constexpr(!DirectActivation)
            __syncthreads();
    }
    if constexpr(AllowPackedTail)
    {
        if(full_k < common_k && k_part == (full_k / KTile) % KParts)
        {
            const int fragment_k = lane / W4a8Mmac::kAMLane * W4a8Mmac::kABKPerLane;
            const int8_t* a_row[MTiles];
            const uint8_t* b_row[NTiles];
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
            {
                const int row = block_m + input_m + i * W4a8Mmac::kM;
                a_row[i]      = row < arg.M ? a + int64_t{row} * stride_a + fragment_k : nullptr;
            }
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                b_row[j] = b + int64_t{block_n + input_n + j * W4a8Mmac::kN} * stride_b +
                           fragment_k / 2;
            for(int kb = full_k; kb < common_k; kb += W4a8Mmac::kK)
                w4a8_accumulate_fragments<true, true>(
                    a_row, b_row, acc, kb, kb + fragment_k < common_k);
        }
    }
    if constexpr(CompactM > 0)
    {
        static_assert(DirectActivation && ParallelReduce && MTiles == 1 && WavesPerK == 1);
        constexpr int Columns = Tile::BlockN;
        constexpr int Pitch   = Columns + 16;
        __shared__ int32_t partial[KParts][CompactM][Pitch];
        #pragma unroll
        for(int j = 0; j < NTiles; ++j)
        {
            const int col = j * W4a8Mmac::kN + lane % W4a8MmacTransC::kCNLane;
            #pragma unroll
            for(int r = 0; r < W4a8MmacTransC::kCM0PerLane; ++r)
            {
                const int row = lane / W4a8MmacTransC::kCNLane + r * W4a8MmacTransC::kCMLane;
                if(row < CompactM && first_m + row < arg.M)
                    partial[k_part][row][col] = acc[0][j][r];
            }
        }
        __syncthreads();
        auto* output = static_cast<C*>(arg.e_ptr);
        #pragma unroll
        for(int t = 0; t < (CompactM * Columns + Threads - 1) / Threads; ++t)
        {
            const int element = tid + t * Threads;
            const int row     = element / Columns;
            const int col     = element % Columns;
            const int m       = first_m + row;
            const int n       = block_n + col;
            if(row < CompactM && m < arg.M && (!CompactNTailFast || n < arg.N))
            {
                int32_t acc_sum = 0;
                #pragma unroll
                for(int part = 0; part < KParts; ++part)
                    acc_sum += partial[part][row][col];
                const float sa = scale.a ? scale.a[int64_t{m} * scale.a_stride] : 1.0f;
                const float sb = scale.b ? scale.b[int64_t{n} * scale.b_stride] : 1.0f;
                output[int64_t{m} * arg.stride_E + n] = w4a8_dequantize<C>(acc_sum, sa, sb);
            }
        }
        return;
    }
    else if constexpr(ParallelReduce)
    {
        static_assert(KParts > 1 && DirectActivation);
        constexpr int Lanes      = WavesPerK * W4a8WaveSize;
        const int lane_in_part   = wave * W4a8WaveSize + lane;
        constexpr int Components = W4a8MmacTransC::kCM0PerLane;
        __shared__ int32_t sums[MTiles][NTiles][Components][KParts][Lanes];
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                #pragma unroll
                for(int row = 0; row < Components; ++row)
                {
                    const int m = first_m + i * W4a8Mmac::kM + lane / W4a8MmacTransC::kCNLane +
                                  row * W4a8MmacTransC::kCMLane;
                    if(m < arg.M)
                        sums[i][j][row][k_part][lane_in_part] = acc[i][j][row];
                }
        __syncthreads();
        auto* output = static_cast<C*>(arg.e_ptr);
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                #pragma unroll
                for(int row = 0; row < Components; ++row)
                {
                    const int worker = ((i * Components + row) * NTiles + j) % KParts;
                    const int m = first_m + i * W4a8Mmac::kM + lane / W4a8MmacTransC::kCNLane +
                                  row * W4a8MmacTransC::kCMLane;
                    const int n = first_n + j * W4a8Mmac::kN + lane % W4a8MmacTransC::kCNLane;
                    if(k_part == worker && m < arg.M)
                    {
                        int32_t sum = 0;
                        #pragma unroll
                        for(int p = 0; p < KParts; ++p)
                            sum += sums[i][j][row][p][lane_in_part];
                        const float sa = scale.a ? scale.a[int64_t(m) * scale.a_stride] : 1.0f;
                        const float sb = scale.b ? scale.b[int64_t(n) * scale.b_stride] : 1.0f;
                        output[int64_t(m) * arg.stride_E + n] = w4a8_dequantize<C>(sum, sa, sb);
                    }
                }
        return;
    }
    else if constexpr(KParts > 1)
    {
        __shared__ W4a8Mmac::CVecType partial[KParts - 1][MTiles][NTiles][WavesPerK * W4a8WaveSize];
        const int lane_in_part = wave * W4a8WaveSize + lane;
        if(k_part != 0)
        {
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
                #pragma unroll
                for(int j = 0; j < NTiles; ++j)
                    partial[k_part - 1][i][j][lane_in_part] = acc[i][j];
        }
        __syncthreads();
        if(k_part != 0)
            return;
        #pragma unroll
        for(int part = 0; part < KParts - 1; ++part)
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
                #pragma unroll
                for(int j = 0; j < NTiles; ++j)
                    acc[i][j] += partial[part][i][j][lane_in_part];
    }
    w4a8_store_tile<C, DirectActivation>(arg, scale, acc, first_m, first_n, lane);
}

template <typename C, int KLanes, bool Aligned, int Rows, bool MaskM>
CK_TILE_DEVICE void w4a8_decode_rows(const UniversalGemmKernelArgs<>& arg,
                                     const W4a8ScaleArgs& scale)
{
    constexpr int LanesN = W4a8WaveSize / KLanes;
    constexpr int Cols   = LanesN * W4a8WavesPerBlock;
    constexpr int StepK  = 16;
    constexpr int ChunkK = KLanes * StepK;
    using AFragment      = ext_vector_t<int32_t, 4>;
    using BPacked        = ext_vector_t<uint32_t, 2>;
    const int k_lane     = threadIdx.x % KLanes;
    const int wave       = threadIdx.x / W4a8WaveSize;
    const int lane_n     = threadIdx.x % W4a8WaveSize / KLanes;
    const int n_base     = blockIdx.x * Cols + wave * LanesN + lane_n;
    if(n_base >= arg.N)
        return;
    const auto* a      = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b      = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    int32_t low_sum[Rows]{};
    int32_t high_sum[Rows]{};
    for(int k = k_lane * StepK; k < arg.K; k += ChunkK)
    {
        const auto* src_b = b + int64_t{n_base} * arg.stride_Bs[0] + k / 2;
        if constexpr(Aligned)
            src_b = static_cast<const uint8_t*>(__builtin_assume_aligned(src_b, 8));
        BPacked bv;
        __builtin_memcpy(&bv, src_b, sizeof(bv));
        const auto left  = w4a8_unpack_nibble_pair(bv[0]);
        const auto right = w4a8_unpack_nibble_pair(bv[1]);
        #pragma unroll
        for(int row = 0; row < Rows; ++row)
        {
            if constexpr(MaskM)
                if(row >= arg.M)
                    continue;
            AFragment av;
            const auto* src_a = a + int64_t{row} * arg.stride_As[0] + k;
            if constexpr(Aligned)
                src_a = static_cast<const int8_t*>(__builtin_assume_aligned(src_a, 16));
            __builtin_memcpy(&av, src_a, sizeof(av));

            low_sum[row]  = __builtin_amdgcn_sdot4(av[0], left[0], low_sum[row], false);
            low_sum[row]  = __builtin_amdgcn_sdot4(av[1], left[1], low_sum[row], false);
            high_sum[row] = __builtin_amdgcn_sdot4(av[2], right[0], high_sum[row], false);
            high_sum[row] = __builtin_amdgcn_sdot4(av[3], right[1], high_sum[row], false);
        }
    }
    #pragma unroll
    for(int row = 0; row < Rows; ++row)
    {
        if constexpr(MaskM)
            if(row >= arg.M)
                continue;
        int32_t acc = low_sum[row] + high_sum[row];
        #pragma unroll
        for(int shift = KLanes / 2; shift != 0; shift /= 2)
            acc += __shfl_down(acc, shift, KLanes);
        if(k_lane == 0)
        {
            const float sa = scale.a ? scale.a[int64_t{row} * scale.a_stride] : 1.0f;
            const float sb = scale.b ? scale.b[int64_t{n_base} * scale.b_stride] : 1.0f;
            static_cast<C*>(arg.e_ptr)[int64_t{row} * arg.stride_E + n_base] =
                w4a8_dequantize<C>(acc, sa, sb);
        }
    }
}

template <typename C, int KLanes, int Rows, bool MaskM>
CK_TILE_DEVICE void w4a8_compute_decode(const UniversalGemmKernelArgs<>& arg,
                                        const W4a8ScaleArgs& scale)
{
    const auto a_alignment =
        reinterpret_cast<uintptr_t>(arg.as_ptr[0]) | (Rows == 1 ? 0u : uint32_t(arg.stride_As[0]));
    const auto b_alignment = reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) | uint32_t(arg.stride_Bs[0]);
    if((a_alignment & 15u) == 0 && (b_alignment & 7u) == 0)
        w4a8_decode_rows<C, KLanes, true, Rows, MaskM>(arg, scale);
    else
        w4a8_decode_rows<C, KLanes, false, Rows, MaskM>(arg, scale);
}

template <typename C, int KLanes, int Rows>
__global__ void grouped_w4a8_nt_dot_kernel(const W4a8KernelArgs* args,
                                           const W4a8ScaleArgs* scales,
                                           int n,
                                           int k)
{
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.M <= 0 || arg.M > Rows || arg.N != n || arg.K != k)
        return;
    const auto& scale = scales[blockIdx.z];
    if constexpr(Rows > 1)
    {
        if(arg.M < Rows)
        {
            w4a8_compute_decode<C, KLanes, Rows, true>(arg, scale);
            return;
        }
    }
    w4a8_compute_decode<C, KLanes, Rows, false>(arg, scale);
}

template <typename C, int KLanes, int Waves>
__global__ void w4a8_dot_one_row_kernel(const W4a8KernelArgs* args,
                                        const W4a8ScaleArgs* scales,
                                        int n,
                                        int k)
{
    constexpr int StepK = 32;
    static_assert(KLanes == 8 || KLanes == 16 || KLanes == 32);
    using AVector          = ext_vector_t<int32_t, StepK / 4>;
    using BVector          = ext_vector_t<uint32_t, StepK / 8>;
    const auto& a          = args[blockIdx.z].group_karg;
    if(a.M != 1 || a.N != n || a.K != k)
        return;
    const int tid          = threadIdx.x;
    constexpr int Columns  = W4a8WaveSize * Waves / KLanes;
    const int col          = blockIdx.x * Columns + tid / KLanes;
    const int k_lane       = tid % KLanes;
    if(col >= n)
        return;
    const auto* ap     = static_cast<const int8_t*>(a.as_ptr[0]);
    const auto* bp     = static_cast<const uint8_t*>(a.bs_ptr[0]) + int64_t(col) * a.stride_Bs[0];
    const bool aligned = reinterpret_cast<uintptr_t>(ap) % alignof(AVector) == 0 &&
                         reinterpret_cast<uintptr_t>(bp) % alignof(BVector) == 0;
    int32_t low = 0, high = 0;
    for(int at = k_lane * StepK; at < k; at += KLanes * StepK)
    {
        BVector bv;
        AVector av;
        const auto* bs = bp + at / 2;
        const auto* as = ap + at;
        if(aligned)
        {
            __builtin_memcpy(&bv, __builtin_assume_aligned(bs, alignof(BVector)), sizeof(bv));
            __builtin_memcpy(&av, __builtin_assume_aligned(as, alignof(AVector)), sizeof(av));
        }
        else
        {
            __builtin_memcpy(&bv, bs, sizeof(bv));
            __builtin_memcpy(&av, as, sizeof(av));
        }
        #pragma unroll
        for(int i = 0; i < StepK / 8; ++i)
        {
            const auto w = w4a8_unpack_nibble_pair(bv[i]);
            low          = __builtin_amdgcn_sdot4(av[2 * i], w[0], low, false);
            high         = __builtin_amdgcn_sdot4(av[2 * i + 1], w[1], high, false);
        }
    }
    const int32_t value = w4a8_reduce_klanes_dpp<KLanes>(low + high);
    if(k_lane == 0)
    {
        const auto& scale             = scales[blockIdx.z];
        const float sa                = scale.a ? scale.a[0] : 1.0f;
        const float sb                = scale.b ? scale.b[int64_t(col) * scale.b_stride] : 1.0f;
        static_cast<C*>(a.e_ptr)[col] = w4a8_dequantize<C>(value, sa, sb);
    }
}

template <typename C, int KLanes, int Waves, int UnrollFactor, bool Aligned>
CK_TILE_DEVICE void w4a8_one_row_step16_impl(const UniversalGemmKernelArgs<>& a,
                                             const W4a8ScaleArgs& scale,
                                             int col,
                                             int k_lane,
                                             int k)
{
    constexpr int StepK   = 16;
    using AVector         = ext_vector_t<int32_t, StepK / 4>;
    using BVector         = ext_vector_t<uint32_t, StepK / 8>;
    const auto* ap        = static_cast<const int8_t*>(a.as_ptr[0]);
    const auto* bp        = static_cast<const uint8_t*>(a.bs_ptr[0]) + int64_t(col) * a.stride_Bs[0];
    int32_t low = 0, high = 0;
    constexpr int StrideK = KLanes * StepK;
    int at                = k_lane * StepK;
    for(; at + (UnrollFactor - 1) * StrideK < k; at += UnrollFactor * StrideK)
    {
        BVector bv[UnrollFactor];
        AVector av[UnrollFactor];
        #pragma unroll
        for(int u = 0; u < UnrollFactor; ++u)
        {
            const auto* bs = bp + (at + u * StrideK) / 2;
            const auto* as = ap + at + u * StrideK;
            if constexpr(Aligned)
            {
                __builtin_memcpy(&bv[u], __builtin_assume_aligned(bs, 8), sizeof(bv[u]));
                __builtin_memcpy(&av[u], __builtin_assume_aligned(as, 16), sizeof(av[u]));
            }
            else
            {
                __builtin_memcpy(&bv[u], bs, sizeof(bv[u]));
                __builtin_memcpy(&av[u], as, sizeof(av[u]));
            }
        }
        #pragma unroll
        for(int u = 0; u < UnrollFactor; ++u)
        {
            const auto w0 = w4a8_unpack_nibble_pair(bv[u][0]);
            const auto w1 = w4a8_unpack_nibble_pair(bv[u][1]);
            low           = __builtin_amdgcn_sdot4(av[u][0], w0[0], low, false);
            low           = __builtin_amdgcn_sdot4(av[u][1], w0[1], low, false);
            high          = __builtin_amdgcn_sdot4(av[u][2], w1[0], high, false);
            high          = __builtin_amdgcn_sdot4(av[u][3], w1[1], high, false);
        }
    }
    for(; at < k; at += StrideK)
    {
        BVector bv;
        AVector av;
        const auto* bs = bp + at / 2;
        const auto* as = ap + at;
        if constexpr(Aligned)
        {
            __builtin_memcpy(&bv, __builtin_assume_aligned(bs, 8), sizeof(bv));
            __builtin_memcpy(&av, __builtin_assume_aligned(as, 16), sizeof(av));
        }
        else
        {
            __builtin_memcpy(&bv, bs, sizeof(bv));
            __builtin_memcpy(&av, as, sizeof(av));
        }
        const auto w0 = w4a8_unpack_nibble_pair(bv[0]);
        const auto w1 = w4a8_unpack_nibble_pair(bv[1]);
        low           = __builtin_amdgcn_sdot4(av[0], w0[0], low, false);
        low           = __builtin_amdgcn_sdot4(av[1], w0[1], low, false);
        high          = __builtin_amdgcn_sdot4(av[2], w1[0], high, false);
        high          = __builtin_amdgcn_sdot4(av[3], w1[1], high, false);
    }
    const int32_t value = w4a8_reduce_klanes_dpp<KLanes>(low + high);
    if(k_lane == 0)
    {
        const float sa                = scale.a ? scale.a[0] : 1.0f;
        const float sb                = scale.b ? scale.b[int64_t(col) * scale.b_stride] : 1.0f;
        static_cast<C*>(a.e_ptr)[col] = w4a8_dequantize<C>(value, sa, sb);
    }
}

template <typename C, int KLanes, int Waves, int UnrollFactor>
__global__ void w4a8_dot_one_row_step16_kernel(const W4a8KernelArgs* args,
                                               const W4a8ScaleArgs* scales,
                                               int n,
                                               int k)
{
    static_assert(KLanes == 8 || KLanes == 16 || KLanes == 32);
    const auto& a = args[blockIdx.z].group_karg;
    if(a.M != 1 || a.N != n || a.K != k)
        return;
    const int tid         = threadIdx.x;
    constexpr int Columns = W4a8WaveSize * Waves / KLanes;
    const int col         = blockIdx.x * Columns + tid / KLanes;
    const int k_lane      = tid % KLanes;
    if(col >= n)
        return;
    const auto a_align = reinterpret_cast<uintptr_t>(a.as_ptr[0]);
    const auto b_align = reinterpret_cast<uintptr_t>(a.bs_ptr[0]) | uint32_t(a.stride_Bs[0]);
    if((a_align & 15u) == 0 && (b_align & 7u) == 0)
        w4a8_one_row_step16_impl<C, KLanes, Waves, UnrollFactor, true>(
            a, scales[blockIdx.z], col, k_lane, k);
    else
        w4a8_one_row_step16_impl<C, KLanes, Waves, UnrollFactor, false>(
            a, scales[blockIdx.z], col, k_lane, k);
}

} // namespace ck_tile
