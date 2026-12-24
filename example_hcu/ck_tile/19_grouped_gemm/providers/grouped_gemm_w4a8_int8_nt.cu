// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_wasp_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"
#pragma clang diagnostic pop

#include <cstdint>

namespace {

using Mmac = ck_tile::WarpGemmAttributeMmacImplI8I8I32M16N16K32;
using Args = ck_tile::GemmTransKernelArg;
using Scales = ck_tile_hcu_grouped_gemm_int8_scale_v2;

constexpr int WaveSize = 64;
constexpr int WavesPerBlock = 4;
constexpr int BlockN = WavesPerBlock * Mmac::kN;

using MmacTransC = ck_tile::WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC;

CK_TILE_DEVICE Mmac::BVecType unpack_packed_weight(uint32_t packed)
{
    constexpr uint32_t HighNibble = 0xf0f0f0f0u;
    const uint32_t high = packed & HighNibble;
    const uint32_t low  = (packed << 4) & HighNibble;
    // Interleave the high and low nibbles of consecutive K-packed bytes.
    const ck_tile::ext_vector_t<uint32_t, 2> bytes{
        __builtin_amdgcn_perm(low, high, 0x05010400u),
        __builtin_amdgcn_perm(low, high, 0x07030602u)};
    return ck_tile::bit_cast<Mmac::BVecType>(bytes);
}

template <typename C>
CK_TILE_DEVICE C dequantize_w4a8(int32_t value, float scale_a, float scale_b)
{
    // The sign-position unpack scales every integer product by 16.
    return ck_tile::type_convert<C>((static_cast<float>(value / 16) * scale_a) * scale_b);
}

template <typename C>
__global__ void grouped_w4a8_nt(const Args* args, const Scales* scales, int common_n, int common_k)
{
    const auto& arg = args[blockIdx.z].group_karg;
    const int tile_m = blockIdx.y * Mmac::kM;
    if(tile_m >= arg.M || arg.N != common_n || arg.K != common_k)
        return;

    const int lane = threadIdx.x % WaveSize;
    const int wave = threadIdx.x / WaveSize;
    const int tile_n = blockIdx.x * BlockN + wave * Mmac::kN;
    if(tile_n >= common_n)
        return;

    const int m = tile_m + lane % Mmac::kAMLane;
    const int load_n = tile_n + lane % Mmac::kBNLane;
    const int lane_k = lane / Mmac::kAMLane * Mmac::kABKPerLane;
    const auto* a = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const auto* a_row = m < arg.M ? a + int64_t{m} * arg.stride_As[0] : nullptr;
    const auto* b_row = load_n < common_n ? b + int64_t{load_n} * arg.stride_Bs[0] : nullptr;

    const bool aligned_a = (reinterpret_cast<uintptr_t>(a) & 7u) == 0 &&
                           arg.stride_As[0] % 8 == 0;
    const bool aligned_b = (reinterpret_cast<uintptr_t>(b) & 3u) == 0 &&
                           arg.stride_Bs[0] % 4 == 0;
    Mmac::CVecType acc{};
    for(int k_tile = 0; k_tile < common_k; k_tile += Mmac::kK)
    {
        const int k = k_tile + lane_k;
        Mmac::AInt8VecType a_values{};
        uint32_t b_packed = 0;
        if(k + Mmac::kABKPerLane <= common_k)
        {
            if(a_row)
            {
                const auto* addr = a_row + k;
                if(aligned_a)
                    addr = static_cast<const int8_t*>(__builtin_assume_aligned(addr, 8));
                __builtin_memcpy(&a_values, addr, sizeof(a_values));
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
            for(int i = 0; i < Mmac::kABKPerLane; ++i)
                if(a_row && k + i < common_k)
                    a_values[i] = a_row[k + i];

            #pragma unroll
            for(int i = 0; i < Mmac::kABKPerLane / 2; ++i)
                if(b_row && k + 2 * i < common_k)
                    b_packed |= uint32_t{b_row[k / 2 + i]} << (8 * i);
        }

        Mmac{}(acc, ck_tile::bit_cast<Mmac::AVecType>(a_values), unpack_packed_weight(b_packed));
    }

    if(m >= arg.M)
        return;

    const Scales& scale = scales[blockIdx.z];
    const float sa = scale.a ? scale.a[int64_t{m} * scale.a_stride] : 1.0f;
    auto* c_row = static_cast<C*>(arg.e_ptr) + int64_t{m} * arg.stride_E;
    #pragma unroll
    for(int i = 0; i < Mmac::kCN0PerLane; ++i)
    {
        const int n = tile_n + lane / Mmac::kCMLane + i * Mmac::kCNLane;
        if(n < common_n)
        {
            const float sb = scale.b ? scale.b[int64_t{n} * scale.b_stride] : 1.0f;
            c_row[n] = dequantize_w4a8<C>(acc[i], sa, sb);
        }
    }
}

template <int WaveMTiles, int WaveNTiles, int WavesN, int KParts = 1,
          int WorkgroupWaves = WavesPerBlock>
struct W4a8Tile
{
    static_assert(WorkgroupWaves % (WavesN * KParts) == 0);
    static constexpr int BlockWaves = WorkgroupWaves;
    static constexpr int WaveM = WaveMTiles * Mmac::kM;
    static constexpr int WaveN = WaveNTiles * Mmac::kN;
    static constexpr int KPartitions = KParts;
    static constexpr int BlockM = WaveM * (BlockWaves / (WavesN * KParts));
    static constexpr int BlockN = WaveN * WavesN;
};

template <typename C, bool MaskMN, int MTiles, int NTiles>
CK_TILE_DEVICE void store_w4a8_tile(const ck_tile::UniversalGemmKernelArgs<>& arg,
                                   const Scales& scale,
                                   const Mmac::CVecType (&acc)[MTiles][NTiles],
                                   int first_m,
                                   int first_n,
                                   int lane)
{
    const int row_lane = lane / MmacTransC::kCNLane;
    auto* c = static_cast<C*>(arg.e_ptr);
    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        const int col = first_n + lane % MmacTransC::kCNLane + j * Mmac::kN;
        if(MaskMN && col >= arg.N)
            continue;
        const float sb = scale.b ? scale.b[int64_t{col} * scale.b_stride] : 1.0f;
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
        {
            #pragma unroll
            for(int r = 0; r < MmacTransC::kCM0PerLane; ++r)
            {
                const int row = first_m + i * Mmac::kM + row_lane + r * MmacTransC::kCMLane;
                if(!MaskMN || row < arg.M)
                {
                    const float sa = scale.a ? scale.a[int64_t{row} * scale.a_stride] : 1.0f;
                    c[int64_t{row} * arg.stride_E + col] = dequantize_w4a8<C>(acc[i][j][r], sa, sb);
                }
            }
        }
    }
}

template <bool Aligned, bool MaskMN, int MTiles, int NTiles>
CK_TILE_DEVICE void accumulate_w4a8_fragments(const int8_t* const (&a_row)[MTiles],
                                             const uint8_t* const (&b_row)[NTiles],
                                             Mmac::CVecType (&acc)[MTiles][NTiles],
                                             int k,
                                             bool valid_k)
{
    Mmac::AVecType av[MTiles]{};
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

    // Each loaded fragment serves every accumulator tile in the other dimension.
    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        const auto bv = unpack_packed_weight(packed[j]);
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
            MmacTransC{}(acc[i][j], av[i], bv);
    }
}

template <typename C, int MTiles, int NTiles, bool Aligned, bool MaskMN>
CK_TILE_DEVICE void compute_w4a8_tile(const ck_tile::UniversalGemmKernelArgs<>& arg,
                                     const Scales& scale,
                                     int first_m,
                                     int first_n,
                                     int lane)
{
    constexpr int KPerLane = Mmac::kABKPerLane;
    const int lane_k       = lane / Mmac::kAMLane * KPerLane;
    const int lane_m       = lane % Mmac::kAMLane;
    const int lane_n       = lane % Mmac::kBNLane;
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
        const int row = m + i * Mmac::kM;
        a_row[i]      = !MaskMN || row < arg.M ? a + int64_t{row} * stride_a + lane_k : nullptr;
    }
    #pragma unroll
    for(int j = 0; j < NTiles; ++j)
    {
        const int col = n + j * Mmac::kN;
        b_row[j]      = !MaskMN || col < arg.N ? b + int64_t{col} * stride_b + lane_k / 2 : nullptr;
    }

    Mmac::CVecType acc[MTiles][NTiles]{};
    const int full_k = arg.K / Mmac::kK * Mmac::kK;
    for(int k = 0; k < full_k; k += Mmac::kK)
        accumulate_w4a8_fragments<Aligned, MaskMN>(a_row, b_row, acc, k, true);
    if(full_k < arg.K)
    {
        // This path requires K to be a multiple of a lane fragment. Masked
        // lanes contribute zero and still participate in the MMAC.
        accumulate_w4a8_fragments<Aligned, MaskMN>(
            a_row, b_row, acc, full_k, lane_k < arg.K - full_k);
    }

    store_w4a8_tile<C, MaskMN>(arg, scale, acc, first_m, first_n, lane);
}

template <typename C, int MTiles, int NTiles, int WavesN>
__global__ void grouped_w4a8_nt_tiled(const Args* args, const Scales* scales, int n, int k)
{
    using Tile = W4a8Tile<MTiles, NTiles, WavesN>;
    const auto& arg = args[blockIdx.z].group_karg;
    const int block_m = blockIdx.y * Tile::BlockM;
    const int block_n = blockIdx.x * Tile::BlockN;
    if(block_m >= arg.M || arg.N != n || arg.K != k)
        return;

    const int lane = threadIdx.x % WaveSize;
    const int wave = threadIdx.x / WaveSize;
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
            compute_w4a8_tile<C, MTiles, NTiles, true, false>(arg, scale, first_m, first_n, lane);
        else
            compute_w4a8_tile<C, MTiles, NTiles, true, true>(arg, scale, first_m, first_n, lane);
    }
    else
        compute_w4a8_tile<C, MTiles, NTiles, false, true>(arg, scale, first_m, first_n, lane);
}

template <typename C, int MTiles, int NTiles, int WavesN>
void launch_tiled(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                  hipStream_t stream)
{
    using Tile = W4a8Tile<MTiles, NTiles, WavesN>;
    const dim3 grid((n - 1) / Tile::BlockN + 1, (m - 1) / Tile::BlockM + 1, groups);
    grouped_w4a8_nt_tiled<C, MTiles, NTiles, WavesN>
        <<<grid, WavesPerBlock * WaveSize, 0, stream>>>(args, scales, n, k);
}

using SharedTile = W4a8Tile<2, 4, 2>;
using DirectWeightTile = W4a8Tile<4, 4, 4>;
constexpr int SharedK = 128;

template <typename C, typename Tile, bool DirectWeight, bool DirectActivation = false, int KTile = SharedK,
          bool ParallelReduce = false, bool CoalescedWeight = false, bool AllowPackedTail = false, int CompactM = 0>
__global__ void grouped_w4a8_nt_k_tile(const Args* args, const Scales* scales, int common_n, int common_k)
{
    static_assert(!DirectActivation || DirectWeight);
    static_assert(!CoalescedWeight || DirectActivation);
    constexpr int KParts = Tile::KPartitions;
    static_assert(KParts == 1 || DirectActivation);
    constexpr int WavesPerK = Tile::BlockWaves / KParts;
    constexpr int MTiles = Tile::WaveM / Mmac::kM;
    constexpr int NTiles = Tile::WaveN / Mmac::kN;
    constexpr int WavesN = Tile::BlockN / Tile::WaveN;
    static_assert(KTile == SharedK || (DirectActivation &&
                  (KTile == 2 * SharedK || KTile == 4 * SharedK || KTile == 8 * SharedK)));
    constexpr int AStride = KTile;
    constexpr int BStride = KTile / 2;
    using Vec = ck_tile::ext_vector_t<uint32_t, 4>;
    using ActivationVector = ck_tile::ext_vector_t<uint64_t, KTile / Mmac::kK>;
    using WeightVector = ck_tile::ext_vector_t<uint32_t, KTile / Mmac::kK>;
    constexpr auto AAlignment = KTile == SharedK ? alignof(Vec) : alignof(ActivationVector);
    static_assert(!AllowPackedTail || (DirectActivation && KTile == SharedK &&
                                       !CoalescedWeight));
    constexpr auto BAlignment = AllowPackedTail ? 8 : alignof(WeightVector);
    constexpr int Threads = Tile::BlockWaves * WaveSize;
    alignas(16) __shared__ int8_t a_lds[DirectActivation ? 1 : Tile::BlockM][AStride];
    alignas(16) __shared__ uint8_t b_lds[DirectWeight ? 1 : Tile::BlockN][BStride];

    const auto& arg = args[blockIdx.z].group_karg;
    uint32_t tile_m = blockIdx.y;
    uint32_t tile_n = blockIdx.x;
    if constexpr(DirectWeight && !DirectActivation)
    {
        constexpr uint32_t GroupM = 16;
        if(common_k >= 2048 && gridDim.y % GroupM == 0)
        {
            // Keep consecutive CTAs on the same B tile for long reductions.
            const uint64_t linear = uint64_t{blockIdx.y} * gridDim.x + blockIdx.x;
            const uint64_t group_span = uint64_t{gridDim.x} * GroupM;
            const uint64_t cluster = linear / group_span;
            const uint64_t in_cluster = linear - cluster * group_span;
            tile_m = cluster * GroupM + in_cluster % GroupM;
            tile_n = in_cluster / GroupM;
        }
    }
    const int block_m = tile_m * Tile::BlockM;
    const int block_n = tile_n * Tile::BlockN;
    if(block_m >= arg.M || arg.N != common_n || arg.K != common_k)
        return;
    const int tid = threadIdx.x;
    const int wave = tid / WaveSize % WavesPerK;
    const int k_part = tid / (WaveSize * WavesPerK);
    const int lane = tid % WaveSize;
    const int local_m = (wave / WavesN) * Tile::WaveM;
    const int local_n = (wave % WavesN) * Tile::WaveN;
    const int first_m = block_m + local_m;
    const int first_n = block_n + local_n;
    const auto& scale = scales[blockIdx.z];

    const auto* a = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const int stride_a = arg.stride_As[0];
    const int stride_b = arg.stride_Bs[0];
    const bool aligned = ((reinterpret_cast<uintptr_t>(a) | unsigned(stride_a)) % AAlignment == 0) &&
                         ((reinterpret_cast<uintptr_t>(b) | unsigned(stride_b)) % BAlignment == 0);
    if(!aligned || (!DirectActivation && block_m + Tile::BlockM > arg.M) ||
       block_n + Tile::BlockN > arg.N)
    {
        if(k_part == 0 && first_m < arg.M && first_n < arg.N)
        {
            if(aligned)
                compute_w4a8_tile<C, MTiles, NTiles, true, true>(arg, scale, first_m, first_n, lane);
            else
                compute_w4a8_tile<C, MTiles, NTiles, false, true>(arg, scale, first_m, first_n, lane);
        }
        return;
    }

    constexpr int AVectors = KTile / sizeof(Vec);
    constexpr int BVectors = KTile / (2 * sizeof(Vec));
    static_assert(DirectActivation || Tile::BlockM * AVectors % Threads == 0);
    static_assert(DirectWeight || Tile::BlockN * BVectors % Threads == 0);
    // XOR the 16-byte vector index with row bits so neighboring MMAC lanes
    // access different banks, while keeping each cooperative store aligned.
    const auto lds_offset = [](int index, int row, int vectors) {
        return (((index >> 4) ^ (row & (vectors - 1))) << 4) | (index & 15);
    };
    const int input_m = local_m + lane % Mmac::kAMLane;
    const int input_n = local_n + lane % Mmac::kBNLane;
    // With direct B, consecutive MMAC steps consume adjacent fragments
    // within each lane's packed vector. A follows the same K order.
    const int lane_k = lane / Mmac::kAMLane *
                       (DirectWeight ? KTile / Mmac::kABKLane : Mmac::kABKPerLane);
    Mmac::CVecType acc[MTiles][NTiles]{};
    const int full_k = AllowPackedTail ? common_k / KTile * KTile : common_k;
    for(int kb = k_part * KTile; kb < full_k; kb += KParts * KTile)
    {
        WeightVector packed_b[NTiles];
        if constexpr(DirectWeight)
        {
            // In the packed NT matrix consecutive K fragments share a row.
            // Let adjacent lanes read those bytes before restoring MMAC order.
            constexpr int KLanes = Mmac::kABKLane;
            const int row_n = CoalescedWeight ? local_n + lane / KLanes : input_n;
            const int row_k = CoalescedWeight ? (lane % KLanes) * (KTile / KLanes) : lane_k;
            const auto* b_row = b + int64_t{block_n + row_n} * stride_b + row_k / 2;
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                __builtin_memcpy(&packed_b[j],
                    __builtin_assume_aligned(b_row + int64_t{j * Mmac::kN} * stride_b + kb / 2, BAlignment),
                    sizeof(WeightVector));
        }
        ActivationVector a_regs[MTiles]{};
        if constexpr(DirectActivation)
        {
            // A small M tile fits in registers. Load the same K fragments
            // as direct B, and leave lanes beyond the final row at zero.
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
            {
                const int row = block_m + input_m + i * Mmac::kM;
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
                const int i = tid + v * Threads;
                const int row = i / AVectors;
                const int offset = i % AVectors * sizeof(Vec);
                const auto* src = a + int64_t{block_m + row} * stride_a + kb + offset;
                __builtin_memcpy(__builtin_assume_aligned(&a_lds[row][lds_offset(offset, row, AVectors)], 16),
                                 __builtin_assume_aligned(src, 16), sizeof(Vec));
            }
        }
        if constexpr(!DirectWeight)
        {
            #pragma unroll
            for(int v = 0; v < Tile::BlockN * BVectors / Threads; ++v)
            {
                const int i = tid + v * Threads;
                const int col = i / BVectors;
                const int offset = i % BVectors * sizeof(Vec);
                const auto* src = b + int64_t{block_n + col} * stride_b + kb / 2 + offset;
                __builtin_memcpy(__builtin_assume_aligned(&b_lds[col][lds_offset(offset, col, BVectors)], 16),
                                 __builtin_assume_aligned(src, 16), sizeof(Vec));
            }
        }
        if constexpr(!DirectActivation)
            __syncthreads(); // All four waves consume the same staged tile.
        if constexpr(CoalescedWeight)
        {
            const int source = (lane % Mmac::kBNLane) * Mmac::kABKLane + lane / Mmac::kBNLane;
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                #pragma unroll
                for(int step = 0; step < KTile / Mmac::kK; ++step)
                    packed_b[j][step] = __builtin_amdgcn_ds_bpermute(source * 4, packed_b[j][step]);
        }
        #pragma unroll
        for(int step = 0; step < KTile / Mmac::kK; ++step)
        {
            const int k = lane_k + step * (DirectWeight ? Mmac::kABKPerLane : Mmac::kK);
            Mmac::AVecType av[MTiles];
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
            {
                if constexpr(DirectActivation)
                {
                    const auto a_word = a_regs[i][step];
                    if constexpr(KParts > 1)
                    {
                        // Permute A once to match the even/odd nibble lanes of every B column.
                        using Words = ck_tile::ext_vector_t<uint32_t, 2>;
                        const auto x = ck_tile::bit_cast<Words>(a_word);
                        const Words packed_a{__builtin_amdgcn_perm(x[1], x[0], 0x06040200u),
                                             __builtin_amdgcn_perm(x[1], x[0], 0x07050301u)};
                        av[i] = ck_tile::bit_cast<Mmac::AVecType>(packed_a);
                    }
                    else
                        av[i] = ck_tile::bit_cast<Mmac::AVecType>(a_word);
                }
                else
                {
                    const int row = input_m + i * Mmac::kM;
                    __builtin_memcpy(
                        &av[i], __builtin_assume_aligned(&a_lds[row][lds_offset(k, row, AVectors)], 8),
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
                    const int col = input_n + j * Mmac::kN;
                    __builtin_memcpy(
                        &packed,
                        __builtin_assume_aligned(&b_lds[col][lds_offset(k / 2, col, BVectors)], 4),
                        sizeof(packed));
                }
                Mmac::BVecType bv;
                if constexpr(KParts > 1)
                {
                    constexpr uint32_t HighNibble = 0xf0f0f0f0u;
                    const ck_tile::ext_vector_t<uint32_t, 2> split{packed & HighNibble,
                                                                 (packed << 4) & HighNibble};
                    bv = ck_tile::bit_cast<Mmac::BVecType>(split);
                }
                else
                    bv = unpack_packed_weight(packed);
                #pragma unroll
                for(int i = 0; i < MTiles; ++i)
                    MmacTransC{}(acc[i][j], av[i], bv);
            }
        }
        if constexpr(!DirectActivation)
            __syncthreads(); // Wait for every wave before overwriting LDS.
    }
    if constexpr(AllowPackedTail)
    {
        // The partition that owns the final K tile accumulates its valid
        // fragments before the normal INT32 partition reduction.
        if(full_k < common_k && k_part == (full_k / KTile) % KParts)
        {
            const int fragment_k = lane / Mmac::kAMLane * Mmac::kABKPerLane;
            const int8_t* a_row[MTiles];
            const uint8_t* b_row[NTiles];
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
            {
                const int row = block_m + input_m + i * Mmac::kM;
                a_row[i] = row < arg.M ? a + int64_t{row} * stride_a + fragment_k : nullptr;
            }
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                b_row[j] = b + int64_t{block_n + input_n + j * Mmac::kN} * stride_b +
                           fragment_k / 2;
            for(int kb = full_k; kb < common_k; kb += Mmac::kK)
                accumulate_w4a8_fragments<true, true>(
                    a_row, b_row, acc, kb, kb + fragment_k < common_k);
        }
    }
    if constexpr(CompactM > 0)
    {
        static_assert(DirectActivation && ParallelReduce && MTiles == 1 && WavesPerK == 1);
        constexpr int Columns = Tile::BlockN;
        constexpr int Pitch = Columns + 16;
        __shared__ int32_t partial[KParts][CompactM][Pitch];
        #pragma unroll
        for(int j = 0; j < NTiles; ++j)
        {
            const int col = j * Mmac::kN + lane % MmacTransC::kCNLane;
            #pragma unroll
            for(int r = 0; r < MmacTransC::kCM0PerLane; ++r)
            {
                const int row = lane / MmacTransC::kCNLane + r * MmacTransC::kCMLane;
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
            const int row = element / Columns;
            const int col = element % Columns;
            const int m = first_m + row;
            const int n = block_n + col;
            if(row < CompactM && m < arg.M)
            {
                int32_t acc_sum = 0;
                #pragma unroll
                for(int part = 0; part < KParts; ++part)
                    acc_sum += partial[part][row][col];
                const float sa = scale.a ? scale.a[int64_t{m} * scale.a_stride] : 1.0f;
                const float sb = scale.b ? scale.b[int64_t{n} * scale.b_stride] : 1.0f;
                output[int64_t{m} * arg.stride_E + n] = dequantize_w4a8<C>(acc_sum, sa, sb);
            }
        }
        return;
    }
    else if constexpr(ParallelReduce)
    {
        static_assert(KParts > 1 && DirectActivation);
        constexpr int Lanes = WavesPerK * WaveSize;
        const int lane_in_part = wave * WaveSize + lane;
        constexpr int Components = MmacTransC::kCM0PerLane;
        // Assign one or more output fragments to each partition. Keep each
        // fragment contiguous in LDS so its output lanes use different banks.
        __shared__ int32_t sums[MTiles][NTiles][Components][KParts][Lanes];
        #pragma unroll
        for(int i = 0; i < MTiles; ++i)
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
                #pragma unroll
                for(int row = 0; row < Components; ++row)
                {
                    const int m = first_m + i * Mmac::kM + lane / MmacTransC::kCNLane +
                                  row * MmacTransC::kCMLane;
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
                    const int m = first_m + i * Mmac::kM + lane / MmacTransC::kCNLane +
                                  row * MmacTransC::kCMLane;
                    const int n = first_n + j * Mmac::kN + lane % MmacTransC::kCNLane;
                    if(k_part == worker && m < arg.M)
                    {
                        int32_t sum = 0;
                        #pragma unroll
                        for(int p = 0; p < KParts; ++p)
                            sum += sums[i][j][row][p][lane_in_part];
                        const float sa = scale.a ? scale.a[int64_t(m) * scale.a_stride] : 1.0f;
                        const float sb = scale.b ? scale.b[int64_t(n) * scale.b_stride] : 1.0f;
                        output[int64_t(m) * arg.stride_E + n] = dequantize_w4a8<C>(sum, sa, sb);
                    }
                }
        return;
    }
    else if constexpr(KParts > 1)
    {
        // The first K partition keeps its sum in registers. Reduce the other
        // partitions once per output tile, before applying channel scales.
        __shared__ Mmac::CVecType partial[KParts - 1][MTiles][NTiles][WavesPerK * WaveSize];
        const int lane_in_part = wave * WaveSize + lane;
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
    store_w4a8_tile<C, DirectActivation>(arg, scale, acc, first_m, first_n, lane);
}

template <typename C, int KLanes, bool Aligned, int Rows, bool MaskM>
CK_TILE_DEVICE void w4a8_decode_rows(const ck_tile::UniversalGemmKernelArgs<>& arg,
                                      const Scales& scale)
{
    constexpr int LanesN = WaveSize / KLanes;
    constexpr int Cols = LanesN * WavesPerBlock;
    constexpr int StepK = 16;
    constexpr int ChunkK = KLanes * StepK;
    using AFragment = ck_tile::ext_vector_t<int32_t, 4>;
    using BPacked = ck_tile::ext_vector_t<uint32_t, 2>;
    const int k_lane = threadIdx.x % KLanes;
    const int wave = threadIdx.x / WaveSize;
    const int lane_n = threadIdx.x % WaveSize / KLanes;
    const int n_base = blockIdx.x * Cols + wave * LanesN + lane_n;
    if(n_base >= arg.N)
        return;
    const auto* a = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    int32_t low_sum[Rows]{};
    int32_t high_sum[Rows]{};
    for(int k = k_lane * StepK; k < arg.K; k += ChunkK)
    {
        const auto* src_b = b + int64_t{n_base} * arg.stride_Bs[0] + k / 2;
        if constexpr(Aligned)
            src_b = static_cast<const uint8_t*>(__builtin_assume_aligned(src_b, 8));
        BPacked bv;
        __builtin_memcpy(&bv, src_b, sizeof(bv));
        const auto left = unpack_packed_weight(bv[0]);
        const auto right = unpack_packed_weight(bv[1]);
        #pragma unroll
        for(int row = 0; row < Rows; ++row)
        {
            if constexpr(MaskM)
            {
                if(row >= arg.M)
                    continue;
            }
            AFragment av;
            const auto* src_a = a + int64_t{row} * arg.stride_As[0] + k;
            if constexpr(Aligned)
                src_a = static_cast<const int8_t*>(__builtin_assume_aligned(src_a, 16));
            __builtin_memcpy(&av, src_a, sizeof(av));

            low_sum[row] = __builtin_amdgcn_sdot4(av[0], left[0], low_sum[row], false);
            low_sum[row] = __builtin_amdgcn_sdot4(av[1], left[1], low_sum[row], false);
            high_sum[row] = __builtin_amdgcn_sdot4(av[2], right[0], high_sum[row], false);
            high_sum[row] = __builtin_amdgcn_sdot4(av[3], right[1], high_sum[row], false);
        }
    }
    #pragma unroll
    for(int row = 0; row < Rows; ++row)
    {
        if constexpr(MaskM)
        {
            if(row >= arg.M)
                continue;
        }
        int32_t acc = low_sum[row] + high_sum[row];
        #pragma unroll
        for(int shift = KLanes / 2; shift != 0; shift /= 2)
            acc += __shfl_down(acc, shift, KLanes);
        if(k_lane == 0)
        {
            const float sa = scale.a ? scale.a[int64_t{row} * scale.a_stride] : 1.0f;
            const float sb = scale.b ? scale.b[int64_t{n_base} * scale.b_stride] : 1.0f;
            static_cast<C*>(arg.e_ptr)[int64_t{row} * arg.stride_E + n_base] =
                dequantize_w4a8<C>(acc, sa, sb);
        }
    }
}

template <typename C, int KLanes, int Rows, bool MaskM>
CK_TILE_DEVICE void compute_w4a8_decode(const ck_tile::UniversalGemmKernelArgs<>& arg,
                                        const Scales& scale)
{
    const auto a_alignment = reinterpret_cast<uintptr_t>(arg.as_ptr[0]) |
                             (Rows == 1 ? 0u : uint32_t(arg.stride_As[0]));
    const auto b_alignment = reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) |
                             uint32_t(arg.stride_Bs[0]);
    if((a_alignment & 15u) == 0 && (b_alignment & 7u) == 0)
        w4a8_decode_rows<C, KLanes, true, Rows, MaskM>(arg, scale);
    else
        w4a8_decode_rows<C, KLanes, false, Rows, MaskM>(arg, scale);
}

template <typename C, int KLanes, int Rows>
__global__ void grouped_w4a8_nt_dot(const Args* args, const Scales* scales, int n, int k)
{
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.M <= 0 || arg.M > Rows || arg.N != n || arg.K != k)
        return;
    const auto& scale = scales[blockIdx.z];
    if constexpr(Rows > 1)
    {
        if(arg.M < Rows)
        {
            compute_w4a8_decode<C, KLanes, Rows, true>(arg, scale);
            return;
        }
    }
    compute_w4a8_decode<C, KLanes, Rows, false>(arg, scale);
}

template <typename C, int KLanes, int Rows = 1>
void launch_w4a8_dot(const Args* args, const Scales* scales, int groups, int n, int k, hipStream_t stream)
{
    constexpr int Cols = WaveSize * WavesPerBlock / KLanes;
    const dim3 grid((n - 1) / Cols + 1, 1, groups);
    grouped_w4a8_nt_dot<C, KLanes, Rows><<<grid, WavesPerBlock * WaveSize, 0, stream>>>(
        args, scales, n, k);
}

template <typename C, int KLanes, int Waves>
__global__ void w4a8_dot_one_row(const Args* args, const Scales* scales, int n, int k)
{
    constexpr int StepK = 32;
    static_assert(KLanes == 8 || KLanes == 16 || KLanes == 32);
    using AVector = ck_tile::ext_vector_t<int32_t, StepK / 4>;
    using BVector = ck_tile::ext_vector_t<uint32_t, StepK / 8>;
    const auto& a = args[blockIdx.z].group_karg;
    if(a.M != 1 || a.N != n || a.K != k)
        return;
    const int tid = threadIdx.x;
    constexpr int Columns = WaveSize * Waves / KLanes;
    const int col = blockIdx.x * Columns + tid / KLanes;
    const int k_lane = tid % KLanes;
    if(col >= n)
        return;
    const auto* ap = static_cast<const int8_t*>(a.as_ptr[0]);
    const auto* bp = static_cast<const uint8_t*>(a.bs_ptr[0]) + int64_t(col) * a.stride_Bs[0];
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
            const auto w = unpack_packed_weight(bv[i]);
            low = __builtin_amdgcn_sdot4(av[2 * i], w[0], low, false);
            high = __builtin_amdgcn_sdot4(av[2 * i + 1], w[1], high, false);
        }
    }
    // Row shifts reduce each group of up to 16 K lanes without LDS. A
    // 32-lane subgroup combines the two 16-lane rows once at the end.
    int32_t value = low + high;
    value += __builtin_amdgcn_mov_dpp(value, 0x101, 0xf, 0xf, false);
    value += __builtin_amdgcn_mov_dpp(value, 0x102, 0xf, 0xf, false);
    value += __builtin_amdgcn_mov_dpp(value, 0x104, 0xf, 0xf, false);
    if constexpr(KLanes >= 16)
        value += __builtin_amdgcn_mov_dpp(value, 0x108, 0xf, 0xf, false);
    if constexpr(KLanes == 32)
        value += __shfl_down(value, 16, KLanes);
    if(k_lane == 0)
    {
        const auto& scale = scales[blockIdx.z];
        const float sa = scale.a ? scale.a[0] : 1.0f;
        const float sb = scale.b ? scale.b[int64_t(col) * scale.b_stride] : 1.0f;
        static_cast<C*>(a.e_ptr)[col] = dequantize_w4a8<C>(value, sa, sb);
    }
}
template <typename C, int KLanes, int Waves>
void launch_w4a8_one_row(const Args* args, const Scales* scales, int groups, int n, int k,
                         hipStream_t stream)
{
    constexpr int Columns = WaveSize * Waves / KLanes;
    const dim3 grid((n - 1) / Columns + 1, 1, groups);
    w4a8_dot_one_row<C, KLanes, Waves><<<grid, WaveSize * Waves, 0, stream>>>(args, scales, n, k);
}

template <typename C, int KLanes, int Waves, int UnrollFactor, bool Aligned>
CK_TILE_DEVICE void w4a8_one_row_step16_impl(const ck_tile::UniversalGemmKernelArgs<>& a,
                                             const Scales& scale,
                                             int col,
                                             int k_lane,
                                             int k)
{
    constexpr int StepK = 16;
    using AVector = ck_tile::ext_vector_t<int32_t, StepK / 4>;
    using BVector = ck_tile::ext_vector_t<uint32_t, StepK / 8>;
    const auto* ap = static_cast<const int8_t*>(a.as_ptr[0]);
    const auto* bp = static_cast<const uint8_t*>(a.bs_ptr[0]) + int64_t(col) * a.stride_Bs[0];
    int32_t low = 0, high = 0;
    constexpr int StrideK = KLanes * StepK;
    int at = k_lane * StepK;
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
            const auto w0 = unpack_packed_weight(bv[u][0]);
            const auto w1 = unpack_packed_weight(bv[u][1]);
            low = __builtin_amdgcn_sdot4(av[u][0], w0[0], low, false);
            low = __builtin_amdgcn_sdot4(av[u][1], w0[1], low, false);
            high = __builtin_amdgcn_sdot4(av[u][2], w1[0], high, false);
            high = __builtin_amdgcn_sdot4(av[u][3], w1[1], high, false);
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
        const auto w0 = unpack_packed_weight(bv[0]);
        const auto w1 = unpack_packed_weight(bv[1]);
        low = __builtin_amdgcn_sdot4(av[0], w0[0], low, false);
        low = __builtin_amdgcn_sdot4(av[1], w0[1], low, false);
        high = __builtin_amdgcn_sdot4(av[2], w1[0], high, false);
        high = __builtin_amdgcn_sdot4(av[3], w1[1], high, false);
    }
    int32_t value = low + high;
    value += __builtin_amdgcn_mov_dpp(value, 0x101, 0xf, 0xf, false);
    value += __builtin_amdgcn_mov_dpp(value, 0x102, 0xf, 0xf, false);
    value += __builtin_amdgcn_mov_dpp(value, 0x104, 0xf, 0xf, false);
    if constexpr(KLanes >= 16)
        value += __builtin_amdgcn_mov_dpp(value, 0x108, 0xf, 0xf, false);
    if constexpr(KLanes == 32)
        value += __shfl_down(value, 16, KLanes);
    if(k_lane == 0)
    {
        const float sa = scale.a ? scale.a[0] : 1.0f;
        const float sb = scale.b ? scale.b[int64_t(col) * scale.b_stride] : 1.0f;
        static_cast<C*>(a.e_ptr)[col] = dequantize_w4a8<C>(value, sa, sb);
    }
}

template <typename C, int KLanes, int Waves, int UnrollFactor>
__global__ void w4a8_dot_one_row_step16(const Args* args, const Scales* scales, int n, int k)
{
    static_assert(KLanes == 8 || KLanes == 16 || KLanes == 32);
    const auto& a = args[blockIdx.z].group_karg;
    if(a.M != 1 || a.N != n || a.K != k)
        return;
    const int tid = threadIdx.x;
    constexpr int Columns = WaveSize * Waves / KLanes;
    const int col = blockIdx.x * Columns + tid / KLanes;
    const int k_lane = tid % KLanes;
    if(col >= n)
        return;
    const auto a_align = reinterpret_cast<uintptr_t>(a.as_ptr[0]);
    const auto b_align = reinterpret_cast<uintptr_t>(a.bs_ptr[0]) | uint32_t(a.stride_Bs[0]);
    if((a_align & 15u) == 0 && (b_align & 7u) == 0)
        w4a8_one_row_step16_impl<C, KLanes, Waves, UnrollFactor, true>(a, scales[blockIdx.z], col, k_lane, k);
    else
        w4a8_one_row_step16_impl<C, KLanes, Waves, UnrollFactor, false>(a, scales[blockIdx.z], col, k_lane, k);
}

template <typename C, int KLanes, int Waves, int UnrollFactor>
void launch_w4a8_one_row_step16(const Args* args, const Scales* scales, int groups, int n, int k,
                                hipStream_t stream)
{
    constexpr int Columns = WaveSize * Waves / KLanes;
    const dim3 grid((n - 1) / Columns + 1, 1, groups);
    w4a8_dot_one_row_step16<C, KLanes, Waves, UnrollFactor><<<grid, WaveSize * Waves, 0, stream>>>(
        args, scales, n, k);
}

template <typename C,
          typename Tile,
          int KTile = SharedK,
          bool ParallelReduce = false,
          bool CoalescedWeight = false,
          bool AllowPackedTail = false,
          bool AllowNTail = false,
          int CompactM = 0>
void launch_w4a8_register_decode(const Args* args,
                                 const Scales* scales,
                                 int groups,
                                 int m,
                                 int n,
                                 int k,
                                 hipStream_t stream)
{
    const dim3 grid((AllowPackedTail || AllowNTail) ? (n - 1) / Tile::BlockN + 1
                                                 : n / Tile::BlockN,
                    (m - 1) / Tile::BlockM + 1, groups);
    grouped_w4a8_nt_k_tile<C, Tile, true, true, KTile, ParallelReduce, CoalescedWeight, AllowPackedTail, CompactM>
        <<<grid, Tile::BlockWaves * WaveSize, 0, stream>>>(args, scales, n, k);
}

template <typename C, int NTiles, int KTile>
void launch_w4a8_compact_decode(const Args* args, const Scales* scales, int groups, int m, int n,
                                int k, hipStream_t stream)
{
    using Tile = W4a8Tile<1, NTiles, 1, 8, 8>;
    if(m <= 2)
        return launch_w4a8_register_decode<C, Tile, KTile, true, true, false, false, 2>(
            args, scales, groups, m, n, k, stream);
    if(m == 4)
        return launch_w4a8_register_decode<C, Tile, KTile, true, true, false, false, 4>(
            args, scales, groups, m, n, k, stream);
    launch_w4a8_register_decode<C, Tile, KTile, true, true, false, false, 8>(
        args, scales, groups, m, n, k, stream);
}

template <int Rows, int Batch, int Waves, bool MaskRows_ = false, int KTeams = 1,
          bool WidePackedB = false, bool BatchKHalfReads = false, bool MaskPackedNTail = false,
          bool PipelineKTail = false, int PackedAReadBatch = 0, bool WideB512 = false,
          int ProdWavesOverride = 0>
struct W4WaspProblem : ck_tile::GroupedInt8NtWaspCoreProblem<
                           Rows, false, Waves, 4, Batch, true, true, 0, false,
                           ck_tile::int8_nt_b_address::ByteOffset, Waves, true>
{
    static constexpr bool MaskRows = MaskRows_;
    static constexpr bool PackBf16 = false;
    using Base = ck_tile::GroupedInt8NtWaspCoreProblem<
                           Rows, false, Waves, 4, Batch, true, true, 0, false,
                           ck_tile::int8_nt_b_address::ByteOffset, Waves, true>;
    static constexpr ck_tile::index_t ProducerWaves =
        ProdWavesOverride > 0 ? ProdWavesOverride : Base::ProducerWaves;
    static constexpr int Threads = KTeams * 64 * (ProducerWaves + Waves);
    using Pipeline = ck_tile::GroupedInt8NtWaspPipeline<typename Base::PipelineProblem,
                         ck_tile::GemmPipelineAgBgCrCompV4DefaultPolicy,
                         Waves, Batch, true, true, 0, false, ck_tile::int8_nt_b_address::ByteOffset,
                         true, false, false, false, true, KTeams, WidePackedB, BatchKHalfReads,
                         MaskPackedNTail, PipelineKTail, PackedAReadBatch, WideB512, ProdWavesOverride>;
    static constexpr bool MaskNTail = MaskPackedNTail;
};

template <class Problem>
struct W4WaspPackedOutput : Problem
{
    static constexpr bool PackBf16 = true;
};

template <class Problem>
struct W4WaspReverseOddG : Problem
{
    static constexpr bool ReverseOddGroup = true;
};

template <int Rows, int Waves, int KTeams, int ReadBatch>
using W4WaspBatchedA =
    W4WaspPackedOutput<W4WaspProblem<Rows, Rows == 16 ? 1 : 2, Waves, false, KTeams,
                                      true, false, false, false, ReadBatch>>;

template <int Rows, int Waves, int KTeams, int ReadBatch, bool MaskNTail = false, bool PipeKTail = false>
using W4WaspBatchedAFlex =
    W4WaspPackedOutput<W4WaspProblem<Rows, Rows == 16 ? 1 : 2, Waves, false, KTeams,
                                      true, false, MaskNTail, PipeKTail, ReadBatch>>;

template <int Rows, int Batch, int Waves>
using W4WaspPackedKTail =
    W4WaspPackedOutput<W4WaspProblem<Rows, Batch, Waves, false, 1, true, false, true, true>>;

using W4WaspShortPrefill = W4WaspPackedOutput<W4WaspProblem<128, 2, 8, false, 1, true>>;

template <int Rows, int Prod, int Waves, bool ReverseOdd = false>
using W4WaspWideB512Rows = std::conditional_t<
    ReverseOdd,
    W4WaspReverseOddG<W4WaspPackedOutput<
        W4WaspProblem<Rows, Prod, Waves, false, 1, true, false, false, false, 0, true>>>,
    W4WaspPackedOutput<
        W4WaspProblem<Rows, Prod, Waves, false, 1, true, false, false, false, 0, true>>>;

template <int Waves, bool ReverseOdd = false>
using W4WaspWideB512 = W4WaspWideB512Rows<128, 2, Waves, ReverseOdd>;

template <class Problem, int K>
struct W4WaspFixedK : Problem
{
    struct Pipeline : Problem::Pipeline
    {
        using Base = typename Problem::Pipeline;
        static_assert(K % Base::kStageK == 0);

        CK_TILE_DEVICE void run_raw_into(const int8_t* a,
                                         ck_tile::index_t a_pitch,
                                         ck_tile::index_t valid_m,
                                         const int8_t* b,
                                         ck_tile::index_t b_pitch,
                                         ck_tile::index_t n,
                                         ck_tile::index_t n_origin,
                                         ck_tile::index_t,
                                         typename Base::AccTile& acc,
                                         void* lds) const
        {
            Base::run_raw_into(a, a_pitch, valid_m, b, b_pitch, n, n_origin, K / Base::kStageK,
                               acc, lds);
        }
    };
};

CK_TILE_DEVICE uint32_t round_w4a8_bf16_high_bits(float value)
{
    using ck_tile::int8_nt_paired_fast::bf16_add_rne;
    using ck_tile::int8_nt_paired_fast::bf16_lsb;
    const uint32_t bits = ck_tile::bit_cast<uint32_t>(value);
    const uint32_t rounded = bf16_add_rne(bits, bf16_lsb(bits));
    // Keep the NaN payload rule of float_to_bf16_rtn_raw before packing.
    const uint32_t nan = bits | ((bits & 0xffffu) ? 0x10000u : 0u);
    return value != value ? nan : rounded;
}

template <class C, bool PackBf16, bool GlobalStore = false>
CK_TILE_DEVICE void store_w4a8_mmac_packed(void* dst_ptr,
                                           int r0,
                                           int r1,
                                           int r2,
                                           int r3,
                                           float sa,
                                           const float (&sb)[4])
{
    auto* dst = __builtin_assume_aligned(dst_ptr, 8);
    using ck_tile::int8_nt_paired_fast::FloatPair;
    using ck_tile::int8_nt_paired_fast::pk_mul;
    const FloatPair scale_a{sa, sa};
    // W4A8 accumulators are multiples of 16. Remove that
    // factor and preserve the FP32 rounding between A and B scales.
    const auto low = pk_mul(pk_mul(FloatPair{float(r0 >> 4), float(r1 >> 4)}, scale_a),
                            FloatPair{sb[0], sb[1]});
    const auto high = pk_mul(pk_mul(FloatPair{float(r2 >> 4), float(r3 >> 4)}, scale_a),
                             FloatPair{sb[2], sb[3]});
    uint32_t out[2];
    if constexpr(PackBf16 &&
                 std::is_same_v<C, ck_tile::bf16_t> &&
                 CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
    {
        using ck_tile::int8_nt_paired_fast::bf16_pack_halves;
        out[0] = bf16_pack_halves(round_w4a8_bf16_high_bits(low[0]),
                                  round_w4a8_bf16_high_bits(low[1]));
        out[1] = bf16_pack_halves(round_w4a8_bf16_high_bits(high[0]),
                                  round_w4a8_bf16_high_bits(high[1]));
    }
    else
    {
        const C vals[] = {ck_tile::type_convert<C>(low[0]), ck_tile::type_convert<C>(low[1]),
                          ck_tile::type_convert<C>(high[0]), ck_tile::type_convert<C>(high[1])};
        __builtin_memcpy(out, vals, sizeof(out));
    }
    if constexpr(GlobalStore)
    {
        uint64_t packed64;
        __builtin_memcpy(&packed64, out, sizeof(packed64));
        asm volatile("global_store_dwordx2 %0, %1, off\n" ::"v"(dst), "v"(packed64) : "memory");
    }
    else
    {
        __builtin_memcpy(dst, out, sizeof(out));
    }
}

template <class C, class P, bool VectorEpilogue>
struct W4WaspEpilogue
{
    CK_TILE_DEVICE void operator()(const ck_tile::UniversalGemmKernelArgs<>& arg, int mb, int nb,
                                   const typename P::Pipeline::AccTile& acc, Scales scales) const
    {
        const int lane = ck_tile::get_lane_id(), wave = ck_tile::get_warp_id();
        if(wave < P::ProducerWaves)
            return;
        const int n = nb + (wave - P::ProducerWaves) * 32 + (lane / 16) * 4;
        const bool full_stripe = !P::MaskNTail || n + 16 < arg.N;
        float sb[2][4]{};
        const bool load_scale_vectors = VectorEpilogue && scales.b && scales.b_stride == 1 &&
                                        (reinterpret_cast<uintptr_t>(scales.b) & 15u) == 0;
        if(load_scale_vectors)
        {
            __builtin_memcpy(sb[0], __builtin_assume_aligned(scales.b + n, 16), sizeof(sb[0]));
            if(full_stripe)
                __builtin_memcpy(sb[1], __builtin_assume_aligned(scales.b + n + 16, 16), sizeof(sb[1]));
        }
        else
        {
            #pragma unroll
            for(int j = 0; j < 2; ++j)
                #pragma unroll
                for(int col = 0; col < 4; ++col)
                    sb[j][col] =
                        scales.b && (j == 0 || full_stripe)
                            ? scales.b[int64_t(n + j * 16 + col) * scales.b_stride]
                            : 1.0f;
        }
        #pragma unroll
        for(int i = 0; i < P::BM / 16; ++i)
        {
            const int row = mb + (lane & 15) + i * 16;
            const bool valid_row = !P::MaskRows || row < arg.M;
            const float sa = valid_row && scales.a ? scales.a[int64_t(row) * scales.a_stride] : 1.0f;
            auto* row_ptr = static_cast<C*>(arg.e_ptr) + int64_t(valid_row ? row : 0) * arg.stride_E + n;
            #pragma unroll
            for(int j = 0; j < 2; ++j)
            {
                if(j == 1 && !full_stripe)
                    continue;
                const auto v = acc.v[i * 2 + j];
                int r0 = v[0], r1 = v[1], r2 = v[2], r3 = v[3];
                ck_tile::transpose_mmac_4x4(lane, lane / 16, r0, r1, r2, r3);
                // All lanes participate in the transpose before masking stores.
                if(!valid_row)
                    continue;
                auto* dst = __builtin_assume_aligned(row_ptr + j * 16, 8);
                if constexpr(VectorEpilogue)
                    store_w4a8_mmac_packed<C, P::PackBf16>(dst, r0, r1, r2, r3, sa, sb[j]);
                else
                {
                    const C out[] = {dequantize_w4a8<C>(r0, sa, sb[j][0]),
                                     dequantize_w4a8<C>(r1, sa, sb[j][1]),
                                     dequantize_w4a8<C>(r2, sa, sb[j][2]),
                                     dequantize_w4a8<C>(r3, sa, sb[j][3])};
                    __builtin_memcpy(dst, &out, sizeof(out));
                }
            }
        }
    }
};

template <typename P>
CK_TILE_DEVICE void accumulate_w4a8_wasp_tail(const ck_tile::UniversalGemmKernelArgs<>& arg,
                                             int mb,
                                             int nb,
                                             typename P::Pipeline::AccTile& acc)
{
    const int lane = ck_tile::get_lane_id();
    const int wave = ck_tile::get_warp_id() - P::ProducerWaves;
    const int fragment_k = lane / Mmac::kAMLane * Mmac::kABKPerLane;
    const int col = nb + wave * 32 + lane % Mmac::kBNLane;
    const auto* a = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const auto* first_b = b + int64_t{col} * arg.stride_Bs[0] + fragment_k / 2;
    const bool full_stripe = !P::MaskNTail || col + Mmac::kN < arg.N;
    // The pipeline consumed complete K128 stages. Add the remaining native
    // MMAC fragments to the same accumulators before applying either scale.
    for(int k = arg.K / SharedK * SharedK; k < arg.K; k += Mmac::kK)
    {
        const bool valid_k = k + fragment_k < arg.K;
        uint32_t packed[2]{};
        if(valid_k)
        {
            __builtin_memcpy(&packed[0], __builtin_assume_aligned(first_b + k / 2, 4), 4);
            if(full_stripe)
            {
                const auto* second_b = first_b + int64_t{Mmac::kN} * arg.stride_Bs[0];
                __builtin_memcpy(&packed[1], __builtin_assume_aligned(second_b + k / 2, 4), 4);
            }
        }
        const auto b0 = unpack_packed_weight(packed[0]);
        const auto b1 = unpack_packed_weight(packed[1]);
        #pragma unroll
        for(int i = 0; i < P::Pipeline::AccTile::kMIters; ++i)
        {
            const int row = mb + i * Mmac::kM + lane % Mmac::kAMLane;
            Mmac::AVecType av{};
            if(valid_k && (!P::MaskRows || row < arg.M))
            {
                const auto* src = a + int64_t{row} * arg.stride_As[0] + k + fragment_k;
                __builtin_memcpy(&av, __builtin_assume_aligned(src, 8), sizeof(av));
            }
            Mmac{}(acc.v[i * 2], av, b0);
            Mmac{}(acc.v[i * 2 + 1], av, b1);
        }
    }
}

template <typename C, typename P, bool VectorEpilogue, bool AllowPackedTail>
__global__ __launch_bounds__(P::Threads)
void grouped_w4a8_nt_wasp(const Args* args, const Scales* scales, int n, int k)
{
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.N != n || arg.K != k)
        return;
    const auto& scale = scales[blockIdx.z];
    using Kernel = ck_tile::GroupedInt8NtWaspKernel<P, std::is_same_v<C, ck_tile::bf16_t>>;
    Kernel::template run_tile<false, P::MaskRows, AllowPackedTail>(
        args,
        [&scale](const auto&, const auto& a, int mb, int nb, int8_t*) {
            // Each wave handles a disjoint 16x32 sub-tile when a group has
            // ragged M or strides unsuitable for the native loads.
            constexpr int FallbackM = Mmac::kM;
            constexpr int FallbackN = 2 * Mmac::kN;
            constexpr int NumWaves = P::Threads / WaveSize;
            const int tiles_m = (ck_tile::min(P::BM, a.M - mb) - 1) / FallbackM + 1;
            const int tiles_n = (ck_tile::min(P::BN, a.N - nb) - 1) / FallbackN + 1;
            const int lane = ck_tile::get_lane_id();
            for(int t = ck_tile::get_warp_id(); t < tiles_m * tiles_n; t += NumWaves)
                compute_w4a8_tile<C, 1, 2, false, true>(
                    a, scale, mb + (t / tiles_n) * FallbackM, nb + (t % tiles_n) * FallbackN, lane);
        },
        [&scale](const auto& original, const auto&, int mb, int nb, auto& acc, int8_t*) {
            if constexpr(P::Pipeline::KTeamCount > 1)
                if(ck_tile::get_warp_id() >= P::Pipeline::kNumWavesTotal)
                    return;
            if constexpr(AllowPackedTail && !P::Pipeline::HasPipelineKTail)
                accumulate_w4a8_wasp_tail<P>(original, mb, nb, acc);
            W4WaspEpilogue<C, P, VectorEpilogue>{}(original, mb, nb, acc, scale);
        });
}

template <typename C, typename P, bool VectorEpilogue = false, bool AllowPackedTail = false>
void launch_w4a8_wasp(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                     hipStream_t stream)
{
    const auto tiles = ((m - 1) / P::BM + 1) * ((n - 1) / P::BN + 1);
    const dim3 grid(tiles, 1, groups);
    grouped_w4a8_nt_wasp<C, P, VectorEpilogue, AllowPackedTail><<<grid, P::Threads, 0, stream>>>(args, scales, n, k);
}

template <typename C, int Rows, bool WidePackedB, bool BatchKHalfReads = false>
void launch_w4a8_team_decode(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                             hipStream_t stream)
{
    static_assert(Rows == 16 || Rows == 32);
    constexpr int Batch = Rows / 16;
    if(k % (4 * SharedK) == 0)
    {
        if(k > 4096 || (Rows == 32 && k >= 3584 && groups >= 8))
        {
            launch_w4a8_wasp<C, W4WaspProblem<Rows, Batch, 2, false, 4, WidePackedB, BatchKHalfReads>, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if constexpr(Rows == 16)
        {
            if(k > 3072)
            {
                launch_w4a8_wasp<C, W4WaspProblem<Rows, Batch, 1, false, 4, WidePackedB, BatchKHalfReads>, true>(
                    args, scales, groups, m, n, k, stream);
                return;
            }
        }
    }
    launch_w4a8_wasp<C, W4WaspProblem<Rows, Batch, 2, false, 2, WidePackedB, BatchKHalfReads>, true>(
        args, scales, groups, m, n, k, stream);
}


// Wide raw-NT B kernel (4r x 256B at BK=512 or 8r x 128B at BK=256) with
// per-warp in-place LDS transpose into MMAC B operand layout. Keeps total LDS
// <= 32 KiB for high occupancy while amortizing contiguous B loads.
// BOverlapMode: 0 = unbuffered B, 1 = double-buffered PingPongB,
//               2 = race-free FullOverlapB (A[1..] in VGPRs before B[next]),
//               3 = InPlaceB_g (reuse dead b_buf[*][0..3] slots during sub=1..3),
//               4 = AliasA1-compatible overlap for KSub == 2 (and FullOverlap-style for KSub > 2),
//               5 = one A LDS stage, reused for the wave-local B transpose.
// XposeOpt: bit 0 = HalfXpose, bit 1 = AliasA1, bit 3 = RevG, bit 4 = HighPrioCompute, bit 5 = BatchN16Xpose.
template <typename C, int BM, int WavesN, int KParts, int N16Tiles, int BK, int SubK,
          bool MaskRows, bool AllowPackedTail, bool MaskNTail, int BOverlapMode, int XposeOpt = 0,
          int SchedMode = 0, int EarlyBChunks = 0, bool SwizzleABytes = false>
__global__ __launch_bounds__(WavesN * KParts * WaveSize)
void grouped_w4a8_nt_wideb_xpose(const Args* args, const Scales* scales, int n, int k)
{
    using namespace ck_tile::grouped_int8_nt_wasp_core_detail;
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.M <= 0 || arg.N != n || arg.K != k)
        return;

    constexpr int BlockWaves = WavesN * KParts;
    constexpr int BN = WavesN * 16 * N16Tiles;
    constexpr int MIters = BM / 16;
    constexpr int KSub = BK / SubK;
    constexpr int SubK128 = SubK / 128;
    constexpr int K128Steps = BK / 128;
    constexpr int PackedBK = BK / 2;
    constexpr int BColsPerLoad = PackedBK / 16;
    constexpr int BRowsPerLoad = 64 / BColsPerLoad;
    constexpr int ChunksPerN16 = K128Steps;

    constexpr int AColsPerLoad = SubK / 16;
    constexpr int ARowsPerLoad = 64 / AColsPerLoad;
    constexpr int ALoadsTotal = (BM * SubK) / 1024;
    constexpr int ALoadsPerWave = ALoadsTotal >= WavesN ? ALoadsTotal / WavesN : 1;

    static_assert(BM % 16 == 0 && N16Tiles >= 1);
    static_assert(BK == 256 || BK == 512);
    static_assert(SubK == 128 || SubK == 256);
    static_assert(BK % SubK == 0 && KSub >= 2 && (KSub % 2 == 0));
    static_assert((BM * SubK) % 1024 == 0 && (ALoadsTotal < WavesN || ALoadsTotal % WavesN == 0));
    static_assert(BOverlapMode != 3 || (BK == 512 && SubK == 128 && ChunksPerN16 == 4));

    const int mb = int(blockIdx.y) * BM;
    const int n_tiles = (n - 1) / BN + 1;
    const int nb_idx = ((XposeOpt & 8) != 0 && (blockIdx.z & 1) != 0) ? (n_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);
    const int nb = nb_idx * BN;
    if(mb >= arg.M || nb >= n)
        return;

    const auto a_alignment = reinterpret_cast<uintptr_t>(arg.as_ptr[0]) | uint32_t(arg.stride_As[0]);
    const auto b_alignment = reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) | uint32_t(arg.stride_Bs[0]);
    const auto c_alignment = reinterpret_cast<uintptr_t>(arg.e_ptr) | (uint64_t{uint32_t(arg.stride_E)} * 2);
    if((a_alignment & 15u) != 0 || (b_alignment & 7u) != 0 || (c_alignment & 7u) != 0 ||
       (!MaskRows && arg.M % BM != 0) || (!MaskNTail && n % BN != 0) ||
       (!AllowPackedTail && k % BK != 0) || (AllowPackedTail && k % 16 != 0))
    {
        constexpr int FallbackM = Mmac::kM;
        constexpr int FallbackN = 2 * Mmac::kN;
        const int tiles_m = (ck_tile::min(BM, arg.M - mb) - 1) / FallbackM + 1;
        const int tiles_n = (ck_tile::min(BN, n - nb) - 1) / FallbackN + 1;
        const int lane = threadIdx.x & 63;
        const auto& scale = scales[blockIdx.z];
        for(int t = threadIdx.x / 64; t < tiles_m * tiles_n; t += BlockWaves)
            compute_w4a8_tile<C, 1, 2, false, true>(
                arg, scale, mb + (t / tiles_n) * FallbackM, nb + (t % tiles_n) * FallbackN, lane);
        return;
    }

    constexpr int StageBytesA = BM * SubK;
    constexpr bool BatchXpose = (XposeOpt & 32) != 0 && N16Tiles > 1;
    constexpr int XposeWarpBytes = (BatchXpose ? N16Tiles : 1) * ChunksPerN16 * 1024;
    constexpr bool HalfXpose = (XposeOpt & 1) != 0 && (WavesN >= 2) && (WavesN % 2 == 0);
    constexpr bool AliasA1 =
        (XposeOpt & 2) != 0 && (BOverlapMode == 0 || BOverlapMode == 1 || (BOverlapMode == 4 && KSub == 2) || BOverlapMode == 5);
    constexpr int TeamABytes = 2 * StageBytesA;
    constexpr int XposeSlots = HalfXpose ? (WavesN / 2) : WavesN;
    constexpr int TeamXposeBytes = XposeSlots * XposeWarpBytes;
    static_assert(BOverlapMode != 5 || (KParts == 1 && AliasA1 && !AllowPackedTail &&
                                       !MaskNTail));
    static_assert(BOverlapMode != 5 || EarlyBChunks == 0 ||
                  (SubK == 128 && EarlyBChunks < ChunksPerN16));
    static_assert(!SwizzleABytes || (BOverlapMode == 5 && SchedMode == 2 &&
                                    MIters >= 4 && MIters % 2 == 0));
    constexpr int AliasBytes = TeamXposeBytes > StageBytesA ? TeamXposeBytes : StageBytesA;
    constexpr int TeamLdsBytes = BOverlapMode == 5 ? AliasBytes :
                               (AliasA1 ? StageBytesA + AliasBytes : TeamABytes + TeamXposeBytes);
    constexpr int TotalBytes = KParts * TeamLdsBytes;
    constexpr int ReduceInts = KParts > 1 ? (KParts - 1) * MIters * N16Tiles * WavesN * WaveSize * 4 : 1;
    constexpr int TotalLdsBytes = TotalBytes > ReduceInts * 4 ? TotalBytes : ReduceInts * 4;
    __shared__ __align__(16) int8_t smem[TotalLdsBytes];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int k_part = KParts == 1 ? 0 : wave / WavesN;
    const int n_wave = KParts == 1 ? wave : wave % WavesN;

    const int valid_m = MaskRows ? ck_tile::min(BM, arg.M - mb) : BM;
    const uint32_t a_pitch = uint32_t(arg.stride_As[0]);
    const auto* a_base = static_cast<const int8_t*>(arg.as_ptr[0]) + int64_t(mb) * a_pitch;
    const buffer_rsrc_t a_rsrc = wasp_make_buffer_rsrc(a_base, a_pitch, uint32_t(valid_m) * a_pitch, false);

    uint32_t a_voff[ALoadsPerWave];
    const uint32_t a_r_local = uint32_t(lane) / uint32_t(AColsPerLoad);
    const uint32_t a_c_local = uint32_t(lane) % uint32_t(AColsPerLoad);
    uint32_t a_kbyte[ALoadsPerWave];
    #pragma unroll
    for(int i = 0; i < ALoadsPerWave; ++i)
    {
        const int row = (n_wave * ALoadsPerWave + i) * ARowsPerLoad + int(a_r_local);
        const uint32_t c_swiz = a_c_local ^ uint32_t(row & 7);
        a_kbyte[i] = c_swiz * 16u;
        const uint32_t v = uint32_t(row) * a_pitch + c_swiz * 16u;
        a_voff[i] = row < valid_m ? v : (v | kBufferOutOfBounds);
    }

    const uint32_t b_pitch = uint32_t(arg.stride_Bs[0]);
    const auto* b_base = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const uint32_t b_size = uint32_t(n) * b_pitch;
    uint32_t b_stride = 0x3fffu;
    {
        uint32_t lb = b_pitch & (~b_pitch + 1u);
        while(lb > 8192u) lb >>= 1;
        if(lb >= kBufferSwizzleGranuleBytes) b_stride = lb;
    }
    const buffer_rsrc_t b_rsrc = wasp_make_buffer_rsrc(b_base, b_stride, b_size);

    const uint32_t b_r_local = uint32_t(lane) / uint32_t(BColsPerLoad);
    const uint32_t b_c_local = uint32_t(lane) % uint32_t(BColsPerLoad);
    const uint32_t b_kbyte = b_c_local * 16u;
    uint32_t b_voff_0[ChunksPerN16];
    const int b_row_base_0 = nb + n_wave * N16Tiles * 16 + int(b_r_local);
    #pragma unroll
    for(int g = 0; g < ChunksPerN16; ++g)
        b_voff_0[g] = uint32_t(b_row_base_0 + g * BRowsPerLoad) * b_pitch + b_kbyte;
    const uint32_t b_nt_stride = __builtin_amdgcn_readfirstlane(uint32_t(16) * b_pitch);

    const int num_stages = AllowPackedTail ? (k + BK - 1) / BK : k / BK;
    const int tail_bytes = AllowPackedTail && (k % BK != 0) ? (k % BK) / 2 : 0;
    const int tail_stage = tail_bytes > 0 ? num_stages - 1 : -1;
    const int loop_iters = KParts == 1 ? num_stages : (num_stages + KParts - 1) / KParts;
    if(loop_iters == 0)
        return;

    const uint32_t lds_team_base = uint32_t(reinterpret_cast<uintptr_t>(smem)) + uint32_t(k_part * TeamLdsBytes);
    const uint32_t lds_xpose_base = lds_team_base + uint32_t(BOverlapMode == 5 ? 0 : (AliasA1 ? StageBytesA : TeamABytes));
    const uint32_t lds_xpose_warp = lds_xpose_base + uint32_t((HalfXpose ? (n_wave % XposeSlots) : n_wave) * XposeWarpBytes);

    const uint32_t b_xpose_w0 = lds_xpose_warp + b_r_local * uint32_t(PackedBK) + (b_c_local ^ (b_r_local & 7u)) * 16u;
    const uint32_t b_cons_row = lane & 15u;
    const uint32_t b_cons_sw = b_cons_row & 7u;
    const uint32_t b_cons_kgroup = lane >> 4;
    const uint32_t b_xpose_rbase = lds_xpose_warp + b_cons_row * uint32_t(PackedBK);

    const uint32_t a_read_row = lane & 15u;
    const uint32_t a_read_colg = lane >> 4;
    const uint32_t a_read_sw = a_read_row & 7u;
    uint32_t a_read_base[SubK128][2];
    #pragma unroll
    for(int s128 = 0; s128 < SubK128; ++s128)
    {
        const uint32_t c0 = uint32_t(s128 * 8) + a_read_colg * 2u;
        const uint32_t c1 = c0 + 1u;
        a_read_base[s128][0] = lds_team_base + a_read_row * uint32_t(SubK) + (c0 ^ a_read_sw) * 16u;
        a_read_base[s128][1] = lds_team_base + a_read_row * uint32_t(SubK) + (c1 ^ a_read_sw) * 16u;
    }

    const auto issue_a_sub = [&](int k_sub_offset, int a_slot) {
        if(ALoadsTotal < WavesN && n_wave >= ALoadsTotal)
            return;
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(k_sub_offset));
        const uint32_t m0_base = __builtin_amdgcn_readfirstlane(
            lds_team_base + uint32_t(a_slot * StageBytesA + n_wave * ALoadsPerWave * 1024));
        const bool is_tail_k = AllowPackedTail && (k_sub_offset + SubK > k);
        const int rem = k - k_sub_offset;
        #pragma unroll
        for(int i = 0; i < ALoadsPerWave; ++i)
        {
            const bool oob = is_tail_k && (int(a_kbyte[i]) >= rem);
            const uint32_t vo = !oob ? a_voff[i] : kBufferOutOfBounds;
            const uint32_t m0 = __builtin_amdgcn_readfirstlane(m0_base + uint32_t(i * 1024));
            asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, %3 offen lds\n"
                         ::"s"(m0), "v"(vo), "s"(a_rsrc), "s"(soff) : "memory");
        }
    };

    const auto issue_a_sub_vgpr = [&](int k_sub_offset, dword4_t (&dst)[ALoadsPerWave]) {
        if(ALoadsTotal < WavesN && n_wave >= ALoadsTotal)
            return;
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(k_sub_offset));
        const bool is_tail_k = AllowPackedTail && (k_sub_offset + SubK > k);
        const int rem = k - k_sub_offset;
        #pragma unroll
        for(int i = 0; i < ALoadsPerWave; ++i)
        {
            const bool oob = is_tail_k && (int(a_kbyte[i]) >= rem);
            const uint32_t vo = !oob ? a_voff[i] : kBufferOutOfBounds;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                         : "=&v"(dst[i]) : "v"(vo), "s"(a_rsrc), "s"(soff) : "memory");
        }
    };

    const auto write_a_vgpr_to_lds = [&](const dword4_t (&src)[ALoadsPerWave], int a_slot) {
        if(ALoadsTotal < WavesN && n_wave >= ALoadsTotal)
            return;
        const uint32_t base = lds_team_base + uint32_t(a_slot * StageBytesA + n_wave * ALoadsPerWave * 1024) + uint32_t(lane) * 16u;
        #pragma unroll
        for(int i = 0; i < ALoadsPerWave; ++i)
        {
            if constexpr(SwizzleABytes)
            {
                // Group even and odd K bytes so the MMAC can consume the two B nibble planes.
                const dword4_t ordered{
                    int32_t(__builtin_amdgcn_perm(src[i][1], src[i][0], 0x06040200u)),
                    int32_t(__builtin_amdgcn_perm(src[i][1], src[i][0], 0x07050301u)),
                    int32_t(__builtin_amdgcn_perm(src[i][3], src[i][2], 0x06040200u)),
                    int32_t(__builtin_amdgcn_perm(src[i][3], src[i][2], 0x07050301u))};
                asm volatile("ds_write_b128 %0, %1\n"
                             :: "v"(base + uint32_t(i * 1024)), "v"(ordered) : "memory");
            }
            else
                asm volatile("ds_write_b128 %0, %1\n"
                             :: "v"(base + uint32_t(i * 1024)), "v"(src[i]) : "memory");
        }
    };

    const auto issue_b_stage = [&](int stage_idx, dword4_t (&b_dst)[N16Tiles][ChunksPerN16]) {
        const bool valid_stage = KParts == 1 || stage_idx < num_stages;
        if(!valid_stage)
        {
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                    b_dst[nt][g] = dword4_t{0, 0, 0, 0};
            return;
        }
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(stage_idx * PackedBK));
        const bool is_tail = AllowPackedTail && tail_bytes > 0 && stage_idx == tail_stage;
        if(is_tail)
        {
            const int kb = int(b_kbyte);
            const bool full16 = (kb + 16 <= tail_bytes);
            const bool half8 = !full16 && (kb + 8 <= tail_bytes);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                    const uint32_t vo = (full16 && (!MaskNTail || row < n))
                                            ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                            : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(soff) : "memory");
                }
            if((tail_bytes & 8) != 0 && half8)
            {
                frag_a_t tmp[N16Tiles][ChunksPerN16]{};
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                        if(!MaskNTail || row < n)
                        {
                            const uint32_t vo = b_voff_0[g] + uint32_t(nt) * b_nt_stride;
                            asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen\n"
                                         : "=&v"(tmp[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(soff) : "memory");
                        }
                    }
                wasp_wait_vmcnt0();
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        b_dst[nt][g][0] = tmp[nt][g][0];
                        b_dst[nt][g][1] = tmp[nt][g][1];
                    }
            }
            return;
        }
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
            #pragma unroll
            for(int g = 0; g < ChunksPerN16; ++g)
            {
                const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                const uint32_t vo = (!MaskNTail || row < n)
                                        ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                        : kBufferOutOfBounds;
                asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                             : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(soff) : "memory");
            }
    };

    const auto issue_b_chunk_g = [&](int stage_idx, int g, dword4_t (&b_dst)[N16Tiles][ChunksPerN16]) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(stage_idx * PackedBK));
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
            const uint32_t vo = (!MaskNTail || row < n)
                                    ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                    : kBufferOutOfBounds;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                         : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(soff) : "memory");
        }
    };

    const auto xpose_b_one = [&](dword4_t (&b_arr)[N16Tiles][ChunksPerN16]) {
        if constexpr(BatchXpose)
        {
            constexpr uint32_t kNtLds = uint32_t(ChunksPerN16 * 1024);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const uint32_t nt_off = uint32_t(nt) * kNtLds;
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const uint32_t row_w = uint32_t(g * BRowsPerLoad) + b_r_local;
                    const uint32_t waddr = nt_off + ((g == 0) ? b_xpose_w0
                        : (lds_xpose_warp + row_w * uint32_t(PackedBK) + (b_c_local ^ (row_w & 7u)) * 16u));
                    asm volatile("ds_write_b128 %0, %1\n" :: "v"(waddr), "v"(b_arr[nt][g]) : "memory");
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const uint32_t nt_off = uint32_t(nt) * kNtLds;
                #pragma unroll
                for(int ks = 0; ks < K128Steps; ++ks)
                {
                    const uint32_t c_r = uint32_t(ks * 4) + b_cons_kgroup;
                    const uint32_t raddr = nt_off + b_xpose_rbase + (c_r ^ b_cons_sw) * 16u;
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_arr[nt][ks]) : "v"(raddr) : "memory");
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        }
        else
        {
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const uint32_t row_w = uint32_t(g * BRowsPerLoad) + b_r_local;
                    const uint32_t waddr = (g == 0) ? b_xpose_w0
                        : (lds_xpose_warp + row_w * uint32_t(PackedBK) + (b_c_local ^ (row_w & 7u)) * 16u);
                    asm volatile("ds_write_b128 %0, %1\n" :: "v"(waddr), "v"(b_arr[nt][g]) : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                #pragma unroll
                for(int ks = 0; ks < K128Steps; ++ks)
                {
                    const uint32_t c_r = uint32_t(ks * 4) + b_cons_kgroup;
                    const uint32_t raddr = b_xpose_rbase + (c_r ^ b_cons_sw) * 16u;
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_arr[nt][ks]) : "v"(raddr) : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            }
        }
    };
    const auto xpose_b = [&](dword4_t (&b_arr)[N16Tiles][ChunksPerN16], bool active = true) {
        if constexpr(HalfXpose)
        {
            if(active && n_wave < XposeSlots)
                xpose_b_one(b_arr);
            __syncthreads();
            if(active && n_wave >= XposeSlots)
                xpose_b_one(b_arr);
            if constexpr(AliasA1)
                __syncthreads();
        }
        else
        {
            if(active)
                xpose_b_one(b_arr);
            if constexpr(AliasA1 && WavesN > 1)
                __syncthreads();
        }
    };

    const auto compute_sub = [&](int a_slot, int sub, int k_sub_off, const dword4_t (&b_ready)[N16Tiles][K128Steps], frag_c_t (&acc)[MIters][N16Tiles]) {
        if constexpr((XposeOpt & 16) != 0)
            wasp_set_prio<1>();
        const uint32_t a_off = uint32_t(a_slot * StageBytesA);
        if constexpr(SchedMode == 2 && MIters == 2)
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    stage16_t ah[2];
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[0].d4) : "v"(base_h) : "memory");
                    frag_a_t b_frag[2][N16Tiles];
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                        {
                            const uint32_t raw = uint32_t(b_ready[nt][ks][d_idx]);
                            const uint32_t evens = raw & 0xf0f0f0f0u;
                            const uint32_t odds = (raw << 4) & 0xf0f0f0f0u;
                            b_frag[kw][nt] = frag_a_t{
                                int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                                int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                        }
                    }
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[1].d4) : "v"(base_h + uint32_t(16 * SubK)) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(1)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[0][nt] = mmac_i8(ah[0].frag[kw], b_frag[kw][nt], acc[0][nt]);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[1][nt] = mmac_i8(ah[1].frag[kw], b_frag[kw][nt], acc[1][nt]);
                }
            }
        }
        else if constexpr(SchedMode == 2 && MIters >= 4 && (MIters % 2 == 0))
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    stage16_t ah[2][2];
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[0][0].d4) : "v"(base_h) : "memory");
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[0][1].d4) : "v"(base_h + uint32_t(16 * SubK)) : "memory");
                    frag_a_t b_frag[2][N16Tiles];
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                        {
                            const uint32_t raw = uint32_t(b_ready[nt][ks][d_idx]);
                            const uint32_t evens = raw & 0xf0f0f0f0u;
                            const uint32_t odds = (raw << 4) & 0xf0f0f0f0u;
                            if constexpr(SwizzleABytes)
                                b_frag[kw][nt] = frag_a_t{int32_t(evens), int32_t(odds)};
                            else
                                b_frag[kw][nt] = frag_a_t{
                                    int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                                    int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                        }
                    }
                    #pragma unroll
                    for(int pair_idx = 0; pair_idx < MIters / 2; ++pair_idx)
                    {
                        const int c_buf = pair_idx & 1;
                        const int n_buf = c_buf ^ 1;
                        if(pair_idx + 1 < MIters / 2)
                        {
                            const int r2 = (pair_idx + 1) * 2;
                            asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[n_buf][0].d4) : "v"(base_h + uint32_t(r2 * 16 * SubK)) : "memory");
                            asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[n_buf][1].d4) : "v"(base_h + uint32_t((r2 + 1) * 16 * SubK)) : "memory");
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        else
                        {
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        const int r0 = pair_idx * 2;
                        #pragma unroll
                        for(int kw = 0; kw < 2; ++kw)
                        {
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[r0][nt] = mmac_i8(ah[c_buf][0].frag[kw], b_frag[kw][nt], acc[r0][nt]);
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[r0 + 1][nt] = mmac_i8(ah[c_buf][1].frag[kw], b_frag[kw][nt], acc[r0 + 1][nt]);
                        }
                    }
                }
            }
        }
        else         if constexpr(SchedMode == 1)
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    stage16_t ah[MIters];
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                        asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[m].d4) : "v"(base_h + uint32_t(m * 16 * SubK)) : "memory");
                    frag_a_t b_frag[2][N16Tiles];
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                        {
                            const uint32_t raw = uint32_t(b_ready[nt][ks][d_idx]);
                            const uint32_t evens = raw & 0xf0f0f0f0u;
                            const uint32_t odds = (raw << 4) & 0xf0f0f0f0u;
                            b_frag[kw][nt] = frag_a_t{
                                int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                                int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                        #pragma unroll
                        for(int m = 0; m < MIters; ++m)
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[m][nt] = mmac_i8(ah[m].frag[kw], b_frag[kw][nt], acc[m][nt]);
                }
            }
        }
        else
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    stage16_t ah[MIters];
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                        asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[m].d4) : "v"(base_h + uint32_t(m * 16 * SubK)) : "memory");
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        frag_a_t b_frag[N16Tiles];
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                        {
                            const uint32_t raw = uint32_t(b_ready[nt][ks][d_idx]);
                            const uint32_t evens = raw & 0xf0f0f0f0u;
                            const uint32_t odds = (raw << 4) & 0xf0f0f0f0u;
                            b_frag[nt] = frag_a_t{
                                int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                                int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                        }
                        #pragma unroll
                        for(int m = 0; m < MIters; ++m)
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[m][nt] = mmac_i8(ah[m].frag[kw], b_frag[nt], acc[m][nt]);
                    }
                }
            }
        }
        if constexpr((XposeOpt & 16) != 0)
            wasp_set_prio<0>();
    };

    frag_c_t acc[MIters][N16Tiles]{};
    if constexpr(BOverlapMode == 3)
    {
        (void)issue_b_stage;
        // Overlaps next B chunks into dead b_buf[*][0..3] slots after preloading A[1..3].
        dword4_t b_buf[N16Tiles][ChunksPerN16];
        dword4_t a_vgpr[2][ALoadsPerWave];

        issue_b_stage(k_part, b_buf);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf);

        for(int iter = 0; iter < loop_iters; ++iter)
        {
            const int stage_idx = k_part + iter * KParts;
            const int next_stage = stage_idx + KParts;
            const bool has_next = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp = KParts == 1 || stage_idx < num_stages;

            const int k0 = stage_idx * BK;
            const int k1 = k0 + 128;
            const int k2 = k0 + 256;
            const int k3 = k0 + 384;
            const bool v0 = do_comp && (!AllowPackedTail || k0 < k);
            const bool v1 = do_comp && (!AllowPackedTail || k1 < k);
            const bool v2 = do_comp && (!AllowPackedTail || k2 < k);
            const bool v3 = do_comp && (!AllowPackedTail || k3 < k);

            if(v1) issue_a_sub(k1, 1);
            if(v2) issue_a_sub_vgpr(k2, a_vgpr[0]);
            if(v3) issue_a_sub_vgpr(k3, a_vgpr[1]);
            if(v0) compute_sub(0, 0, k0, b_buf, acc);
            if(v1 || v2 || v3)
            {
                wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
            }

            if(next_valid) issue_b_chunk_g(next_stage, 0, b_buf);
            if(v2) write_a_vgpr_to_lds(a_vgpr[0], 0);
            if(v1) compute_sub(1, 1, k1, b_buf, acc);
            if(next_valid) issue_b_chunk_g(next_stage, 1, b_buf);
            if(v2)
            {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                if constexpr(WavesN > 1)
                    __syncthreads();
            }

            if(v3) write_a_vgpr_to_lds(a_vgpr[1], 1);
            if(v2) compute_sub(0, 2, k2, b_buf, acc);
            if(next_valid) issue_b_chunk_g(next_stage, 2, b_buf);
            if(v3)
            {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                if constexpr(WavesN > 1)
                    __syncthreads();
            }

            if(next_valid) issue_a_sub(next_stage * BK, 0);
            if(v3) compute_sub(1, 3, k3, b_buf, acc);
            if(next_valid) issue_b_chunk_g(next_stage, 3, b_buf);
            if(has_next)
            {
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                if(next_valid)
                    xpose_b(b_buf);
            }
        }
    }
    else if constexpr(BOverlapMode == 2)
    {
        (void)issue_b_chunk_g;
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_vgpr[KSub - 1][ALoadsPerWave];

        issue_b_stage(k_part, b_buf[0]);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf[0]);

        const auto run_stage = [&](int b_slot, int iter) {
            const int stage_idx = k_part + iter * KParts;
            const int next_stage = stage_idx + KParts;
            const bool has_next = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp = KParts == 1 || stage_idx < num_stages;
            dword4_t (&b_cur)[N16Tiles][ChunksPerN16] = b_slot == 0 ? b_buf[0] : b_buf[1];
            dword4_t (&b_nxt)[N16Tiles][ChunksPerN16] = b_slot == 0 ? b_buf[1] : b_buf[0];

            if(do_comp)
            {
                #pragma unroll
                for(int s = 1; s < KSub; ++s)
                {
                    const int ks_off = stage_idx * BK + s * SubK;
                    if(!AllowPackedTail || ks_off < k)
                        issue_a_sub_vgpr(ks_off, a_vgpr[s - 1]);
                }
                wasp_wait_vmcnt0();
            }
            if(next_valid)
                issue_b_stage(next_stage, b_nxt);

            #pragma unroll
            for(int s = 0; s < KSub; ++s)
            {
                const int cur_a = s & 1;
                const int nxt_a = cur_a ^ 1;
                const int k_off = stage_idx * BK + s * SubK;
                const bool v_cur = do_comp && (!AllowPackedTail || k_off < k);
                if(s + 1 < KSub)
                {
                    const int nk_off = stage_idx * BK + (s + 1) * SubK;
                    if(do_comp && (!AllowPackedTail || nk_off < k))
                        write_a_vgpr_to_lds(a_vgpr[s], nxt_a);
                }
                if(v_cur)
                    compute_sub(cur_a, s, k_off, b_cur, acc);
                if(s + 1 < KSub)
                {
                    const int nk_off = stage_idx * BK + (s + 1) * SubK;
                    if(do_comp && (!AllowPackedTail || nk_off < k))
                        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    if constexpr(WavesN > 1)
                        __syncthreads();
                }
            }

            if(has_next)
            {
                if(next_valid)
                    issue_a_sub(next_stage * BK, 0);
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                if(next_valid)
                    xpose_b(b_nxt);
            }
        };

        int iter = 0;
        for(; iter + 1 < loop_iters; iter += 2)
        {
            run_stage(0, iter);
            run_stage(1, iter + 1);
        }
        if(iter < loop_iters)
            run_stage(0, iter);
    }
    else if constexpr(BOverlapMode == 4)
    {
        (void)issue_a_sub_vgpr;
        (void)write_a_vgpr_to_lds;
        (void)issue_b_chunk_g;
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_vgpr[KSub > 2 ? (KSub - 2) : 1][ALoadsPerWave];

        issue_b_stage(k_part, b_buf[0]);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf[0]);

        const auto run_stage = [&](int b_slot, int iter) {
            const int stage_idx = k_part + iter * KParts;
            const int next_stage = stage_idx + KParts;
            const bool has_next = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp = KParts == 1 || stage_idx < num_stages;
            dword4_t (&b_cur)[N16Tiles][ChunksPerN16] = b_slot == 0 ? b_buf[0] : b_buf[1];
            dword4_t (&b_nxt)[N16Tiles][ChunksPerN16] = b_slot == 0 ? b_buf[1] : b_buf[0];

            if(do_comp)
            {
                const int k1_off = stage_idx * BK + SubK;
                if(!AllowPackedTail || k1_off < k)
                    issue_a_sub(k1_off, 1);
                if constexpr(KSub > 2)
                {
                    #pragma unroll
                    for(int s = 2; s < KSub; ++s)
                    {
                        const int ks_off = stage_idx * BK + s * SubK;
                        if(!AllowPackedTail || ks_off < k)
                            issue_a_sub_vgpr(ks_off, a_vgpr[s - 2]);
                    }
                }
                const int k0_off = stage_idx * BK;
                if(!AllowPackedTail || k0_off < k)
                    compute_sub(0, 0, k0_off, b_cur, acc);
                wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
            }
            else if constexpr(WavesN > 1)
            {
                __syncthreads();
            }

            if(next_valid)
                issue_b_stage(next_stage, b_nxt);

            #pragma unroll
            for(int s = 1; s < KSub; ++s)
            {
                const int cur_a = s & 1;
                const int nxt_a = cur_a ^ 1;
                const int k_off = stage_idx * BK + s * SubK;
                const bool v_cur = do_comp && (!AllowPackedTail || k_off < k);
                if constexpr(KSub > 2)
                {
                    if(s + 1 < KSub)
                    {
                        const int nk_off = stage_idx * BK + (s + 1) * SubK;
                        if(do_comp && (!AllowPackedTail || nk_off < k))
                            write_a_vgpr_to_lds(a_vgpr[s - 1], nxt_a);
                    }
                }
                if(s + 1 == KSub && next_valid)
                    issue_a_sub(next_stage * BK, 0);
                if(v_cur)
                    compute_sub(cur_a, s, k_off, b_cur, acc);
                if constexpr(KSub > 2)
                {
                    if(s + 1 < KSub)
                    {
                        const int nk_off = stage_idx * BK + (s + 1) * SubK;
                        if(do_comp && (!AllowPackedTail || nk_off < k))
                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                        if constexpr(WavesN > 1)
                            __syncthreads();
                    }
                }
            }

            if(has_next)
            {
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                xpose_b(b_nxt, next_valid);
            }
        };

        int iter = 0;
        for(; iter + 1 < loop_iters; iter += 2)
        {
            run_stage(0, iter);
            run_stage(1, iter + 1);
        }
        if(iter < loop_iters)
            run_stage(0, iter);
    }
    else if constexpr(BOverlapMode == 5)
    {
        (void)issue_a_sub;
        dword4_t packed[N16Tiles][ChunksPerN16];
        dword4_t next_a[ALoadsPerWave];
        issue_b_stage(0, packed);
        issue_a_sub_vgpr(0, next_a);
        for(int stage = 0; stage < loop_iters; ++stage)
        {
            wasp_wait_vmcnt0();
            __syncthreads();
            // The transpose releases the shared LDS slot before A is stored.
            xpose_b(packed);
            const bool has_next = stage + 1 < loop_iters;
            #pragma unroll
            for(int sub = 0; sub < KSub; ++sub)
            {
                const int offset = stage * BK + sub * SubK;
                write_a_vgpr_to_lds(next_a, 0);
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                __syncthreads();
                if(sub + 1 < KSub || has_next)
                    issue_a_sub_vgpr(offset + SubK, next_a);
                compute_sub(0, sub, offset, packed, acc);
                // Later substeps no longer read this chunk's registers.
                const bool prefetch_b = has_next && sub < EarlyBChunks;
                if(prefetch_b)
                    issue_b_chunk_g(stage + 1, sub, packed);
                if(sub + 1 < KSub)
                {
                    if(prefetch_b)
                    {
                        // The A load was issued before these N16Tiles B loads.
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(N16Tiles) : "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    else
                        wasp_wait_vmcnt0();
                    // All readers must finish before the single slot is reused.
                    __syncthreads();
                }
                else if(has_next)
                {
                    if constexpr(EarlyBChunks == 0)
                        issue_b_stage(stage + 1, packed);
                    else
                    {
                        #pragma unroll
                        for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                            issue_b_chunk_g(stage + 1, g, packed);
                    }
                }
            }
        }
    }
    else if constexpr(BOverlapMode == 1)
    {
        (void)issue_a_sub_vgpr;
        (void)write_a_vgpr_to_lds;
        // Start part of the next packed B tile before the penultimate
        // compute step. A still arrives directly in LDS.
        static_assert(EarlyBChunks == 0 || (KParts == 1 && EarlyBChunks < ChunksPerN16 &&
                                            !AllowPackedTail && !MaskNTail));
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        issue_b_stage(k_part, b_buf[0]);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf[0]);

        const auto run_stage = [&](int b_slot, int iter) {
            const int stage_idx = k_part + iter * KParts;
            const int next_stage = stage_idx + KParts;
            const bool has_next = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp = KParts == 1 || stage_idx < num_stages;
            dword4_t (&b_cur)[N16Tiles][ChunksPerN16] = b_slot == 0 ? b_buf[0] : b_buf[1];
            dword4_t (&b_nxt)[N16Tiles][ChunksPerN16] = b_slot == 0 ? b_buf[1] : b_buf[0];

            #pragma unroll
            for(int sub = 0; sub < KSub; ++sub)
            {
                const int cur_a = sub & 1;
                const int nxt_a = cur_a ^ 1;
                const int k_off = stage_idx * BK + sub * SubK;
                const bool sub_valid = do_comp && (!AllowPackedTail || k_off < k);
                if(sub + 1 < KSub)
                {
                    const int nk_off = k_off + SubK;
                    if(do_comp && (!AllowPackedTail || nk_off < k))
                        issue_a_sub(nk_off, nxt_a);
                    if(EarlyBChunks > 0 && sub == KSub - 2 && next_valid)
                    {
                        #pragma unroll
                        for(int g = 0; g < EarlyBChunks; ++g)
                            issue_b_chunk_g(next_stage, g, b_nxt);
                    }
                }
                else if(next_valid)
                {
                    if constexpr(EarlyBChunks > 0)
                    {
                        #pragma unroll
                        for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                            issue_b_chunk_g(next_stage, g, b_nxt);
                    }
                    else
                        issue_b_stage(next_stage, b_nxt);
                    issue_a_sub(next_stage * BK, 0);
                }

                if(sub_valid)
                    compute_sub(cur_a, sub, k_off, b_cur, acc);

                if(sub + 1 < KSub)
                {
                    // The newer B loads may remain outstanding while
                    // the block synchronizes on the preceding A transfer.
                    if(EarlyBChunks > 0 && sub == KSub - 2 && next_valid)
                        asm volatile("s_waitcnt vmcnt(%0)\n" :: "n"(EarlyBChunks * N16Tiles) : "memory");
                    else
                        wasp_wait_vmcnt0();
                    if constexpr(WavesN > 1)
                        __syncthreads();
                }
            }
            if(has_next)
            {
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                xpose_b(b_nxt, next_valid);
            }
        };

        int iter = 0;
        for(; iter + 1 < loop_iters; iter += 2)
        {
            run_stage(0, iter);
            run_stage(1, iter + 1);
        }
        if(iter < loop_iters)
            run_stage(0, iter);
    }
    else
    {
        (void)issue_a_sub_vgpr;
        (void)write_a_vgpr_to_lds;
        (void)issue_b_chunk_g;
        dword4_t b_buf[N16Tiles][ChunksPerN16];
        for(int iter = 0; iter < loop_iters; ++iter)
        {
            const int stage_idx = k_part + iter * KParts;
            const bool do_comp = KParts == 1 || stage_idx < num_stages;
            issue_b_stage(stage_idx, b_buf);
            if(do_comp)
                issue_a_sub(stage_idx * BK, 0);
            wasp_wait_vmcnt0();
            if constexpr(WavesN > 1)
                __syncthreads();
            if constexpr(HalfXpose || AliasA1)
                xpose_b(b_buf, do_comp);
            if(do_comp)
            {
                if constexpr(!(HalfXpose || AliasA1))
                    xpose_b(b_buf);
                #pragma unroll
                for(int sub = 0; sub < KSub; ++sub)
                {
                    const int cur_a = sub & 1;
                    const int nxt_a = cur_a ^ 1;
                    const int k_off = stage_idx * BK + sub * SubK;
                    const bool sub_valid = !AllowPackedTail || k_off < k;
                    if(sub + 1 < KSub)
                    {
                        const int nk_off = k_off + SubK;
                        if(!AllowPackedTail || nk_off < k)
                            issue_a_sub(nk_off, nxt_a);
                    }
                    if(sub_valid)
                        compute_sub(cur_a, sub, k_off, b_buf, acc);
                    if(sub + 1 < KSub)
                    {
                        wasp_wait_vmcnt0();
                        if constexpr(WavesN > 1)
                            __syncthreads();
                    }
                }
            }
            else if constexpr(WavesN > 1)
            {
                #pragma unroll
                for(int sub = 0; sub + 1 < KSub; ++sub)
                    __syncthreads();
            }
        }
    }

    if constexpr(KParts > 1)
    {
        __syncthreads();
        auto* red_base = reinterpret_cast<int32_t*>(smem);
        constexpr int Slice = MIters * N16Tiles * WavesN * WaveSize * 4;
        if(k_part > 0)
        {
            auto* dst = red_base + (k_part - 1) * Slice + (n_wave * WaveSize + lane) * 4;
            #pragma unroll
            for(int i = 0; i < MIters; ++i)
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                {
                    const int idx = (i * N16Tiles + nt) * WavesN * WaveSize * 4;
                    dst[idx + 0] = acc[i][nt][0];
                    dst[idx + 1] = acc[i][nt][1];
                    dst[idx + 2] = acc[i][nt][2];
                    dst[idx + 3] = acc[i][nt][3];
                }
        }
        __syncthreads();
        if(k_part > 0)
            return;
        #pragma unroll
        for(int kp = 1; kp < KParts; ++kp)
        {
            const auto* src = red_base + (kp - 1) * Slice + (n_wave * WaveSize + lane) * 4;
            #pragma unroll
            for(int i = 0; i < MIters; ++i)
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                {
                    const int idx = (i * N16Tiles + nt) * WavesN * WaveSize * 4;
                    acc[i][nt][0] += src[idx + 0];
                    acc[i][nt][1] += src[idx + 1];
                    acc[i][nt][2] += src[idx + 2];
                    acc[i][nt][3] += src[idx + 3];
                }
        }
    }
    else
    {
        if(k_part > 0)
            return;
    }

    C* const c_base = static_cast<C*>(arg.e_ptr);
    const int64_t stride_e = arg.stride_E;
    const auto& scale = scales[blockIdx.z];
    float sb[N16Tiles][4]{};
    const bool vec_sb = scale.b && scale.b_stride == 1 &&
                        (reinterpret_cast<uintptr_t>(scale.b) & 15u) == 0;
    #pragma unroll
    for(int nt = 0; nt < N16Tiles; ++nt)
    {
        const int col_base = nb + (n_wave * N16Tiles + nt) * 16 + int(lane / 16) * 4;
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
        const int row = mb + i * 16 + int(lane & 15);
        const bool valid_row = !MaskRows || row < arg.M;
        sa[i] = (valid_row && scale.a) ? scale.a[int64_t(row) * scale.a_stride] : 1.0f;
    }
    #pragma unroll
    for(int i = 0; i < MIters; ++i)
    {
        const int row = mb + i * 16 + int(lane & 15);
        const bool valid_row = !MaskRows || row < arg.M;
        C* const row_ptr = c_base + int64_t(valid_row ? row : 0) * stride_e;
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            const int col_base = nb + (n_wave * N16Tiles + nt) * 16 + int(lane / 16) * 4;
            auto v = acc[i][nt];
            int r0 = v[0], r1 = v[1], r2 = v[2], r3 = v[3];
            ck_tile::transpose_mmac_4x4(int(lane), int(lane / 16), r0, r1, r2, r3);
            if(!valid_row)
                continue;
            if(MaskNTail && col_base >= n)
                continue;
            store_w4a8_mmac_packed<C, true, true>(
                row_ptr + col_base, r0, r1, r2, r3, sa[i], sb[nt]);
        }
    }
}

template <typename C, int BM, int WavesN, int KParts, int N16Tiles, int BK, int SubK,
          bool MaskRows, bool AllowPackedTail, bool MaskNTail, int BOverlapMode, int XposeOpt = 0,
          int SchedMode = 0, int EarlyBChunks = 0, bool SwizzleABytes = false>
void launch_w4a8_wideb_xpose(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                             hipStream_t stream)
{
    constexpr int BN = WavesN * 16 * N16Tiles;
    const dim3 grid((n - 1) / BN + 1, (m - 1) / BM + 1, groups);
    if constexpr(BM == 64 && WavesN == 4 && KParts == 1 && N16Tiles == 2 &&
                 BK == 512 && SubK == 128 && !MaskRows && !AllowPackedTail && !MaskNTail &&
                 BOverlapMode == 1 && XposeOpt == 19 && SchedMode == 2 &&
                 std::is_same_v<C, ck_tile::bf16_t>)
    {
        if(k == 2048 && (n == 6144 || n == 7168))
        {
            if((n == 6144 && groups == 8) ||
               (n == 7168 && (groups == 8 || groups == 12 || groups == 16 || groups == 24)))
            {
                grouped_w4a8_nt_wideb_xpose<C, BM, WavesN, KParts, N16Tiles, BK, SubK,
                                            MaskRows, AllowPackedTail, MaskNTail, 5, XposeOpt,
                                            SchedMode>
                    <<<grid, WavesN * KParts * WaveSize, 0, stream>>>(args, scales, n, k);
                return;
            }
            grouped_w4a8_nt_wideb_xpose<C, BM, WavesN, KParts, N16Tiles, BK, SubK,
                                        MaskRows, AllowPackedTail, MaskNTail, BOverlapMode,
                                        XposeOpt, SchedMode, 2>
                <<<grid, WavesN * KParts * WaveSize, 0, stream>>>(args, scales, n, k);
            return;
        }
    }
    grouped_w4a8_nt_wideb_xpose<C, BM, WavesN, KParts, N16Tiles, BK, SubK,
                                MaskRows, AllowPackedTail, MaskNTail, BOverlapMode, XposeOpt,
                                SchedMode, EarlyBChunks, SwizzleABytes>
        <<<grid, WavesN * KParts * WaveSize, 0, stream>>>(args, scales, n, k);
}


// Barrier-free double-buffered K-partitioned wide-B kernel for small-M decode:
// each wave owns its BN = 16 * N16Tiles stripe and an independent K-slice,
// transposing B in a wave-private LDS slot without intra-loop barriers while
// keeping A fragments directly in registers.
template <typename C, int BM, int KParts, int N16Tiles, int BK,
          bool MaskRows, bool AllowPackedTail, bool MaskNTail>
__global__ __launch_bounds__(KParts * WaveSize)
void grouped_w4a8_nt_wave_kparts(const Args* args, const Scales* scales, int n, int k)
{
    using namespace ck_tile::grouped_int8_nt_wasp_core_detail;
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.M <= 0 || arg.N != n || arg.K != k)
        return;

    constexpr int BN = 16 * N16Tiles;
    constexpr int MIters = BM / 16;
    constexpr int K128Steps = BK / 128;
    constexpr int PackedBK = BK / 2;
    constexpr int BColsPerLoad = PackedBK / 16;
    constexpr int BRowsPerLoad = 64 / BColsPerLoad;
    constexpr int ChunksPerN16 = K128Steps;

    static_assert(BM == 16 || BM == 32);
    static_assert(BK == 128 || BK == 256);
    static_assert(BColsPerLoad * BRowsPerLoad == 64);

    const int mb = int(blockIdx.y) * BM;
    const int nb = int(blockIdx.x) * BN;
    if(mb >= arg.M || nb >= n)
        return;

    const auto a_alignment = reinterpret_cast<uintptr_t>(arg.as_ptr[0]) | uint32_t(arg.stride_As[0]);
    const auto b_alignment = reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) | uint32_t(arg.stride_Bs[0]);
    const auto c_alignment = reinterpret_cast<uintptr_t>(arg.e_ptr) | (uint64_t{uint32_t(arg.stride_E)} * 2);
    if((a_alignment & 15u) != 0 || (b_alignment & 7u) != 0 || (c_alignment & 7u) != 0 ||
       (!MaskRows && arg.M % BM != 0) || (!MaskNTail && n % BN != 0) ||
       (!AllowPackedTail && k % BK != 0) || (AllowPackedTail && k % 16 != 0))
    {
        constexpr int FallbackM = Mmac::kM;
        constexpr int FallbackN = 2 * Mmac::kN;
        const int tiles_m = (ck_tile::min(BM, arg.M - mb) - 1) / FallbackM + 1;
        const int tiles_n = (ck_tile::min(BN, n - nb) - 1) / FallbackN + 1;
        const int lane = threadIdx.x & 63;
        const auto& scale = scales[blockIdx.z];
        for(int t = threadIdx.x / 64; t < tiles_m * tiles_n; t += KParts)
            compute_w4a8_tile<C, 1, 2, false, true>(
                arg, scale, mb + (t / tiles_n) * FallbackM, nb + (t % tiles_n) * FallbackN, lane);
        return;
    }

    constexpr int XposeWarpBytes = ChunksPerN16 * 1024;
    constexpr int ReduceInts = KParts > 1 ? (KParts - 1) * MIters * N16Tiles * WaveSize * 4 : 1;
    constexpr int TotalLdsBytes = (KParts * XposeWarpBytes) > (ReduceInts * 4)
                                      ? (KParts * XposeWarpBytes)
                                      : (ReduceInts * 4);
    __shared__ __align__(16) int8_t smem[TotalLdsBytes];

    const int tid = threadIdx.x;
    const int k_part = KParts == 1 ? 0 : __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;

    const int valid_m = MaskRows ? ck_tile::min(BM, arg.M - mb) : BM;
    const uint32_t a_pitch = uint32_t(arg.stride_As[0]);
    const auto* a_base = static_cast<const int8_t*>(arg.as_ptr[0]) + int64_t(mb) * a_pitch;
    const buffer_rsrc_t a_rsrc = wasp_make_buffer_rsrc(a_base, a_pitch, uint32_t(valid_m) * a_pitch, false);

    const uint32_t a_row_local = lane & 15u;
    const uint32_t a_kgroup_byte = (lane >> 4) * 32u;
    uint32_t a_voff[MIters];
    #pragma unroll
    for(int m = 0; m < MIters; ++m)
    {
        const int row = m * 16 + int(a_row_local);
        const uint32_t v = uint32_t(row) * a_pitch + a_kgroup_byte;
        a_voff[m] = (!MaskRows || row < valid_m) ? v : (v | kBufferOutOfBounds);
    }

    const uint32_t b_pitch = uint32_t(arg.stride_Bs[0]);
    const auto* b_base = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const uint32_t b_size = uint32_t(n) * b_pitch;
    uint32_t b_stride = 0x3fffu;
    {
        uint32_t lb = b_pitch & (~b_pitch + 1u);
        while(lb > 8192u) lb >>= 1;
        if(lb >= kBufferSwizzleGranuleBytes) b_stride = lb;
    }
    const buffer_rsrc_t b_rsrc = wasp_make_buffer_rsrc(b_base, b_stride, b_size);

    const uint32_t b_r_local = uint32_t(lane) / uint32_t(BColsPerLoad);
    const uint32_t b_c_local = uint32_t(lane) % uint32_t(BColsPerLoad);
    const uint32_t b_kbyte = b_c_local * 16u;
    const int b_row_base_0 = nb + int(b_r_local);
    const uint32_t b_nt_stride = 16u * b_pitch;
    uint32_t b_voff_0[ChunksPerN16];
    #pragma unroll
    for(int g = 0; g < ChunksPerN16; ++g)
        b_voff_0[g] = uint32_t(b_row_base_0 + g * BRowsPerLoad) * b_pitch + b_kbyte;

    const int num_stages = AllowPackedTail ? ((k - 1) / BK + 1) : (k / BK);
    const int tail_stage = AllowPackedTail ? ((k - 1) / BK) : -1;
    const int tail_bytes = AllowPackedTail ? ((k - tail_stage * BK + 1) / 2) : 0;

    const uint32_t lds_xpose_warp = uint32_t(reinterpret_cast<uintptr_t>(smem)) + uint32_t(k_part * XposeWarpBytes);
    constexpr uint32_t SwizzleMask = uint32_t(BColsPerLoad - 1);
    const uint32_t b_xpose_w0 = lds_xpose_warp + b_r_local * uint32_t(PackedBK) + (b_c_local ^ (b_r_local & SwizzleMask)) * 16u;
    const uint32_t b_cons_row = lane & 15u;
    const uint32_t b_cons_sw = b_cons_row & SwizzleMask;
    const uint32_t b_cons_kgroup = lane >> 4;
    const uint32_t b_xpose_rbase = lds_xpose_warp + b_cons_row * uint32_t(PackedBK);

    const auto issue_stage = [&](int stage_idx, dword4_t (&b_dst)[N16Tiles][ChunksPerN16], dword4_t (&a_dst)[MIters][K128Steps][2]) {
        const uint32_t b_soff = __builtin_amdgcn_readfirstlane(uint32_t(stage_idx * PackedBK));
        const bool is_tail_b = AllowPackedTail && tail_bytes > 0 && stage_idx == tail_stage;
        if(is_tail_b)
        {
            const int kb = int(b_kbyte);
            const bool full16 = (kb + 16 <= tail_bytes);
            const bool half8 = !full16 && (kb + 8 <= tail_bytes);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                    const uint32_t vo = (full16 && (!MaskNTail || row < n))
                                            ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                            : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(b_soff) : "memory");
                }
            if((tail_bytes & 8) != 0 && half8)
            {
                frag_a_t tmp[N16Tiles][ChunksPerN16]{};
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                        if(!MaskNTail || row < n)
                        {
                            const uint32_t vo = b_voff_0[g] + uint32_t(nt) * b_nt_stride;
                            asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen\n"
                                         : "=&v"(tmp[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(b_soff) : "memory");
                        }
                    }
                wasp_wait_vmcnt0();
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        b_dst[nt][g][0] = tmp[nt][g][0];
                        b_dst[nt][g][1] = tmp[nt][g][1];
                    }
            }
        }
        else
        {
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                    const uint32_t vo = (!MaskNTail || row < n)
                                            ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                            : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc), "s"(b_soff) : "memory");
                }
        }
        #pragma unroll
        for(int ks = 0; ks < K128Steps; ++ks)
        {
            const int k_base = stage_idx * BK + ks * 128;
            #pragma unroll
            for(int h = 0; h < 2; ++h)
            {
                const int k_h = k_base + h * 16;
                const bool oob = AllowPackedTail && (k_h + int(a_kgroup_byte) >= k);
                const uint32_t a_soff = __builtin_amdgcn_readfirstlane(uint32_t(k_h));
                #pragma unroll
                for(int m = 0; m < MIters; ++m)
                {
                    const uint32_t vo = !oob ? a_voff[m] : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(a_dst[m][ks][h]) : "v"(vo), "s"(a_rsrc), "s"(a_soff) : "memory");
                }
            }
        }
    };

    const auto xpose_b = [&](dword4_t (&b_arr)[N16Tiles][ChunksPerN16]) {
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            #pragma unroll
            for(int g = 0; g < ChunksPerN16; ++g)
            {
                const uint32_t row_w = uint32_t(g * BRowsPerLoad) + b_r_local;
                const uint32_t waddr = (g == 0) ? b_xpose_w0
                    : (lds_xpose_warp + row_w * uint32_t(PackedBK) + (b_c_local ^ (row_w & SwizzleMask)) * 16u);
                asm volatile("ds_write_b128 %0, %1\n" :: "v"(waddr), "v"(b_arr[nt][g]) : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            #pragma unroll
            for(int ks = 0; ks < K128Steps; ++ks)
            {
                const uint32_t c_r = uint32_t(ks * 4) + b_cons_kgroup;
                const uint32_t raddr = b_xpose_rbase + (c_r ^ b_cons_sw) * 16u;
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_arr[nt][ks]) : "v"(raddr) : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        }
    };

    const auto compute_stage = [&](int stage_idx, const dword4_t (&b_ready)[N16Tiles][ChunksPerN16], const dword4_t (&a_ready)[MIters][K128Steps][2], frag_c_t (&acc)[MIters][N16Tiles]) {
        #pragma unroll
        for(int ks = 0; ks < K128Steps; ++ks)
        {
            if(AllowPackedTail && (stage_idx * BK + ks * 128 >= k))
                continue;
            #pragma unroll
            for(int h = 0; h < 2; ++h)
            {
                #pragma unroll
                for(int kw = 0; kw < 2; ++kw)
                {
                    const int d_idx = h * 2 + kw;
                    frag_a_t b_frag[N16Tiles];
                    #pragma unroll
                    for(int nt = 0; nt < N16Tiles; ++nt)
                    {
                        const uint32_t raw = uint32_t(b_ready[nt][ks][d_idx]);
                        const uint32_t evens = raw & 0xf0f0f0f0u;
                        const uint32_t odds = (raw << 4) & 0xf0f0f0f0u;
                        b_frag[nt] = frag_a_t{
                            int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                            int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                    }
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                    {
                        const frag_a_t af{int32_t(a_ready[m][ks][h][kw * 2]),
                                          int32_t(a_ready[m][ks][h][kw * 2 + 1])};
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[m][nt] = mmac_i8(af, b_frag[nt], acc[m][nt]);
                    }
                }
            }
        }
    };

    frag_c_t acc[MIters][N16Tiles]{};
    if(k_part < num_stages)
    {
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_buf[2][MIters][K128Steps][2];
        issue_stage(k_part, b_buf[0], a_buf[0]);
        const auto run_slot = [&](int slot, int st) {
            auto& bc = (slot == 0) ? b_buf[0] : b_buf[1];
            auto& bn = (slot == 0) ? b_buf[1] : b_buf[0];
            auto& ac = (slot == 0) ? a_buf[0] : a_buf[1];
            auto& an = (slot == 0) ? a_buf[1] : a_buf[0];
            const int nxt = st + KParts;
            wasp_wait_vmcnt0();
            if(nxt < num_stages)
                issue_stage(nxt, bn, an);
            xpose_b(bc);
            compute_stage(st, bc, ac, acc);
        };
        int st = k_part;
        for(; st + KParts < num_stages; st += 2 * KParts)
        {
            run_slot(0, st);
            run_slot(1, st + KParts);
        }
        if(st < num_stages)
            run_slot(0, st);
    }

    if constexpr(KParts > 1)
    {
        __syncthreads();
        auto* red_base = reinterpret_cast<int32_t*>(smem);
        constexpr int Slice = MIters * N16Tiles * WaveSize * 4;
        if(k_part > 0)
        {
            auto* dst = red_base + (k_part - 1) * Slice + lane * 4;
            #pragma unroll
            for(int i = 0; i < MIters; ++i)
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                {
                    const int idx = (i * N16Tiles + nt) * WaveSize * 4;
                    dst[idx + 0] = acc[i][nt][0];
                    dst[idx + 1] = acc[i][nt][1];
                    dst[idx + 2] = acc[i][nt][2];
                    dst[idx + 3] = acc[i][nt][3];
                }
        }
        __syncthreads();
        if(k_part > 0)
            return;
        #pragma unroll
        for(int kp = 1; kp < KParts; ++kp)
        {
            const auto* src = red_base + (kp - 1) * Slice + lane * 4;
            #pragma unroll
            for(int i = 0; i < MIters; ++i)
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                {
                    const int idx = (i * N16Tiles + nt) * WaveSize * 4;
                    acc[i][nt][0] += src[idx + 0];
                    acc[i][nt][1] += src[idx + 1];
                    acc[i][nt][2] += src[idx + 2];
                    acc[i][nt][3] += src[idx + 3];
                }
        }
    }

    C* const c_base = static_cast<C*>(arg.e_ptr);
    const int64_t stride_e = arg.stride_E;
    const auto& scale = scales[blockIdx.z];
    float sb[N16Tiles][4]{};
    const bool vec_sb = scale.b && scale.b_stride == 1 &&
                        (reinterpret_cast<uintptr_t>(scale.b) & 15u) == 0;
    #pragma unroll
    for(int nt = 0; nt < N16Tiles; ++nt)
    {
        const int col_base = nb + nt * 16 + int(lane / 16) * 4;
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
        const int row = mb + i * 16 + int(lane & 15);
        const bool valid_row = !MaskRows || row < arg.M;
        sa[i] = (valid_row && scale.a) ? scale.a[int64_t(row) * scale.a_stride] : 1.0f;
    }
    #pragma unroll
    for(int i = 0; i < MIters; ++i)
    {
        const int row = mb + i * 16 + int(lane & 15);
        const bool valid_row = !MaskRows || row < arg.M;
        C* const row_ptr = c_base + int64_t(valid_row ? row : 0) * stride_e;
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            const int col_base = nb + nt * 16 + int(lane / 16) * 4;
            auto v = acc[i][nt];
            int r0 = v[0], r1 = v[1], r2 = v[2], r3 = v[3];
            ck_tile::transpose_mmac_4x4(int(lane), int(lane / 16), r0, r1, r2, r3);
            if(!valid_row)
                continue;
            if(MaskNTail && col_base >= n)
                continue;
            store_w4a8_mmac_packed<C, true, true>(
                row_ptr + col_base, r0, r1, r2, r3, sa[i], sb[nt]);
        }
    }
}

template <typename C, int BM, int KParts, int N16Tiles, int BK,
          bool MaskRows, bool AllowPackedTail, bool MaskNTail = false>
void launch_w4a8_wave_kparts(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                             hipStream_t stream)
{
    constexpr int BN = 16 * N16Tiles;
    const dim3 grid((n - 1) / BN + 1, (m - 1) / BM + 1, groups);
    grouped_w4a8_nt_wave_kparts<C, BM, KParts, N16Tiles, BK, MaskRows, AllowPackedTail, MaskNTail>
        <<<grid, KParts * WaveSize, 0, stream>>>(args, scales, n, k);
}

template <typename C>
void launch_w4a8_nt(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                    hipStream_t stream)
{
    if(m >= 2048 && m % 256 == 0 && n >= 256 && n % 32 == 0 && k % SharedK == 0)
    {
        using Wide = W4WaspPackedOutput<W4WaspProblem<256, 4, 12, false, 1, true>>;
        if(k == 4096 && n >= 768 && n % 256 == 0)
        {
            // These tiles use 64 KiB of LDS, so at most one lands on each CU.
            // On gfx936 choose a narrower N tile when it substantially reduces
            // the fraction of idle CUs in the last wave of a small grid.
            constexpr int CUs = 80;
            const int64_t row_tiles = int64_t{groups} * (m / 256);
            const int64_t wide_blocks = row_tiles * ((n - 1) / 384 + 1);
            if(wide_blocks < 4 * CUs)
            {
                const int64_t compact_blocks = row_tiles * (n / 256);
                const int64_t wide_rounds = (wide_blocks - 1) / CUs + 1;
                const int64_t compact_rounds = (compact_blocks - 1) / CUs + 1;
                if(8 * compact_blocks * wide_rounds >= 9 * wide_blocks * compact_rounds)
                {
                    using Compact = W4WaspPackedOutput<W4WaspProblem<256, 4, 8, false, 1, true>>;
                    return launch_w4a8_wasp<C, Compact, true>(args, scales, groups, m, n, k, stream);
                }
            }
        }
        if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
        {
            // Pass the K stage count as a constant so the pipeline can fold
            // steady-state and tail checks for these common depths.
            if(k <= 2048 && n % 256 == 0)
            {
                switch(k)
                {
                case 512:
                    return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 512>, true>(
                        args, scales, groups, m, n, k, stream);
                case 768:
                    return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 768>, true>(
                        args, scales, groups, m, n, k, stream);
                case 1024:
                    return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 1024>, true>(
                        args, scales, groups, m, n, k, stream);
                case 1536:
                    return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 1536>, true>(
                        args, scales, groups, m, n, k, stream);
                case 2048:
                    return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 2048>, true>(
                        args, scales, groups, m, n, k, stream);
                }
            }
            if(n >= 768)
            {
                if(k == 2304)
                    return launch_w4a8_wasp<C, W4WaspFixedK<Wide, 2304>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072)
                    return launch_w4a8_wasp<C, W4WaspFixedK<Wide, 3072>, true>(
                        args, scales, groups, m, n, k, stream);
            }
        }
        if(k <= 2048 && n % 256 == 0)
            launch_w4a8_wasp<C, W4WaspShortPrefill, true>(args, scales, groups, m, n, k, stream);
        else if(n >= 768)
            launch_w4a8_wasp<C, Wide, true>(args, scales, groups, m, n, k, stream);
        else
            launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<256, 2, 8, false, 1, true>>, true>(
                args, scales, groups, m, n, k, stream);
        return;
    }
    if(m == 256 && n >= 512 && n % 32 == 0 && k % SharedK == 0)
    {
        if(k == 4096 && n == 3072 && groups == 32)
        {
            using P4_8_SP = W4WaspPackedOutput<
                W4WaspProblem<128, 2, 8, false, 1, true, false, false, false, 0, false, 4>>;
            return launch_w4a8_wasp<C, P4_8_SP, true>(args, scales, groups, m, n, k, stream);
        }
        if(groups <= 4 && n == 3072 && k == 4096)
            return launch_w4a8_wasp<C, W4WaspBatchedAFlex<128, 5, 1, 8, true>, true>(
                args, scales, groups, m, n, k, stream);
        if(k <= 2048)
        {
            if(n >= 7168)
                return launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<256, 4, 12, false, 1, true>>, true>(
                    args, scales, groups, m, n, k, stream);
            const int64_t ctas_sp = 2 * int64_t{groups} * (n / 256);
            if(n % 256 == 0 && ctas_sp != 256 && !(n == 1536 && groups <= 8))
            {
                if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
                {
                    switch(k)
                    {
                    case 512:
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 512>, true>(
                            args, scales, groups, m, n, k, stream);
                    case 768:
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 768>, true>(
                            args, scales, groups, m, n, k, stream);
                    case 1024:
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 1024>, true>(
                            args, scales, groups, m, n, k, stream);
                    case 1536:
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 1536>, true>(
                            args, scales, groups, m, n, k, stream);
                    case 2048:
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 2048>, true>(
                            args, scales, groups, m, n, k, stream);
                    }
                }
                return launch_w4a8_wasp<C, W4WaspShortPrefill, true>(
                    args, scales, groups, m, n, k, stream);
            }
        }
        else if(n >= 768)
        {
            constexpr int CUs = 80;
            const int64_t n_tiles384 = (n - 1) / 384 + 1;
            const int64_t ctas256 = int64_t{groups} * n_tiles384;
            const int64_t rounds256 = (ctas256 - 1) / CUs + 1;
            if(ctas256 * 10 >= 9 * rounds256 * CUs)
                return launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<256, 4, 12, false, 1, true>>, true>(
                    args, scales, groups, m, n, k, stream);
            const int64_t ctas128 = 2 * ctas256;
            const int64_t rounds128 = (ctas128 - 1) / CUs + 1;
            if(ctas128 <= 512 && ctas128 * 20 >= 19 * rounds128 * CUs)
                return launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true>>, true>(
                    args, scales, groups, m, n, k, stream);
        }
    }
    if(k % SharedK == 0 && n >= 128 && n % 32 == 0)
    {
        const int64_t columns = int64_t{groups} * n;
        // Single-stage A shares LDS with the packed B transpose. For BM128
        // all four waves fit in the A slot, so they can transpose concurrently.
        // For smaller BM, half-wave groups keep the footprint at 8 KiB.
        if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
        {
            if(m == 128)
            {
                // Wider N tiles amortize A staging on selected deep-K shapes.
                const bool wide_stage =
                    (n == 4096 && ((k == 6144 && (groups == 8 || groups == 64)) ||
                                   (k == 7168 && (groups == 8 || groups == 24 || groups >= 48)) ||
                                   (k == 4096 && groups == 8))) ||
                    (k == 4096 && ((n == 2048 && groups == 16) ||
                                   (n == 3072 && groups == 12))) ||
                    (n == 6144 && k == 7168 && groups == 12);
                if(wide_stage)
                    return launch_w4a8_wideb_xpose<C, 128, 8, 1, 2, 512, 128, false, false, false, 5, 19, 2, 2, true>(
                        args, scales, groups, m, n, k, stream);

                const bool swizzled_stage =
                    (k == 2048 && ((n == 1536 && groups == 32) || (n == 4096 && groups == 64) ||
                                   (n == 6144 && (groups == 8 || groups == 64)) ||
                                   (n == 7168 && (groups == 12 || groups >= 24)))) ||
                    (k == 3072 && ((n == 3072 && groups == 16) || (n == 7168 && groups == 12))) ||
                    (k == 4096 && ((n == 3072 && (groups == 16 || groups == 24)) ||
                                   (n == 4096 && groups == 64))) ||
                    (n == 4096 && ((k == 6144 && (groups == 16 || groups == 32)) ||
                                   (k == 7168 && (groups == 12 || groups == 16))));
                if(swizzled_stage)
                    return launch_w4a8_wideb_xpose<C, 128, 4, 1, 2, 512, 128, false, false, false, 5, 18, 2, 2, true>(
                        args, scales, groups, m, n, k, stream);

                const bool deep_k =
                    (k == 4096 && ((n == 2048 && groups == 16) ||
                                   (n == 3072 && groups >= 12) || (n == 4096 && groups >= 8))) ||
                    (n == 4096 && ((k == 6144 && groups >= 16) ||
                                   (k == 7168 && groups >= 12)));
                const bool short_grid =
                    (k == 2048 && ((n == 1024 && groups == 64) || (n == 1536 && groups == 32))) ||
                    (k == 3072 && n == 3072 && groups == 16) ||
                    (k == 3584 && n == 6144 && groups == 28);
                if(deep_k || short_grid)
                    return launch_w4a8_wideb_xpose<C, 128, 4, 1, 2, 512, 128, false, false, false, 5, 18, 2>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 64 &&
               ((k == 1024 && n == 4096 && groups >= 64) ||
                (k == 1536 && (n == 3072 || n == 4096) && columns >= 49152) ||
                (k == 2048 && (n == 1536 || n == 4096) && groups == 32)))
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, false, 5, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if(m == 32)
            {
                if((k == 512 && n == 2048 && groups >= 32) ||
                   (k == 1024 && n == 4096 && groups >= 32) ||
                   (k == 2048 && n == 7168 && (groups == 8 || groups == 12)))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 5, 19, 2>(
                        args, scales, groups, m, n, k, stream);
                if(n == 4096 && groups == 16 && (k == 1536 || k == 2048))
                    return launch_w4a8_wideb_xpose<C, 32, 2, 1, 2, 512, 128, false, false, false, 5, 19, 2>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 16 && n == 4096 && k == 1024 && (groups == 16 || groups == 32))
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, false, false, false, 5, 19, 1>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 256 && k == 512 && n == 256 && groups == 64)
        {
            using P4_8_SP = W4WaspPackedOutput<
                W4WaspProblem<128, 2, 8, false, 1, true, false, false, false, 0, false, 4>>;
            return launch_w4a8_wasp<C, P4_8_SP, true>(args, scales, groups, m, n, k, stream);
        }
        if(m == 16 && n % 128 == 0)
        {
            if(k == 1024 && n == 4096 && groups == 32)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 3, 17, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1536 && n == 4096 && groups == 16)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 1, 512, 128, false, false, false, 3, 19, 1>(
                    args, scales, groups, m, n, k, stream);
            if((k == 2048 && ((n == 1024 && groups == 64) ||
                              (n == 4096 && groups == 16) ||
                              (n == 6144 && (groups == 8 || groups == 16)))) ||
               (k == 3072 && n == 3072 && (groups == 8 || groups == 16)) ||
               (k == 4096 && ((n == 2048 && groups == 32) ||
                              (n == 3072 && (groups == 8 || groups == 16)) ||
                              (n == 4096 && groups == 16))))
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 1, 512, 128, false, false, false, 4, 19, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3072 && n == 7168 && groups == 96)
                return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 128, false, false, false, 4, 17, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 6144 && n == 4096 && groups == 16)
                return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, false, false, false, 4, 16, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 2304 && n == 5120 && groups == 12)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, false, true, false, 4, 16, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 4096 && n == 4096 && groups == 8)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, false, false, false, 4, 16, 1>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 32 && n % 128 == 0)
        {
            if(k == 512 && n == 2048 && groups == 32)
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 256, 128, false, false, false, 0, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1536 && n == 3072 && groups == 8)
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 256, 128, false, false, false, 4, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 1024 && n == 4096 && groups == 128) ||
               (k == 2048 && n == 7168 && groups == 8))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 3, 17, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3584 && n == 6144 && (groups == 56 || groups == 224))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 4, 16, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 6144 && n == 4096 && groups == 32)
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 512, 256, false, false, false, 4, 18, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 8192 && n == 4096 && (groups == 64 || groups == 128)))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 4, 18, 2>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 64 && n % 128 == 0)
        {
            using P2_4_B4 =
                W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 1, true, false, false, false, 4, false, 2>>;
            using P4_4_B4 =
                W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 1, true, false, false, false, 4, false, 4>>;
            using P2_8_B4 =
                W4WaspPackedOutput<W4WaspProblem<64, 2, 8, false, 1, true, false, false, false, 4, false, 2>>;
            if(k == 512 && n == 2048 && groups == 64)
                return launch_w4a8_wasp<C, W4WaspFixedK<P2_4_B4, 512>, true>(
                    args, scales, groups, m, n, k, stream);
            if((k == 512 && n == 2048 && groups == 32) ||
               (k == 1024 && n == 4096 && groups == 32))
                return launch_w4a8_wasp<C, P4_4_B4, true>(args, scales, groups, m, n, k, stream);
            if(k == 768 && n == 2048 && groups == 32)
                return launch_w4a8_wasp<C, W4WaspFixedK<P4_4_B4, 768>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1024 && n == 4096 && groups == 128)
                return launch_w4a8_wasp<C, W4WaspFixedK<P2_4_B4, 1024>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1024 && n == 4096 && groups == 64)
                return launch_w4a8_wasp<C, P2_4_B4, true>(args, scales, groups, m, n, k, stream);
            if(k == 1536 && n == 3072 && groups == 16)
                return launch_w4a8_wasp<C, W4WaspFixedK<P2_4_B4, 1536>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1536 && n == 4096 && groups == 12)
                return launch_w4a8_wasp<C, W4WaspFixedK<P2_4_B4, 1536>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1536 && ((n == 3072 && groups == 32) || (n == 4096 && groups == 24)))
                return launch_w4a8_wasp<C, W4WaspReverseOddG<P2_8_B4>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 7168 && n == 4096 && groups == 12)
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 256, false, false, false, 4, 18, 2>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 128 && n % 256 == 0)
        {
            using P4_8_SP = W4WaspPackedOutput<
                W4WaspProblem<128, 2, 8, false, 1, true, false, false, false, 0, false, 4>>;
            using P4_12_SP = W4WaspPackedOutput<
                W4WaspProblem<128, 2, 12, false, 1, true, false, false, false, 0, false, 4>>;
            using P4_4_SP = W4WaspPackedOutput<
                W4WaspProblem<128, 2, 4, false, 1, true, false, false, false, 0, false, 4>>;
            if(k == 1536 && n == 3072 && groups == 64)
                return launch_w4a8_wasp<C, W4WaspFixedK<P4_8_SP, 1536>, true>(
                    args, scales, groups, m, n, k, stream);
            if((k == 3072 && n == 3072 && groups == 32) ||
               (k == 3072 && n == 3584 && groups == 28))
                return launch_w4a8_wasp<C, W4WaspFixedK<P4_8_SP, 3072>, true>(
                    args, scales, groups, m, n, k, stream);
            if((k == 1536 && n == 3072 && groups == 32) ||
               (k == 1536 && n == 4096 && groups == 24) ||
               (k == 2048 && n == 6144 && groups == 32))
                return launch_w4a8_wasp<C, P4_8_SP, true>(args, scales, groups, m, n, k, stream);
            if((k == 768 && n == 2048 && groups == 16) ||
               (k == 1536 && n == 4096 && groups == 48) ||
               (k == 3072 && n == 3072 && groups == 64) ||
               (k == 3584 && n == 6144 && groups == 28) ||
               (k == 7168 && n == 4096 && (groups == 24 || groups == 32)))
                return launch_w4a8_wasp<C, W4WaspReverseOddG<P4_8_SP>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3072 && n == 3072 && groups == 16)
                return launch_w4a8_wasp<C, P4_4_SP, true>(args, scales, groups, m, n, k, stream);
            if(k == 7168 && n == 4096 && groups == 64)
                return launch_w4a8_wasp<C, W4WaspReverseOddG<P4_12_SP>, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 7168 && n == 4096 && groups == 96)
                return launch_w4a8_wideb_xpose<C, 128, 8, 1, 2, 256, 128, false, false, false, 1, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 4096 && ((n == 2048 && groups == 16) || (n == 4096 && groups == 8))) ||
               (k == 7168 && ((n == 4096 && groups == 16) || (n == 6144 && groups == 12))))
                return launch_w4a8_wideb_xpose<C, 128, 8, 1, 2, 256, 128, false, false, false, 1, 51, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 7168 && n == 4096 && groups == 48)
                return launch_w4a8_wideb_xpose<C, 128, 8, 1, 2, 256, 128, false, false, false, 4, 19, 2>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 16 && n % 64 == 0)
        {
            if((k == 768 && n == 2048 && groups == 16) || (k == 1536 && n == 4096 && groups == 8))
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 1, 256, 128, false, false, false, 1, 19, 1>(
                    args, scales, groups, m, n, k, stream);
            if(n % 128 == 0)
            {
                if((k == 1536 && ((n == 3072 && groups == 64) ||
                                  (n == 4096 && (groups == 32 || groups == 48)))) ||
                   (k == 2048 && ((n == 4096 && groups == 32) ||
                                  (n == 7168 && (groups == 8 || groups == 12 || groups == 16)))) ||
                   (k == 3072 && n == 3072 && groups == 8) ||
                   (k == 4096 && n == 3072 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 1, 512, 128, false, false, false, 1, 19, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 1536 && ((n == 3072 && groups == 8) ||
                                  (n == 4096 && groups == 6))) ||
                   (k == 2048 && n == 4096 && groups == 16) ||
                   (k == 3072 && n == 3072 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 256, 128, false, false, false, 1, 17, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 1536 && ((n == 3072 && groups == 16) || (n == 4096 && groups == 12))) ||
                   (k == 2048 && n == 6144 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 19, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 2048 && n == 7168 && groups == 24) ||
                   (k == 3072 && n == 7168 && groups == 12))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 51, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 2048 && n == 8192 && (groups == 64 || groups == 128)) ||
                   (k == 4096 && n == 4096 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 128, false, false, false, 1, 17, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 6144 && n == 4096 && groups == 8)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, false, false, false, 1, 24, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && ((n == 3072 && groups == 16) ||
                                  (n == 4096 && (groups == 16 || groups == 32 || groups == 64)))) ||
                   (k == 5120 && n == 4608 && (groups == 24 || groups == 96)) ||
                   (k == 7168 && ((n == 4096 && (groups == 12 || groups == 16 || groups == 24)) ||
                                  (n == 6144 && groups == 96))))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, false, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
            }
        }
        if(m == 32 && n % 128 == 0)
        {
            if((k == 512 && n == 2048 && groups == 16) ||
               (k == 768 && n == 2048 && groups == 16) ||
               (k == 1536 && ((n == 3072 && groups == 8) || (n == 4096 && (groups == 6 || groups == 8)))) ||
               (k == 2048 && ((n == 1536 && groups == 16) || (n == 4096 && groups == 8) || (n == 7168 && groups == 8))))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 256, 128, false, false, false, 1, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 512 && n == 2048 && groups >= 32) ||
               (k == 1024 && n == 4096 && (groups == 16 || groups == 32 || groups == 64 || groups >= 128)))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 256, 128, false, false, false, 1, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 768 && n == 2048 && groups == 32)
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 256, 128, false, false, false, 1, 19, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 7168 && n == 4096 && (groups == 12 || groups == 16))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 512, 128, false, false, false, 1, 27, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 1536 && ((n == 3072 && (groups == 16 || groups == 32)) ||
                              (n == 4096 && groups >= 12 && groups <= 48))) ||
               (k == 2048 && n == 7168 && groups == 12) ||
               (k == 4096 && n == 4096 && groups == 16))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 3584 && n == 6144 && (groups == 28 || groups == 112)) ||
               (k == 7168 && n == 6144 && groups == 24))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 51, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 6144 && n == 4096 && (groups == 32 || groups == 64))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 16, 1>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3584 && n == 6144 && (groups == 56 || groups == 224))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 18, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 4096 && n == 3072 && groups == 12)
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 26, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 4096 && n == 3072 && groups == 4)
                return launch_w4a8_wideb_xpose<C, 32, 2, 2, 2, 256, 128, false, false, false, 1, 17, 2>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 64 && n % 128 == 0)
        {
            if((k == 512 && n == 2048 && (groups == 16 || groups == 32)) ||
               (k == 768 && n == 2048 && groups == 32) ||
               (k == 1024 && n == 4096 && (groups == 16 || groups == 32)) ||
               (k == 1536 && n == 4096 && groups == 6) ||
               (k == 2048 && ((n == 1536 && groups == 16) || (n == 4096 && groups == 8))))
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 256, 128, false, false, false, 1, 51, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 768 && n == 2048 && groups == 16) ||
               (k == 1536 && n == 3072 && groups == 8))
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 256, 128, false, false, false, 1, 59, 2>(
                    args, scales, groups, m, n, k, stream);
            if(k == 1536 && n == 4096 && groups == 8)
                return launch_w4a8_wideb_xpose<C, 64, 8, 1, 2, 256, 128, false, false, false, 1, 17, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 1536 && ((n == 3072 && (groups == 32 || groups == 64)) ||
                              (n == 4096 && (groups == 16 || groups == 32 || groups == 48)))) ||
               (k == 2048 && ((n == 1024 && (groups == 32 || groups == 64)) ||
                              (n == 1536 && groups == 32) ||
                              (n == 4096 && groups == 32) ||
                              (n == 6144 && (groups == 8 || groups == 32)) ||
                              (n == 7168 && groups >= 8 && groups <= 32))) ||
               (k == 3072 && ((n == 3072 && (groups == 8 || groups == 64)) ||
                              (n == 7168 && groups == 12))) ||
               (k == 4096 && ((n == 2048 && groups == 16) || (n == 3072 && groups == 8))))
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, false, 1, 19, 2>(
                    args, scales, groups, m, n, k, stream);
            if((k == 4096 && n == 3072 && (groups == 6 || groups == 16)) ||
               (k == 6144 && n == 4096 && (groups == 32 || groups == 64)) ||
               (k == 7168 && n == 4096 && (groups == 12 || groups == 32 || groups == 48)))
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 256, false, false, false, 1, 18, 2>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 128 && n % 128 == 0)
        {
            if((k == 4096 && n == 3072 && groups == 16) ||
               (n == 4096 && ((k == 6144 && (groups == 16 || groups == 32)) ||
                              (k == 7168 && groups == 32))))
                return launch_w4a8_wideb_xpose<C, 128, 4, 1, 2, 512, 128, false, false, false, 1, 19, 2>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 16 && n >= 1536 && n % 128 == 0 &&
           (k == 2304 || (k == 1536 && ((n == 4096 && (groups == 8 || groups == 12)) || (n == 3072 && groups == 32)))))
        {
            if(k == 2304)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, true, false, 1, 3 | 16 | 32, 1>(
                    args, scales, groups, m, n, k, stream);
            return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16, 1>(
                args, scales, groups, m, n, k, stream);
        }
        if((m == 16 || m == 32) && n >= 1536 && n % 128 == 0 &&
           (k == 1536 && columns >= 49152 && !(m == 16 && n == 4096 && groups == 16)))
        {
            if(m == 16)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3, 1>(
                    args, scales, groups, m, n, k, stream);
            if((n == 3072 && groups == 64) || (n == 4096 && groups == 48))
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16, 1>(
                    args, scales, groups, m, n, k, stream);
            return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3>(
                args, scales, groups, m, n, k, stream);
        }
        // Direct wide-B (4r x 256B) with per-warp LDS transpose improves HBM
        // bandwidth utilization for deep-K M=16/32/64 decode tiles.
        if(k >= 2048 && k % 512 == 0 && n % 128 == 0)
        {
            if(m == 16)
            {
                if((k == 4096 && n == 4096 && (groups == 8 || groups == 16)) ||
                   (k == 3072 && ((n == 3584 && groups >= 224) || (n == 7168 && groups >= 96))))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 128, false, false, false, 1, 1 | 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && n >= 7168 && groups >= 12 && columns < 98304)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16 | 32, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && ((n >= 6144 && groups == 8) || (n == 7168 && groups == 16)))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && n == 3072 && groups == 8) ||
                   (k == 2048 && n >= 6144 && columns <= 98304))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && ((n == 2048 && groups >= 32) ||
                                  (n == 3072 && (groups == 16 || groups == 48)) ||
                                  (n == 4096 && groups == 12))) ||
                   (k == 6144 && ((n >= 4096 && groups >= 12) || groups >= 16)) ||
                   (k == 7168 && ((n == 4096 && (groups == 12 || groups == 16 || groups == 32)) ||
                                  (n == 6144 && (groups == 8 || groups == 16 || groups == 24)))) ||
                   (k == 8192 && !(n == 4096 && groups == 8)))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, false, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && n == 3072 && groups == 16) ||
                   (k == 4096 && n == 3072 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 1, 2, 512, 128, false, false, false, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n == 4096 && groups == 32)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n >= 1536 && columns >= 49152 && columns < 65536)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, false, 1, 3>(
                        args, scales, groups, m, n, k, stream);
                if((k >= 3584 && k != 4096) || (k == 3072 && columns >= 98304) ||
                   (k == 4096 && (columns < 24576 ||
                                  (n == 2048 && groups == 16) ||
                                  (n == 3072 && (groups == 12 || groups == 24 || groups == 32)))))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, false, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 32)
            {
                if((k == 4096 && n == 3072 && groups == 8) ||
                   (k == 6144 && n == 4096 && groups == 16))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 512, 128, false, false, false, 1, 3 | 16>(
                        args, scales, groups, m, n, k, stream);
                if(((k == 3072 && n == 3584 && groups == 28) ||
                    (k == 4096 && n == 3072 && groups == 24)))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 512, 128, false, false, false, 1, 3 | 8 | 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((((k == 3072 && n == 3072 && (groups == 8 || groups == 16)) ||
                     (k == 4096 && n == 3072 && groups == 8) ||
                     (k == 4096 && n == 4096 && groups == 16) ||
                     (k == 7168 && n == 4096 && groups == 12))))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 512, 128, false, false, false, 1, 3 | 24>(
                        args, scales, groups, m, n, k, stream);
                if(k == 4096 && n == 3072 && groups == 12)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 1, 512, 128, false, false, false, 3, 3 | 16>(
                        args, scales, groups, m, n, k, stream);
                if(k == 4096 && n == 4096 && groups == 8)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 6144 && n == 4096 && groups == 8)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 7168 && n == 4096 && groups == 8)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 18, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 6144 && n >= 6144 && groups == 12)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 18, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && ((n == 3072 && groups >= 32) || (n == 3584 && groups >= 224))) ||
                   (k == 4096 && n == 3072 && groups == 32))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 16, 2>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && ((n == 3584 && (groups == 56 || groups == 112)) || (n == 7168 && groups == 48))) ||
                   (k == 4096 && ((n == 2048 && (groups == 16 || groups >= 128)) || (n == 4096 && groups >= 64))))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && n == 7168 && (groups == 12 || groups == 24 || groups >= 96)) ||
                   (k == 2048 && n == 7168 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16 | 32, 2>(
                        args, scales, groups, m, n, k, stream);
                if((k == 2048 && ((n == 6144 && (groups == 8 || groups == 16)) || (n == 7168 && groups == 16))) ||
                   (k == 4096 && ((n == 3072 && groups == 16) || (n == 4096 && groups == 32))))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && n >= 3584 && columns >= 344064)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16 | 32>(
                        args, scales, groups, m, n, k, stream);
                if((k == 2048 && n >= 4096 && columns >= 172032) ||
                   (k == 3072 && columns >= 344064))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 3, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 7168 && ((n == 4096 && groups >= 24 && groups <= 64) ||
                                  (n == 6144 && groups >= 12 && groups <= 48))) ||
                   (k == 8192 && groups <= 64))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1, 1, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 2048 && ((n == 1536 && groups == 32) ||
                                  (n >= 4096 && columns >= 49152 && !(n == 7168 && groups == 8)))) ||
                   (k == 3072 && columns >= 24576) || k == 3584 ||
                   (k == 4096 && columns >= 24576 && columns <= 147456 &&
                    !(n == 3072 && groups <= 6)) ||
                   ((k == 6144 || k == 7168) && groups <= 16))
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n >= 1536 && columns >= 49152 && columns < 65536)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, false, 1, 3>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && n == 3072 && groups == 6) || k >= 6144)
                    return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 256, false, false, false, 1>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 64 && n == 4096 && (k == 4096 || k == 7168) && groups == 8)
                return launch_w4a8_wideb_xpose<C, 64, 8, 1, 2, 512, 128, false, false, false, 3, 1 | 16, 2>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64 && n == 4096 && k >= 6144 && groups >= 64)
                return launch_w4a8_wideb_xpose<C, 64, 8, 1, 2, 512, 128, false, false, false, 1, 1 | 16, 2>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64 && (k == 6144 || k == 7168) && n == 4096 && groups == 8)
                return launch_w4a8_wasp<C, W4WaspWideB512Rows<64, 2, 8>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64 && k == 4096 && n == 3072 && groups == 6)
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 1, 512, 128, false, false, false, 1, 3 | 24>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64 && k == 3072 && n == 7168 && groups == 12)
                return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 12, 1, 4, true, false>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64 && k == 2048 && n == 4096 && groups == 8)
                return launch_w4a8_wideb_xpose<C, 64, 8, 1, 2, 512, 128, false, false, false, 3, 1 | 16, 2>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64 &&
               ((k >= 3584 && columns >= 24576) ||
                (k == 3072 && ((n == 3072 && columns >= 24576) || columns >= 49152)) ||
                (k == 2048 && n >= 1536 && columns >= 32768)))
            {
                if(k == 2048 ||
                   (k == 3072 && ((n == 3584 && groups >= 56) || (n == 3072 && (groups == 8 || groups >= 64)))) ||
                   (k >= 4096 && (n == 2048 || n == 4096 || n == 6144 || (n == 3072 && groups != 16))))
                {
                    if((k == 7168 && groups <= 8) || (k == 2048 && n == 6144 && groups <= 8))
                        return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16>(
                            args, scales, groups, m, n, k, stream);
                    return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16, 2>(
                        args, scales, groups, m, n, k, stream);
                }
                return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, false, 1, 3, 1>(
                    args, scales, groups, m, n, k, stream);
            }
        }
        // M=256 small-group tail-effect fix: BN=160 gives exact 2*80 CTAs on 80 CUs.
        if(m == 256 && groups <= 4 && n == 3072 && k == 4096)
            return launch_w4a8_wasp<C, W4WaspBatchedAFlex<128, 5, 1, 8, true>, true>(
                args, scales, groups, m, n, k, stream);
        if(n % 128 == 0)
        {
            // For short M tiles, select the A read batch and K-team count
            // using the N tiles available across groups.
            if(m == 16 && ((k == 1536 && (columns < 32768 || (n == 4096 && groups <= 16))) ||
                           (k == 2048 && columns >= 32768 && (columns < 65536 || (n == 4096 && groups == 16)))))
                return launch_w4a8_wasp<C, W4WaspBatchedA<16, 2, 1, 1>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 32 && n >= 1536 && k == 2048 && columns >= 32768 && columns < 65536)
                return launch_w4a8_wasp<C, W4WaspBatchedA<32, 2, 1, 2>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64)
            {
                if(k == 1536 && ((n == 3072 && groups == 64) || (n == 4096 && groups == 32)))
                    return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, false, 1, 3 | 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 1536 && ((n == 3072 && groups == 16) || (n == 4096 && groups == 12)))
                    return launch_w4a8_wasp<
                        C, W4WaspPackedOutput<W4WaspProblem<64, 2, 8, false, 1, true>>, true>(
                        args, scales, groups, m, n, k, stream);
                if(n % 256 == 0 &&
                   ((k == 1536 && ((n == 4096 && (groups == 8 || groups == 24 || groups == 48)) ||
                                   (n == 3072 && groups >= 32))) ||
                    (k == 2048 && n == 4096 && groups == 8)))
                    return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 8, 1, 4>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n == 6144 && groups == 16)
                    return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 6, 1, 4, true, false>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && ((n == 7168 && groups <= 32) || (n == 6144 && groups >= 32)))
                    return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 12, 1, 4, true, false>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n == 4096 && groups >= 32)
                    return launch_w4a8_wasp<
                        C, W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 2, true>>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n >= 768 && columns >= 131072)
                    return launch_w4a8_wasp<C, W4WaspBatchedA<64, 4, 1, 4>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && columns >= 65536)
                    return launch_w4a8_wasp<C, W4WaspBatchedA<64, 4, 2, 4>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 7168 && columns >= 65536 && columns < 131072)
                    return launch_w4a8_wasp<C, W4WaspBatchedA<64, 4, 2, 2>, true>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 128 && n == 3584 && k == 3072 && groups >= 24)
                return launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<128, 2, 14, false, 1, true>>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 128 && n % 128 == 0)
            {
                // 4r x 256B WideB BK=512 inside W4Wasp resolves narrow-B burst saturation
                // on deep K=4096..8192 M=128 tiles.
                if(k == 4096 && n == 3072)
                {
                    if(groups == 8)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, false>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups >= 48)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, true>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups == 16)
                        return launch_w4a8_wasp<C, W4WaspWideB512Rows<64, 1, 8>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups == 24)
                        return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 12, 1, 4, true>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups == 6 || groups == 12 || groups == 32)
                        return launch_w4a8_wasp<C, W4WaspWideB512<8, false>, true>(
                            args, scales, groups, m, n, k, stream);
                }
                if(n == 3072 && k >= 6144)
                {
                    if(groups == 32)
                        return launch_w4a8_wasp<C, W4WaspWideB512<8, false>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups >= 48)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, true>, true>(
                            args, scales, groups, m, n, k, stream);
                }
                if(k == 4096 && n >= 4096 && groups >= 32)
                {
                    if(groups == 48)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, true>, true>(
                            args, scales, groups, m, n, k, stream);
                    return launch_w4a8_wasp<C, W4WaspWideB512<12, false>, true>(
                        args, scales, groups, m, n, k, stream);
                }
                if(k == 6144 && n >= 4096)
                {
                    if(n == 4096 && groups == 32)
                        return launch_w4a8_wasp<C, W4WaspWideB512<8, false>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups == 48)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, true>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups >= 64)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, false>, true>(
                            args, scales, groups, m, n, k, stream);
                }
                if(k == 7168 && n == 4096)
                {
                    if(groups >= 24)
                        return launch_w4a8_wasp<C, W4WaspWideB512<8, false>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups == 16)
                        return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 8, 1, 4, true>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups == 12)
                    {
                        using P12 = W4WaspFixedK<W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true>>, 7168>;
                        return launch_w4a8_wasp<C, P12, true>(args, scales, groups, m, n, k, stream);
                    }
                }
                if(k == 7168 && n >= 6144)
                {
                    if(groups >= 96)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, false>, true>(
                            args, scales, groups, m, n, k, stream);
                    if(groups >= 32)
                        return launch_w4a8_wasp<C, W4WaspWideB512<12, true>, true>(
                            args, scales, groups, m, n, k, stream);
                }
                if(k == 8192 && n >= 4096 && groups >= 32)
                    return launch_w4a8_wasp<C, W4WaspWideB512<12, true>, true>(
                        args, scales, groups, m, n, k, stream);
                if(groups >= 64 && k == 2048 && n == 4096)
                {
                    using P12 = W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true>>;
                    if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
                        return launch_w4a8_wasp<C, W4WaspFixedK<P12, 2048>, true>(
                            args, scales, groups, m, n, k, stream);
                    return launch_w4a8_wasp<C, P12, true>(args, scales, groups, m, n, k, stream);
                }
                if(groups >= 64 && k == 3072 && n == 3072)
                    return launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true>>, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 2048 && n == 7168 && groups == 48)
                {
                    using P12 = W4WaspReverseOddG<W4WaspPackedOutput<W4WaspProblem<128, 2, 12, false, 1, true>>>;
                    if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
                        return launch_w4a8_wasp<C, W4WaspFixedK<P12, 2048>, true>(
                            args, scales, groups, m, n, k, stream);
                    return launch_w4a8_wasp<C, P12, true>(args, scales, groups, m, n, k, stream);
                }
            }
            if(m == 128 && n >= 3072 && n % 512 == 0)
            {
                // Large grids keep the wider batched LDS tile busy.
                if(k == 7168 && columns >= 140 * 1024)
                    return launch_w4a8_wasp<C, W4WaspBatchedA<128, 8, 1, 8>, true>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && n == 3072 && (groups == 8 || groups == 24 || groups == 48)) ||
                   (k == 4096 && n == 4096 && groups >= 64) ||
                   (k == 6144 && n == 4096 && groups >= 64))
                    return launch_w4a8_wasp<C, W4WaspBatchedAFlex<128, 6, 1, 4, true>, true>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && n == 3072 && groups == 6) ||
                   ((k == 6144 || k == 7168) && n == 4096 && groups >= 12 && groups <= 32))
                    return launch_w4a8_wasp<C, W4WaspBatchedA<128, 4, 1, 4>, true>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && columns >= 49152) ||
                   (k == 6144 && columns >= 65536) ||
                   (k == 7168 && columns >= 98304))
                    return launch_w4a8_wasp<C, W4WaspBatchedA<128, 4, 1, 2>, true>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 128 && n >= 1024 &&
               (((k == 2048 && columns >= 131072) ||
                 (k == 3072 && columns >= 65536 && columns < 131072)) ||
                (n % 256 == 0 &&
                 ((k == 1536 && n >= 3072 && columns != 24576 && columns != 65536 &&
                   (n == 3072 || groups <= 32 || (n == 4096 && groups == 48))) ||
                  (k == 2048 && columns >= 32768 && columns != 65536 && n != 1536 &&
                   !((n == 6144 && groups == 8) || (n == 7168 && groups == 12))) ||
                  (k == 3072 && n == 3072 && columns >= 98304) ||
                  (k == 3584 && columns >= 172032) ||
                  (k == 4096 && ((n == 2048 && columns >= 32768) || (n == 3072 && groups == 12) || (n == 4096 && groups == 8))) ||
                  ((k == 6144 || k == 7168) && n == 4096 && groups == 8)))))
            {
                if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
                {
                    if(k == 1536)
                    {
                        if((n == 3072 && groups >= 16) || (n == 4096 && groups == 48))
                            return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspReverseOddG<W4WaspShortPrefill>, 1536>, true>(
                                args, scales, groups, m, n, k, stream);
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 1536>, true>(
                            args, scales, groups, m, n, k, stream);
                    }
                    if(k == 2048)
                    {
                        if(n == 6144 && groups == 32)
                            return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspReverseOddG<W4WaspShortPrefill>, 2048>, true>(
                                args, scales, groups, m, n, k, stream);
                        return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspShortPrefill, 2048>, true>(
                            args, scales, groups, m, n, k, stream);
                    }
                }
                return launch_w4a8_wasp<C, W4WaspShortPrefill, true>(
                    args, scales, groups, m, n, k, stream);
            }
        }
        if(m == 16 && n % 128 == 0)
        {
            // Small grids expose more independent work by splitting K
            // across register-only waves. Large grids amortize wider B reads.
            if(k == 2048 && (columns < 32768 || (n == 1024 && columns >= 65536)))
                return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 8, 8>,
                                                    2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if((k == 3072 || k == 7168) && columns >= 131072)
                return launch_w4a8_register_decode<C, W4a8Tile<1, 4, 1, 4>,
                                                    4 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 32 && n % 128 == 0)
        {
            using Narrow = W4WaspPackedOutput<W4WaspProblem<32, 2, 2, false, 1, true>>;
            using Wide = W4WaspPackedOutput<W4WaspProblem<32, 2, 4, false, 1, true>>;
            if(k == 1536)
            {
                if(n == 4096 && groups == 8)
                    return launch_w4a8_wasp<
                        C, W4WaspPackedOutput<W4WaspProblem<32, 2, 8, false, 1, true>>, true>(
                        args, scales, groups, m, n, k, stream);
                if(columns < 32768)
                    return launch_w4a8_wasp<C, W4WaspFixedK<Narrow, 1536>, true>(
                        args, scales, groups, m, n, k, stream);
                return launch_w4a8_wasp<C, Wide, true>(args, scales, groups, m, n, k, stream);
            }
            if(k == 2048)
            {
                if(columns < 32768)
                    return launch_w4a8_wasp<C, W4WaspFixedK<Narrow, 2048>, true>(
                        args, scales, groups, m, n, k, stream);
                if(columns < 131072)
                {
                    using SplitK = W4WaspPackedOutput<W4WaspProblem<32, 2, 2, false, 2, true>>;
                    return launch_w4a8_wasp<C, W4WaspFixedK<SplitK, 2048>, true>(
                        args, scales, groups, m, n, k, stream);
                }
                using SplitK = W4WaspPackedOutput<W4WaspProblem<32, 2, 4, false, 2, true>>;
                return launch_w4a8_wasp<C, SplitK, true>(args, scales, groups, m, n, k, stream);
            }
            if(k == 3072 && columns >= 131072)
            {
                using SplitK = W4WaspPackedOutput<W4WaspProblem<32, 2, 2, false, 4, true>>;
                return launch_w4a8_wasp<C, SplitK, true>(args, scales, groups, m, n, k, stream);
            }
        }
        if(m == 64 && n % 128 == 0)
        {
            if(((k == 4096 || k == 7168) && columns >= 131072) ||
               (k == 6144 && columns >= 65536))
            {
                using SplitK = W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 2, true>>;
                return launch_w4a8_wasp<C, SplitK, true>(args, scales, groups, m, n, k, stream);
            }
            if(k == 4096 && columns >= 32768)
            {
                using SplitK = W4WaspPackedOutput<W4WaspProblem<64, 2, 3, false, 2, true>>;
                return launch_w4a8_wasp<C, SplitK, true>(args, scales, groups, m, n, k, stream);
            }
        }
        if(k >= 1536 && k % (2 * SharedK) == 0)
        {
            if(m == 16 && (n >= 1536 || k >= 3072))
            {
                if constexpr(std::is_same_v<C, ck_tile::bf16_t>)
                {
                    // Larger decode grids amortize the batched LDS reads.
                    const bool batch_k_half_reads =
                        (k == 2048 && n >= 4096 && columns >= 65536) ||
                        ((k == 3072 || k == 4096 || k == 8192) && n >= 2048 && columns >= 24576);
                    if(batch_k_half_reads)
                        return launch_w4a8_team_decode<C, 16, true, true>(
                            args, scales, groups, m, n, k, stream);
                }
                launch_w4a8_team_decode<C, 16, true>(args, scales, groups, m, n, k, stream);
                return;
            }
            if(m == 32)
            {
                if(k > 2048)
                    launch_w4a8_team_decode<C, 32, true>(args, scales, groups, m, n, k, stream);
                else
                    launch_w4a8_team_decode<C, 32, false>(args, scales, groups, m, n, k, stream);
                return;
            }
        }
        const int64_t tiles16 = int64_t{groups} * ((n - 1) / 128 + 1);
        const bool wide_short = (k >= 512 && k <= 768 && tiles16 <= 256) ||
                                (k == 1024 && tiles16 >= 1024);
        // M=8 K=512..1024 reaches the register_decode<1,2,1,4> route below.
        // A small grid does not have enough CTAs to amortize producer latency
        // once K needs several stages. Keep the register route in that case.
        if(m == 16 && (k <= 1536 || (k <= 3072 && tiles16 >= 80) || k > 4096 ||
                       (k == 2304 && groups <= 12 && n % 128 == 0)))
        {
            if(k == 1024 && tiles16 >= 1024 && tiles16 < 2048 && n % 128 == 0)
                launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            else if(k == 1024 && tiles16 >= 2048 && n % 128 == 0)
                launch_w4a8_wasp<C, W4WaspBatchedA<16, 4, 1, 1>, true>(args, scales, groups, m, n, k, stream);
            else if(((k <= 768 || (k <= 1024 && tiles16 < 2048)) && n % 128 == 0) || (k == 2304 && groups <= 12 && n % 128 == 0))
                launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<16, 1, 2, false, 1, true>>, true>(
                    args, scales, groups, m, n, k, stream);
            else if(wide_short || k == 2048)
                launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4, false, 1, true>, true>(
                    args, scales, groups, m, n, k, stream);
            else
                launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4>, true>(args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 32)
        {
            using Problem = W4WaspProblem<32, 2, 4>;
            if(k <= 1024 && n % 128 == 0)
            {
                if(n >= 4096 && k == 1024 && columns >= 262144)
                    launch_w4a8_wasp<C, W4WaspPackedOutput<W4WaspProblem<32, 2, 4, false, 1, true>>, true>(
                        args, scales, groups, m, n, k, stream);
                else if((k == 512 || k == 768) && n >= 2048 && columns == 32768)
                    launch_w4a8_wasp<C, W4WaspBatchedA<32, 2, 1, 2>, true>(
                        args, scales, groups, m, n, k, stream);
                else
                    launch_w4a8_wasp<C, W4WaspPackedKTail<32, 2, 4>, true, true>(
                        args, scales, groups, m, n, k, stream);
            }
            else if(k <= 2048)
                launch_w4a8_wasp<C, W4WaspPackedOutput<Problem>, true>(
                    args, scales, groups, m, n, k, stream);
            else
                launch_w4a8_wasp<C, W4WaspProblem<32, 2, 4, false, 1, true>, true>(
                    args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 64 || m == 128 || m == 256)
        {
            using WideLoad = W4WaspProblem<64, 2, 4, false, 1, true>;
            if((m == 64 || (m == 128 && n >= 512 && groups >= 64)) && k <= 1024 && n % 128 == 0 &&
               (groups <= 8 || columns >= 262144 || (k == 512 && groups >= 64)))
            {
                if(std::is_same_v<C, ck_tile::bf16_t> && k == 512)
                    return launch_w4a8_wasp<C, W4WaspFixedK<W4WaspBatchedA<64, 4, 1, 4>, 512>, true>(
                        args, scales, groups, m, n, k, stream);
                launch_w4a8_wasp<C, W4WaspBatchedA<64, 4, 1, 4>, true>(
                    args, scales, groups, m, n, k, stream);
            }
            else if(k <= 2048)
                launch_w4a8_wasp<C, W4WaspPackedOutput<WideLoad>, true>(
                    args, scales, groups, m, n, k, stream);
            else if(m == 128 && k == 4096)
                launch_w4a8_wasp<C, W4WaspProblem<64, 2, 4>, true>(
                    args, scales, groups, m, n, k, stream);
            else if(m <= 128 && k <= 4096)
                launch_w4a8_wasp<C, WideLoad, true>(args, scales, groups, m, n, k, stream);
            else if(m == 64)
                launch_w4a8_wasp<C, W4WaspProblem<64, 2, 8, false, 1, true>, true>(
                    args, scales, groups, m, n, k, stream);
            else
                launch_w4a8_wasp<C, W4WaspProblem<128, 2, 8, false, 1, true>, true>(
                    args, scales, groups, m, n, k, stream);
            return;
        }
    }
    if(n % 128 == 0 && (m == 1 || m == 2 || m == 4 || m == 8))
    {
        using Narrow = W4a8Tile<1, 2, 1, 8, 8>;
        const int64_t columns = int64_t{groups} * n;
        if(m == 1)
        {
            if((k == 1024 && n == 4096 && groups == 128) ||
               (k == 1536 && n == 3072 && groups == 64))
                return launch_w4a8_compact_decode<C, 2, 2 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if((k == 2048 && ((n == 4096 && groups >= 32) || (n >= 6144 && groups >= 16))) ||
               (k == 2304))
                return launch_w4a8_register_decode<C, Narrow, 2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 6144 && n == 4096 && groups >= 64)
                return launch_w4a8_register_decode<C, W4a8Tile<1, 4, 1, 8, 8>, 4 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3584 && n == 6144 && groups == 28)
                return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3584 && columns >= 65536)
                return launch_w4a8_register_decode<C, Narrow, 4 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 7168 ||
               (k == 5120 && n == 4608 && (groups == 48 || groups == 96)) ||
               (k == 6144 && n == 4096 && groups == 32))
                return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if(k == 8192 && columns >= 65536)
                return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 8 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
        }
        else
        {
            if(m == 2)
            {
                if((k == 6144 && n == 4096 && groups == 8) ||
                   (k == 7168 && ((n == 4096 && (groups == 8 || groups == 48)) ||
                                  (n == 6144 && groups == 96))))
                    return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && ((n == 3072 && groups == 32) ||
                                  (n == 3584 && groups == 28) ||
                                  (n == 7168 && groups == 12))) ||
                   (k == 3584 && n == 6144 && (groups == 28 || groups == 56)) ||
                   (k == 4096 && ((n == 2048 && (groups == 32 || groups >= 64)) ||
                                  (n == 3072 && ((groups >= 6 && groups <= 24) || groups == 32 || groups == 48)) ||
                                  (n == 4096 && (groups == 16 || groups == 32)))) ||
                   (k == 5120 && n == 4608 && (groups == 12 || groups == 24 || groups == 48)) ||
                   (k == 6144 && n == 4096 && groups == 32) ||
                   (k == 7168 && ((n == 4096 && (groups == 16 || groups == 24 || groups == 32)) ||
                                  (n == 6144 && (groups == 12 || groups == 24)))))
                    return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 6144 && n == 4096 && groups >= 64)
                    return launch_w4a8_register_decode<C, W4a8Tile<1, 4, 1, 8, 8>, 4 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 4)
            {
                if(k == 2304 && n == 5120 && groups == 12)
                    return launch_w4a8_compact_decode<C, 2, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && n == 3072 && groups == 32)
                    return launch_w4a8_compact_decode<C, 4, 4 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 4096 && n == 2048 && groups == 16)
                    return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 4 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 5120 && n == 4608 && groups == 12)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, true, false, false, 4, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 1024 && n == 4096 && groups >= 128)
                    return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 2 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
                if((k == 1536 && n == 3072 && groups == 16) ||
                   (k == 4096 && n == 3072 && groups == 6))
                    return launch_w4a8_compact_decode<C, 2, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && n == 3584 && groups == 28) ||
                   (k == 3584 && columns >= 172032) ||
                   (k == 4096 && n == 3072 && (groups == 8 || groups == 16)) ||
                   (k == 5120 && n == 4608 && (groups == 12 || groups == 24)))
                    return launch_w4a8_compact_decode<C, 4, 4 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && n == 7168 && groups == 12)
                    return launch_w4a8_compact_decode<C, 4, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && ((n == 2048 && groups == 16) || (n == 3072 && groups == 12))) ||
                   (k == 6144 && n == 4096 && groups == 8))
                    return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 4096 && n == 4096 && groups == 8)
                    return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4, 4>, 4 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
                if(k == 5120 && n == 4608 && groups == 48)
                    return launch_w4a8_register_decode<C, W4a8Tile<1, 4, 1, 8, 8>, 4 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
                if((k == 7168 && n >= 4096 && groups >= 12) ||
                   (k == 5120 && n == 4608 && groups == 24))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, true, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 8)
            {
                if(k == 3072 && n == 3072 && groups == 16)
                    return launch_w4a8_compact_decode<C, 2, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && n == 3072 && groups == 8)
                    return launch_w4a8_compact_decode<C, 4, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 4096 && n == 3072 && groups == 8)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 1, 512, 128, true, false, false, 4, 19, 1>(
                        args, scales, groups, m, n, k, stream);
                if(k == 7168 && n == 6144 && groups == 12)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, true, false, false, 4, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 2304 && n == 5120 && groups == 12) ||
                   (k == 3072 && n == 7168 && groups == 12))
                    return launch_w4a8_compact_decode<C, 2, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 4096 && n == 3072 && groups == 16)
                    return launch_w4a8_compact_decode<C, 4, 4 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if(k == 3072 && n == 3072 && (groups == 8 || groups == 16))
                    return launch_w4a8_compact_decode<C, 4, 2 * SharedK>(
                        args, scales, groups, m, n, k, stream);
                if((k == 3072 && ((n == 3072 && groups == 32) || (n == 3584 && (groups == 28 || groups == 56)))) ||
                   (k == 3584 && n == 6144 && (groups == 28 || groups == 56)) ||
                   (k == 4096 && ((n == 2048 && groups == 16) ||
                                  (n == 3072 && (groups == 6 || groups == 12)) ||
                                  (n == 4096 && groups == 8))) ||
                   (k == 5120 && n == 4608 && groups == 12) ||
                   (k == 6144 && n == 4096 && groups == 8))
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, true, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 5120 && n == 4608 && groups == 24) ||
                   (k == 7168 && ((n == 4096 && (groups == 12 || groups == 16)) ||
                                  (n == 6144 && groups == 12))) ||
                   (k == 8192 && n == 4096 && (groups == 64 || groups == 128)))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, true, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
            }
            if(((m == 8 && columns >= 32768) || columns >= 65536) && k == 1536)
                return launch_w4a8_compact_decode<C, 2, 2 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if(k == 2048 && columns >= 32768 &&
               ((m == 4 && columns < 65536) || (m == 8 && columns < 131072)))
                return launch_w4a8_register_decode<C, Narrow, 2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 2 && ((k == 3072 && columns >= 131072) ||
                          (k == 4096 && columns >= 32768 && columns < 65536)))
                return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if(m == 4 && n >= 4096 && k == 7168 && groups == 12)
                return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, true, false, false, 1, 16, 1>(
                    args, scales, groups, m, n, k, stream);
            if(m >= 4 && ((k == 3072 && columns >= 131072) ||
                          ((k == 4096 || k == 6144) && columns >= 65536)))
                return launch_w4a8_compact_decode<C, 4, 4 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if(m == 8 && n >= 4096 && (k == 4096 || k == 6144 || k == 7168))
            {
                if((k == 6144 || k == 7168) && n == 4096 && groups == 8)
                    return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 256, true, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                if((k == 7168 && (groups == 6 || groups == 8 || groups == 12 || groups >= 16)) ||
                   (k == 6144 && (groups == 6 || groups == 12)) ||
                   (k == 4096 && n == 4096 && groups == 6))
                    return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 256, true, false, false, 1, 16, 1>(
                        args, scales, groups, m, n, k, stream);
                return launch_w4a8_wideb_xpose<C, 16, 2, 2, 2, 512, 128, true, false, false, 1, 1 | 16>(
                    args, scales, groups, m, n, k, stream);
            }
            if(m == 8 && (k == 3584 || k == 5120) && columns >= 65536)
                return launch_w4a8_register_decode<C, W4a8Tile<1, 4, 1, 8, 8>, 4 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
        }
    }
    if(k % SharedK == 0 && n % 32 == 0)
    {
        if(k % (2 * SharedK) == 0 && (m == 2 || m == 4 || m == 8))
        {
            const int64_t decode_tiles = int64_t{groups} * (n / 32);
            const int64_t wide_tiles = int64_t{groups} * (n / 64);
            if(k == 2048 && n % 64 == 0 &&
               ((m == 4 && wide_tiles >= 1024) || (m == 8 && wide_tiles >= 1536)))
            {
                launch_w4a8_register_decode<C, W4a8Tile<1, 4, 1, 4>, 4 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
                return;
            }
            if(k >= 3584 && k % (4 * SharedK) == 0 && decode_tiles >= 1024)
            {
                if(k == 8192 && m <= 4)
                    launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 8 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
                else
                    launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 8, 8>, 4 * SharedK, true, true>(
                        args, scales, groups, m, n, k, stream);
                return;
            }
            if(k > 2048 || (m == 2 && k == 2048 && decode_tiles >= 256))
            {
                launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 8, 8>, 2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
                return;
            }
            if(m == 2 && k >= 1024 && k < 2048)
            {
                launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
                return;
            }
        }
        if((m == 2 || m == 4) && k >= 2560)
        {
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 8, 8>, SharedK, false, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(k % (2 * SharedK) == 0 && ((m == 8 && k >= 768) || (m == 4 && k >= 1536 && k <= 2048)))
        {
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 2 * SharedK, true, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        // Keep more output columns per block for long K and the small-grid
        // 16-row cases where four K partitions cannot amortize the reduction.
        if(m == 16 && n % 128 == 0 &&
           (k > 4096 || (k > 1024 && k <= 1536 && groups <= 8)))
        {
            launch_w4a8_register_decode<C, W4a8Tile<1, 4, 2, 2>>(args, scales, groups, m, n, k, stream);
            return;
        }
        if(((m == 2 || m == 4 || m == 8) && k <= 2048) || (m == 8 && k > 1024))
        {
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, SharedK, true, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 4 || (m == 2 && k <= 4096))
        {
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, SharedK, false, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 16 && k > 1024 && k <= 4096)
        {
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>>(args, scales, groups, m, n, k, stream);
            return;
        }
    }
    // Short-K grouped decode has enough independent tiles to use one
    // pipeline per output tile. A taller M tile reuses each raw B fragment
    // across more rows and avoids loading B again for a second M tile.
    if(n >= 128 && n % 32 == 0 && k >= 1024 && k <= 2048 &&
       k % 16 == 0 && k % SharedK != 0 && groups >= 128)
    {
        if(n % 128 == 0)
        {
            if(m == 2)
                return launch_w4a8_wave_kparts<C, 16, 2, 4, 256, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 4 || m == 8)
                return launch_w4a8_wave_kparts<C, 16, 4, 4, 128, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 16)
                return launch_w4a8_wave_kparts<C, 16, 4, 4, 128, false, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 32)
                return launch_w4a8_wave_kparts<C, 32, 2, 4, 256, false, true>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 32)
            return launch_w4a8_wasp<C, W4WaspPackedKTail<32, 2, 2>, true, true>(
                args, scales, groups, m, n, k, stream);
        if(m == 64 && n % 128 == 0)
            return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 256, 128, false, true, false, 1, 3>(
                args, scales, groups, m, n, k, stream);
        if(m == 64)
            return launch_w4a8_wasp<C, W4WaspPackedKTail<64, 2, 4>, true, true>(
                args, scales, groups, m, n, k, stream);
        if(m == 128)
            return launch_w4a8_wasp<C, W4WaspPackedKTail<128, 1, 8>, true, true>(
                args, scales, groups, m, n, k, stream);
    }
    if(n >= 128 && k >= 1024 && n % 16 == 0 && k % 16 == 0 &&
       (n % 32 != 0 || k % SharedK != 0))
    {
        if(m == 2 || m == 4 || m == 8)
        {
            if((m == 2 || m == 4) && n % 32 != 0 && k == 1536 && groups >= 128)
                return launch_w4a8_wave_kparts<C, 16, 4, 4, 256, true, false, true>(
                    args, scales, groups, m, n, k, stream);
            if(n % 32 != 0 && k % 512 == 0 && k <= 2048 && groups >= 128)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, true, false, true, 1, 3>(
                    args, scales, groups, m, n, k, stream);
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, SharedK, true, false, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 16)
        {
            if(k % 512 == 0 && n % 32 != 0 && groups >= 128)
                return launch_w4a8_wideb_xpose<C, 16, 4, 1, 2, 512, 128, false, false, true, 1, 0>(
                    args, scales, groups, m, n, k, stream);
            launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4, false, 1, true, false, true>, true, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 32)
        {
            if(k % 512 == 0 && n % 32 != 0 && groups >= 128)
                return launch_w4a8_wideb_xpose<C, 32, 4, 1, 2, 512, 128, false, false, true, 1, 3>(
                    args, scales, groups, m, n, k, stream);
            using Problem = W4WaspPackedOutput<W4WaspProblem<32, 2, 4, false, 1, true, false, true>>;
            launch_w4a8_wasp<C, Problem, true, true>(args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 64 && k == 1536 && n % 32 != 0 && n >= 128 && groups >= 128)
            return launch_w4a8_wideb_xpose<C, 64, 4, 1, 2, 512, 128, false, false, true, 1, 3 | 16>(
                args, scales, groups, m, n, k, stream);
        if(m == 64 && k % 512 == 0 && n % 32 != 0 && groups >= 128)
            return launch_w4a8_wasp<C, W4WaspBatchedAFlex<64, 8, 1, 4, true, false>, true, true>(
                args, scales, groups, m, n, k, stream);
        if(m == 128 && k == 1536 && n % 32 != 0 && groups >= 128)
        {
            using Problem = W4WaspPackedOutput<W4WaspProblem<128, 2, 8, false, 1, true, false, true>>;
            return launch_w4a8_wasp<C, Problem, true, true>(args, scales, groups, m, n, k, stream);
        }
        if(m == 64 || m == 128 || m == 256)
        {
            using Problem = W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 1, true, false, true>>;
            launch_w4a8_wasp<C, Problem, true, true>(args, scales, groups, m, n, k, stream);
            return;
        }
    }
    // The wider tile trades CTA count for load reuse. Keep the compact tile
    // for a single M tile or when the grid would have too few independent CTAs.
    constexpr int MinDirectBlocks = 256;
    const int64_t direct_tiles_per_group =
        int64_t{m / DirectWeightTile::BlockM} * (n / DirectWeightTile::BlockN);
    if(m == 1 && k % 16 == 0)
    {
        if(k % 32 == 0)
        {
            if(k <= 768)
                launch_w4a8_one_row<C, 8, 2>(args, scales, groups, n, k, stream);
            else if(k <= 1024)
                launch_w4a8_one_row<C, 16, 4>(args, scales, groups, n, k, stream);
            else if(k <= 2048)
                launch_w4a8_one_row<C, 16, 2>(args, scales, groups, n, k, stream);
            else
                launch_w4a8_one_row<C, 32, 2>(args, scales, groups, n, k, stream);
        }
        else if(k >= 1024 && k <= 2048)
            launch_w4a8_one_row_step16<C, 16, 2, 4>(args, scales, groups, n, k, stream);
        else if(k <= 2048)
            launch_w4a8_dot<C, 16>(args, scales, groups, n, k, stream);
        else
            launch_w4a8_dot<C, 32>(args, scales, groups, n, k, stream);
    }
    else if(m == 2 && k % 16 == 0)
    {
        if(k < 1024)
            launch_w4a8_dot<C, 16, 2>(args, scales, groups, n, k, stream);
        else
            launch_w4a8_dot<C, 32, 2>(args, scales, groups, n, k, stream);
    }
    else if(m <= 4 && k >= 1024 && k % 16 == 0)
        launch_w4a8_dot<C, 8, 4>(args, scales, groups, n, k, stream);
    else if(k % Mmac::kABKPerLane != 0)
    {
        const dim3 grid((n - 1) / BlockN + 1, (m - 1) / Mmac::kM + 1, groups);
        grouped_w4a8_nt<C><<<grid, WavesPerBlock * WaveSize, 0, stream>>>(args, scales, n, k);
    }
    else if(m >= 8 && m <= 32 && k % SharedK == 0 && n % SharedTile::BlockN == 0)
    {
        if(m > Mmac::kM && n % 256 == 0)
            launch_w4a8_register_decode<C, W4a8Tile<2, 4, 4>>(args, scales, groups, m, n, k, stream);
        else
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 4>>(args, scales, groups, m, n, k, stream);
    }
    else if(m <= Mmac::kM)
    {
        constexpr int WideN = W4a8Tile<1, 2, 4>::BlockN;
        const int64_t wide_blocks = int64_t{groups} * ((n - 1) / WideN + 1);
        // Keep the smaller tile when doubling N would leave few CTAs to schedule.
        if(wide_blocks >= 128)
            launch_tiled<C, 1, 2, 4>(args, scales, groups, m, n, k, stream);
        else
            launch_tiled<C, 1, 1, 4>(args, scales, groups, m, n, k, stream);
    }
    else if(k % SharedK == 0 && m >= 2 * DirectWeightTile::BlockM &&
            m % DirectWeightTile::BlockM == 0 && n % DirectWeightTile::BlockN == 0 &&
            direct_tiles_per_group >= (MinDirectBlocks - 1) / groups + 1)
    {
        const dim3 grid(n / DirectWeightTile::BlockN, m / DirectWeightTile::BlockM, groups);
        grouped_w4a8_nt_k_tile<C, DirectWeightTile, true><<<grid, WavesPerBlock * WaveSize, 0, stream>>>(
            args, scales, n, k);
    }
    else if(k % SharedK == 0 && m >= SharedTile::BlockM && n >= SharedTile::BlockN)
    {
        const dim3 grid((n - 1) / SharedTile::BlockN + 1,
                        (m - 1) / SharedTile::BlockM + 1,
                        groups);
        grouped_w4a8_nt_k_tile<C, SharedTile, false><<<grid, WavesPerBlock * WaveSize, 0, stream>>>(
            args, scales, n, k);
    }
    else
        launch_tiled<C, 2, 4, 2>(args, scales, groups, m, n, k, stream);
}

} // namespace

extern "C" int ck_tile_w4a8_int8_nt_launch_private(bool fp16,
                                                  const void* args,
                                                  const Scales* scales,
                                                  int groups,
                                                  int max_m,
                                                  int n,
                                                  int k,
                                                  hipStream_t stream)
{
    if(fp16)
        launch_w4a8_nt<ck_tile::half_t>(
            static_cast<const Args*>(args), scales, groups, max_m, n, k, stream);
    else
        launch_w4a8_nt<ck_tile::bf16_t>(
            static_cast<const Args*>(args), scales, groups, max_m, n, k, stream);
    return hipPeekAtLastError() == hipSuccess ? 0 : -1;
}
#endif
