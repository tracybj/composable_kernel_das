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
          bool PipelineKTail = false, int PackedAReadBatch = 0>
struct W4WaspProblem : ck_tile::GroupedInt8NtWaspCoreProblem<
                           Rows, false, Waves, 4, Batch, true, true, 0, false,
                           ck_tile::int8_nt_b_address::ByteOffset, Waves, true>
{
    static constexpr bool MaskRows = MaskRows_;
    static constexpr bool PackBf16 = false;
    using Base = ck_tile::GroupedInt8NtWaspCoreProblem<
                           Rows, false, Waves, 4, Batch, true, true, 0, false,
                           ck_tile::int8_nt_b_address::ByteOffset, Waves, true>;
    static constexpr int Threads = KTeams * Base::Threads;
    using Pipeline = ck_tile::GroupedInt8NtWaspPipeline<typename Base::PipelineProblem,
                         ck_tile::GemmPipelineAgBgCrCompV4DefaultPolicy,
                         Waves, Batch, true, true, 0, false, ck_tile::int8_nt_b_address::ByteOffset,
                         true, false, false, false, true, KTeams, WidePackedB, BatchKHalfReads,
                         MaskPackedNTail, PipelineKTail, PackedAReadBatch>;
    static constexpr bool MaskNTail = MaskPackedNTail;
};

template <class Problem>
struct W4WaspPackedOutput : Problem
{
    static constexpr bool PackBf16 = true;
};

template <int Rows, int Waves, int KTeams, int ReadBatch>
using W4WaspBatchedA =
    W4WaspPackedOutput<W4WaspProblem<Rows, Rows == 16 ? 1 : 2, Waves, false, KTeams,
                                      true, false, false, false, ReadBatch>>;

template <int Rows, int Batch, int Waves>
using W4WaspPackedKTail =
    W4WaspPackedOutput<W4WaspProblem<Rows, Batch, Waves, false, 1, true, false, true, true>>;

using W4WaspShortPrefill = W4WaspPackedOutput<W4WaspProblem<128, 2, 8, false, 1, true>>;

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
                {
                    using ck_tile::int8_nt_paired_fast::FloatPair;
                    using ck_tile::int8_nt_paired_fast::pk_mul;
                    const FloatPair scale_a{sa, sa};
                    // W4A8 accumulators are multiples of 16. Remove that
                    // factor and preserve the FP32 rounding between A and B scales.
                    const auto low = pk_mul(pk_mul(FloatPair{float(r0 >> 4), float(r1 >> 4)}, scale_a),
                                            FloatPair{sb[j][0], sb[j][1]});
                    const auto high = pk_mul(pk_mul(FloatPair{float(r2 >> 4), float(r3 >> 4)}, scale_a),
                                             FloatPair{sb[j][2], sb[j][3]});
                    if constexpr(P::PackBf16 &&
                                 std::is_same_v<C, ck_tile::bf16_t> &&
                                 CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
                    {
                        using ck_tile::int8_nt_paired_fast::bf16_pack_halves;
                        const uint32_t out[] = {
                            bf16_pack_halves(round_w4a8_bf16_high_bits(low[0]),
                                             round_w4a8_bf16_high_bits(low[1])),
                            bf16_pack_halves(round_w4a8_bf16_high_bits(high[0]),
                                             round_w4a8_bf16_high_bits(high[1]))};
                        __builtin_memcpy(dst, out, sizeof(out));
                    }
                    else
                    {
                        const C out[] = {ck_tile::type_convert<C>(low[0]), ck_tile::type_convert<C>(low[1]),
                                         ck_tile::type_convert<C>(high[0]), ck_tile::type_convert<C>(high[1])};
                        __builtin_memcpy(dst, &out, sizeof(out));
                    }
                }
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
    if(k % SharedK == 0 && n >= 128 && n % 32 == 0)
    {
        const int64_t columns = int64_t{groups} * n;
        if(n % 128 == 0)
        {
            // For short M tiles, select the A read batch and K-team count
            // using the N tiles available across groups.
            if(m == 16 && ((k == 1536 && columns < 32768) ||
                           (k == 2048 && columns >= 32768 && columns < 65536)))
                return launch_w4a8_wasp<C, W4WaspBatchedA<16, 2, 1, 1>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 32 && n >= 1536 && k == 2048 && columns >= 32768 && columns < 65536)
                return launch_w4a8_wasp<C, W4WaspBatchedA<32, 2, 1, 2>, true>(
                    args, scales, groups, m, n, k, stream);
            if(m == 64)
            {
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
            if(m == 128 && n >= 3072 && n % 512 == 0)
            {
                // Large grids keep the wider batched LDS tile busy.
                if(k == 7168 && columns >= 140 * 1024)
                    return launch_w4a8_wasp<C, W4WaspBatchedA<128, 8, 1, 8>, true>(
                        args, scales, groups, m, n, k, stream);
                if((k == 4096 && columns >= 49152) ||
                   (k == 6144 && columns >= 65536) ||
                   (k == 7168 && columns >= 98304))
                    return launch_w4a8_wasp<C, W4WaspBatchedA<128, 4, 1, 2>, true>(
                        args, scales, groups, m, n, k, stream);
            }
            if(m == 128 && n >= 1024 &&
               ((k == 2048 && columns >= 131072) ||
                (k == 3072 && columns >= 65536 && columns < 131072)))
                return launch_w4a8_wasp<C, W4WaspShortPrefill, true>(
                    args, scales, groups, m, n, k, stream);
        }
        if(m == 16 && n % 128 == 0)
        {
            // Small grids expose more independent work by splitting K
            // across register-only waves. Large grids amortize wider B reads.
            if(k == 2048 && columns < 32768)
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
        if(m == 8 && k >= 512 && k <= 1024 && tiles16 >= 80)
        {
            if(wide_short)
                launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4, true, 1, true>, true>(
                    args, scales, groups, m, n, k, stream);
            else
                launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4, true>, true>(
                    args, scales, groups, m, n, k, stream);
            return;
        }
        // A small grid does not have enough CTAs to amortize producer latency
        // once K needs several stages. Keep the register route in that case.
        if(m == 16 && (k <= 1536 || (k <= 3072 && tiles16 >= 80) || k > 4096))
        {
            if(wide_short || k == 2048)
                launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4, false, 1, true>, true>(
                    args, scales, groups, m, n, k, stream);
            else
                launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4>, true>(args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 32)
        {
            using Problem = W4WaspProblem<32, 2, 4>;
            if(k <= 2048)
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
            if(k <= 2048)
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
            if(k == 2304)
                return launch_w4a8_register_decode<C, Narrow, 2 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 3584 && columns >= 65536)
                return launch_w4a8_register_decode<C, Narrow, 4 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
            if(k == 7168)
                return launch_w4a8_compact_decode<C, 2, 4 * SharedK>(
                    args, scales, groups, m, n, k, stream);
            if(k == 8192 && columns >= 65536)
                return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, 8 * SharedK, true, true>(
                    args, scales, groups, m, n, k, stream);
        }
        else
        {
            if(k == 1536 && columns >= 65536)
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
            if(m >= 4 && ((k == 3072 && columns >= 131072) ||
                          ((k == 4096 || k == 6144) && columns >= 65536)))
                return launch_w4a8_compact_decode<C, 4, 4 * SharedK>(
                    args, scales, groups, m, n, k, stream);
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
        if(k >= 1536 && k % (2 * SharedK) == 0 && (m == 8 || (m == 4 && k <= 2048)))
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
        if(((m == 2 || m == 4) && k <= 2048) || (m == 8 && k > 1024))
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
        if(m == 32)
            return launch_w4a8_wasp<C, W4WaspPackedKTail<32, 2, 2>, true, true>(
                args, scales, groups, m, n, k, stream);
        if(m == 64)
            return launch_w4a8_wasp<C, W4WaspPackedKTail<64, 2, 4>, true, true>(
                args, scales, groups, m, n, k, stream);
        if(m == 128)
            return launch_w4a8_wasp<C, W4WaspPackedKTail<128, 2, 8>, true, true>(
                args, scales, groups, m, n, k, stream);
    }
    if(n >= 128 && k >= 1024 && n % 16 == 0 && k % 16 == 0 &&
       (n % 32 != 0 || k % SharedK != 0))
    {
        if(m == 2 || m == 4 || m == 8)
        {
            // Use the wider K load for complete K512 tiles. Only the
            // last, partial N block takes the masked fallback path.
            if(n % 32 != 0 && k % (4 * SharedK) == 0 && k <= 2048 && groups >= 128)
                return launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>,
                                                    4 * SharedK, true, true, false, true>(
                    args, scales, groups, m, n, k, stream);
            launch_w4a8_register_decode<C, W4a8Tile<1, 2, 1, 4>, SharedK, true, false, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 16)
        {
            launch_w4a8_wasp<C, W4WaspProblem<16, 1, 4, false, 1, true, false, true>, true, true>(
                args, scales, groups, m, n, k, stream);
            return;
        }
        if(m == 32)
        {
            using Problem = W4WaspPackedOutput<W4WaspProblem<32, 2, 4, false, 1, true, false, true>>;
            launch_w4a8_wasp<C, Problem, true, true>(args, scales, groups, m, n, k, stream);
            return;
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
