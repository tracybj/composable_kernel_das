// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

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

template <int WaveMTiles, int WaveNTiles, int WavesN>
struct W4a8Tile
{
    static constexpr int WaveM = WaveMTiles * Mmac::kM;
    static constexpr int WaveN = WaveNTiles * Mmac::kN;
    static constexpr int BlockM = WaveM * (WavesPerBlock / WavesN);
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
constexpr int SharedK = 128;

template <typename C>
__global__ void grouped_w4a8_nt_lds(const Args* args, const Scales* scales, int common_n, int common_k)
{
    constexpr int MTiles = 2, NTiles = 4, WavesN = 2;
    using Tile = SharedTile;
    constexpr int KTile = SharedK;
    constexpr int AStride = KTile;
    constexpr int BStride = KTile / 2;
    using Vec = ck_tile::ext_vector_t<uint32_t, 4>;
    constexpr int Threads = WavesPerBlock * WaveSize;
    alignas(16) __shared__ int8_t a_lds[Tile::BlockM][AStride];
    alignas(16) __shared__ uint8_t b_lds[Tile::BlockN][BStride];

    const auto& arg = args[blockIdx.z].group_karg;
    const int block_m = blockIdx.y * Tile::BlockM;
    const int block_n = blockIdx.x * Tile::BlockN;
    if(block_m >= arg.M || arg.N != common_n || arg.K != common_k)
        return;
    const int tid = threadIdx.x;
    const int wave = tid / WaveSize;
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
    const bool aligned = ((reinterpret_cast<uintptr_t>(a) |
                           reinterpret_cast<uintptr_t>(b) |
                           static_cast<uintptr_t>(stride_a) |
                           static_cast<uintptr_t>(stride_b)) & 15u) == 0;
    if(!aligned || block_m + Tile::BlockM > arg.M || block_n + Tile::BlockN > arg.N)
    {
        if(first_m < arg.M && first_n < arg.N)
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
    static_assert(Tile::BlockM * AVectors % Threads == 0);
    static_assert(Tile::BlockN * BVectors % Threads == 0);
    // XOR the 16-byte vector index with row bits so neighboring MMAC lanes
    // access different banks, while keeping each cooperative store aligned.
    const auto lds_offset = [](int index, int row, int vectors) {
        return (((index >> 4) ^ (row & (vectors - 1))) << 4) | (index & 15);
    };
    const int input_m = local_m + lane % Mmac::kAMLane;
    const int input_n = local_n + lane % Mmac::kBNLane;
    const int lane_k = lane / Mmac::kAMLane * Mmac::kABKPerLane;
    Mmac::CVecType acc[MTiles][NTiles]{};
    for(int kb = 0; kb < common_k; kb += KTile)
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
        __syncthreads(); // All four waves consume the same staged tile.
        #pragma unroll
        for(int k = 0; k < KTile; k += Mmac::kK)
        {
            Mmac::AVecType av[MTiles];
            #pragma unroll
            for(int i = 0; i < MTiles; ++i)
                __builtin_memcpy(&av[i],
                    __builtin_assume_aligned(&a_lds[input_m + i * Mmac::kM][lds_offset(k + lane_k, input_m + i * Mmac::kM, AVectors)], 8),
                    sizeof(av[i]));
            #pragma unroll
            for(int j = 0; j < NTiles; ++j)
            {
                uint32_t packed;
                __builtin_memcpy(&packed,
                    __builtin_assume_aligned(&b_lds[input_n + j * Mmac::kN][lds_offset((k + lane_k) / 2, input_n + j * Mmac::kN, BVectors)], 4),
                    sizeof(packed));
                const auto bv = unpack_packed_weight(packed);
                #pragma unroll
                for(int i = 0; i < MTiles; ++i)
                    MmacTransC{}(acc[i][j], av[i], bv);
            }
        }
        __syncthreads(); // Wait until every wave has finished before overwriting LDS.
    }
    store_w4a8_tile<C, false>(arg, scale, acc, first_m, first_n, lane);
}

template <typename C>
void launch_w4a8_nt(const Args* args, const Scales* scales, int groups, int m, int n, int k,
                    hipStream_t stream)
{
    if(k % Mmac::kABKPerLane != 0)
    {
        const dim3 grid((n - 1) / BlockN + 1, (m - 1) / Mmac::kM + 1, groups);
        grouped_w4a8_nt<C><<<grid, WavesPerBlock * WaveSize, 0, stream>>>(args, scales, n, k);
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
    else if(k % SharedK == 0 && m >= SharedTile::BlockM && n >= SharedTile::BlockN)
    {
        const dim3 grid((n - 1) / SharedTile::BlockN + 1,
                        (m - 1) / SharedTile::BlockM + 1,
                        groups);
        grouped_w4a8_nt_lds<C><<<grid, WavesPerBlock * WaveSize, 0, stream>>>(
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
