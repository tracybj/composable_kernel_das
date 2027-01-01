// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/epilogue/w4a8_int8_nt_epilogue.hpp"
#include "ck_tile/ops/group_gemm/kernel/w4a8_int8_nt_dot_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/w4a8_int8_nt_wasp_adapter.hpp"
#include "ck_tile/ops/group_gemm/kernel/w4a8_int8_nt_wave_kparts_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/w4a8_int8_nt_wideb_xpose_kernel.hpp"

#include <type_traits>

namespace ck_tile {

template <bool BF>
using W4a8OutputType = std::conditional_t<BF, bf16_t, half_t>;

template <bool BF, class P, bool VectorEpilogue = true, bool AllowPackedTail = false>
int launch_w4a8_wasp_instance(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using C          = W4a8OutputType<BF>;
    const auto tiles = ((m - 1) / P::BM + 1) * ((n - 1) / P::BN + 1);
    const dim3 grid(tiles, 1, groups);
    grouped_w4a8_nt_wasp_kernel<C, P, VectorEpilogue, AllowPackedTail>
        <<<grid, P::Threads, 0, stream>>>(
            static_cast<const W4a8KernelArgs*>(args),
            static_cast<const W4a8ScaleArgs*>(scales),
            n,
            k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF,
          int BM,
          int WavesN,
          int KParts,
          int N16Tiles,
          int BK,
          int SubK,
          bool MaskRows,
          bool AllowPackedTail,
          bool MaskNTail,
          int BOverlapMode,
          int XposeOpt       = 0,
          int SchedMode      = 0,
          int EarlyBChunks   = 0,
          bool SwizzleABytes = false,
          int FixedStages    = 0,
          int OutputRows     = 16>
int launch_w4a8_wideb_instance(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using C          = W4a8OutputType<BF>;
    constexpr int BN = WavesN * 16 * N16Tiles;
    const dim3 grid((n - 1) / BN + 1, (m - 1) / BM + 1, groups);
    static_assert(BOverlapMode != 6 || FixedStages > 0);
    static_assert(FixedStages == 0 || BOverlapMode == 1 || BOverlapMode == 5 || BOverlapMode == 6 ||
                  BOverlapMode == 9);
    if((OutputRows < 16 && m > OutputRows) ||
       (BOverlapMode == 11 && (k <= 4 * BK || k > 5 * BK)) ||
       (FixedStages > 0 && k != w4a8_wideb_fixed_k(BK, KParts, FixedStages, AllowPackedTail)))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    grouped_w4a8_nt_wideb_xpose_kernel<C,
                                       BM,
                                       WavesN,
                                       KParts,
                                       N16Tiles,
                                       BK,
                                       SubK,
                                       MaskRows,
                                       AllowPackedTail,
                                       MaskNTail,
                                       BOverlapMode,
                                       XposeOpt,
                                       SchedMode,
                                       EarlyBChunks,
                                       SwizzleABytes,
                                       FixedStages,
                                       OutputRows>
        <<<grid, WavesN * KParts * W4a8WaveSize, 0, stream>>>(
            static_cast<const W4a8KernelArgs*>(args),
            static_cast<const W4a8ScaleArgs*>(scales),
            n,
            k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

// Fixed waves must cover exactly the requested number of rounds. Only
// packed-tail kernels can mask missing fragments in the final round.
constexpr bool w4a8_wave_stages_match(int k, int round_k, int stages, bool packed_tail)
{
    if(stages == 0)
        return true;
    if(packed_tail)
        return k > 0 && k % 16 == 0 && (k - 1) / round_k == stages - 1;
    return k == round_k * stages;
}

template <bool BF,
          int BM,
          int KParts,
          int N16Tiles,
          int BK,
          bool MaskRows,
          bool AllowPackedTail,
          bool MaskNTail = false,
          bool ParallelReduce = false,
          int StagesPerWave = 0,
          int OutputRows = 16>
int launch_w4a8_wave_kparts_instance(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using C          = W4a8OutputType<BF>;
    constexpr int BN = 16 * N16Tiles;
    const dim3 grid((n - 1) / BN + 1, (m - 1) / BM + 1, groups);
    if(!w4a8_wave_stages_match(k, BK * KParts, StagesPerWave, AllowPackedTail))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    grouped_w4a8_nt_wave_kparts_kernel<C, BM, KParts, N16Tiles, BK, MaskRows, AllowPackedTail,
                                       MaskNTail, ParallelReduce, StagesPerWave, OutputRows>
        <<<grid, KParts * W4a8WaveSize, 0, stream>>>(
            static_cast<const W4a8KernelArgs*>(args),
            static_cast<const W4a8ScaleArgs*>(scales),
            n,
            k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF,
          typename Tile,
          int KTile            = W4a8SharedK,
          bool ParallelReduce  = false,
          bool CoalescedWeight = false,
          bool AllowPackedTail = false,
          bool AllowNTail      = false,
          int CompactM         = 0>
int launch_register_decode(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    // The unmasked kernel always loads KTile elements, including on the
    // last pass. Also guard direct instance launches that bypass selection.
    if(!AllowPackedTail && k % KTile != 0)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    using C = W4a8OutputType<BF>;
    const dim3 grid((AllowPackedTail || AllowNTail) ? (n - 1) / Tile::BlockN + 1 : n / Tile::BlockN,
                    (m - 1) / Tile::BlockM + 1,
                    groups);
    grouped_w4a8_nt_k_tile_kernel<C,
                                  Tile,
                                  true,
                                  true,
                                  KTile,
                                  ParallelReduce,
                                  CoalescedWeight,
                                  AllowPackedTail,
                                  CompactM,
                                  AllowNTail>
        <<<grid, Tile::BlockWaves * W4a8WaveSize, 0, stream>>>(
            static_cast<const W4a8KernelArgs*>(args),
            static_cast<const W4a8ScaleArgs*>(scales),
            n,
            k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, int NTiles, int KTile, int CompactM>
int launch_compact_decode(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using Tile = W4a8Tile<1, NTiles, 1, 8, 8>;
    return launch_register_decode<BF, Tile, KTile, true, true, false, false, CompactM>(
        args, scales, groups, m, n, k, stream);
}

template <bool BF, int KLanes, int Waves>
int launch_one_row(
    const void* args, const void* scales, int groups, int, int n, int k, hipStream_t stream)
{
    using C               = W4a8OutputType<BF>;
    constexpr int Columns = W4a8WaveSize * Waves / KLanes;
    const dim3 grid((n - 1) / Columns + 1, 1, groups);
    w4a8_dot_one_row_kernel<C, KLanes, Waves><<<grid, W4a8WaveSize * Waves, 0, stream>>>(
        static_cast<const W4a8KernelArgs*>(args),
        static_cast<const W4a8ScaleArgs*>(scales),
        n,
        k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, int KLanes, int Waves, int UnrollFactor>
int launch_one_row_step16(
    const void* args, const void* scales, int groups, int, int n, int k, hipStream_t stream)
{
    using C               = W4a8OutputType<BF>;
    constexpr int Columns = W4a8WaveSize * Waves / KLanes;
    const dim3 grid((n - 1) / Columns + 1, 1, groups);
    w4a8_dot_one_row_step16_kernel<C, KLanes, Waves, UnrollFactor>
        <<<grid, W4a8WaveSize * Waves, 0, stream>>>(static_cast<const W4a8KernelArgs*>(args),
                                                    static_cast<const W4a8ScaleArgs*>(scales),
                                                    n,
                                                    k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, int KLanes, int Rows = 1>
int launch_dot(
    const void* args, const void* scales, int groups, int, int n, int k, hipStream_t stream)
{
    using C            = W4a8OutputType<BF>;
    constexpr int Cols = W4a8WaveSize * W4a8WavesPerBlock / KLanes;
    const dim3 grid((n - 1) / Cols + 1, 1, groups);
    grouped_w4a8_nt_dot_kernel<C, KLanes, Rows><<<grid, W4a8WavesPerBlock * W4a8WaveSize, 0, stream>>>(
        static_cast<const W4a8KernelArgs*>(args),
        static_cast<const W4a8ScaleArgs*>(scales),
        n,
        k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, typename Tile, bool DirectWeight>
int launch_k_tile(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using C = W4a8OutputType<BF>;
    const dim3 grid((n - 1) / Tile::BlockN + 1, (m - 1) / Tile::BlockM + 1, groups);
    grouped_w4a8_nt_k_tile_kernel<C, Tile, DirectWeight>
        <<<grid, W4a8WavesPerBlock * W4a8WaveSize, 0, stream>>>(
            static_cast<const W4a8KernelArgs*>(args),
            static_cast<const W4a8ScaleArgs*>(scales),
            n,
            k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, int MTiles, int NTiles, int WavesN>
int launch_tiled(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using C    = W4a8OutputType<BF>;
    using Tile = W4a8Tile<MTiles, NTiles, WavesN>;
    const dim3 grid((n - 1) / Tile::BlockN + 1, (m - 1) / Tile::BlockM + 1, groups);
    grouped_w4a8_nt_tiled_kernel<C, MTiles, NTiles, WavesN>
        <<<grid, W4a8WavesPerBlock * W4a8WaveSize, 0, stream>>>(
            static_cast<const W4a8KernelArgs*>(args),
            static_cast<const W4a8ScaleArgs*>(scales),
            n,
            k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF>
int launch_fallback_elem(
    const void* args, const void* scales, int groups, int m, int n, int k, hipStream_t stream)
{
    using C = W4a8OutputType<BF>;
    const dim3 grid((n - 1) / W4a8FallbackBlockN + 1, (m - 1) / W4a8Mmac::kM + 1, groups);
    grouped_w4a8_nt_kernel<C><<<grid, W4a8WavesPerBlock * W4a8WaveSize, 0, stream>>>(
        static_cast<const W4a8KernelArgs*>(args),
        static_cast<const W4a8ScaleArgs*>(scales),
        n,
        k);
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

} // namespace ck_tile
