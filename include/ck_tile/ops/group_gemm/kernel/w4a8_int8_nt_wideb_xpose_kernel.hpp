// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w4a8_int8_nt_wideb_xpose_pipeline.hpp"

namespace ck_tile {

template <typename C,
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
__global__ __launch_bounds__(WavesN * KParts * W4a8WaveSize) void grouped_w4a8_nt_wideb_xpose_kernel(
    const W4a8KernelArgs* args, const W4a8ScaleArgs* scales, int n, int k)
{
    w4a8_wideb_xpose_run<C,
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
                         OutputRows>(args, scales, n, k);
}

} // namespace ck_tile
