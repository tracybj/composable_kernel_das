// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_roofline_coop.hpp"

int launch_fp16_nn_coop_packed(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using ck_tile::fp16_nn_stream::PackedCooperative32;
    using ck_tile::fp16_nn_stream::launch_cooperative_kernel;
    switch(p.k.extent)
    {
    case 512:  return launch_cooperative_kernel<PackedCooperative32<4, 512>>(p, args, stream);
    case 768:  return launch_cooperative_kernel<PackedCooperative32<4, 768>>(p, args, stream);
    case 1536: return launch_cooperative_kernel<PackedCooperative32<4, 1536>>(p, args, stream);
    default:   return -1;
    }
}
