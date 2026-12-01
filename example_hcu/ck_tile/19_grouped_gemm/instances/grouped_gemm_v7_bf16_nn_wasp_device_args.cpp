// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Default-off 768-thread DepthU=64 warp-specialized BF16 NN instances (7050=NoSLC, 7051=SLC).
#include "grouped_gemm_v7_wasp_nn_launch.hpp"

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_wasp_k64_device_args(
    void* args,
    int groups,
    std::uint32_t,
    hipStream_t stream,
    std::uint64_t slots,
    ck_tile::index_t tiles_per_group,
    std::uint32_t packed_spec,
    int a_slc)
{
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups ||
       slots == 0 || tiles_per_group < 0 || (a_slc != 0 && a_slc != 1))
    {
        return -1;
    }
    return a_slc != 0
               ? v7_wasp_nn_launch::launch<true, 1>(
                     args, groups, slots, tiles_per_group, packed_spec, stream)
               : v7_wasp_nn_launch::launch<false, 1>(
                     args, groups, slots, tiles_per_group, packed_spec, stream);
}
