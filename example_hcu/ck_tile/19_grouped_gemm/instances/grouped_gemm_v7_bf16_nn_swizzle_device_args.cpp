// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
// Default-off runtime-parameterized 2D tile swizzle V7 BF16 NN instances (7040=SLC, 7041=NoSLC).
#include "grouped_gemm_v7_swizzle_launch.hpp"

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_swizzle_device_args(
    void* args,
    int groups,
    std::uint32_t,
    hipStream_t stream,
    std::uint64_t slots,
    ck_tile::index_t tiles_per_group,
    std::uint32_t packed_spec,
    int no_slc)
{
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups ||
       slots == 0 || tiles_per_group < 0 || (no_slc != 0 && no_slc != 1))
    {
        return -1;
    }
    return no_slc != 0
               ? v7_swizzle_launch::launch<true>(
                     args, groups, slots, tiles_per_group, packed_spec, stream)
               : v7_swizzle_launch::launch<false>(
                     args, groups, slots, tiles_per_group, packed_spec, stream);
}
