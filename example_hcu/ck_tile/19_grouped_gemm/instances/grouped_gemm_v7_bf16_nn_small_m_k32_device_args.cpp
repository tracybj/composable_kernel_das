// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Instance 5008: 64x128x32, four waves, two A slots and three B slots.
// Common nonragged/nonempty M<=256, G<=1024.
// K>=128, K%32==0. N%128==0; no column tail stores.
#include "grouped_gemm_v7_small_experiment_launch.hpp"

namespace {

struct GemmConfigV7SingleRow : GemmConfigV7SmallExperiment<1>
{
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7SmallMK32S2A3B<Problem,
                                                                     false,
                                                                     7168 / 32,
                                                                     true,
                                                                     false>;
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_single_row_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    const auto launch = [&](const void* chunk_args, int chunk_groups, std::uint64_t chunk_tiles) {
        return v7_small_experiment_launch::launch<GemmConfigV7SingleRow,
            Row, Row, Row, Bf16, Bf16, float, Bf16>(
            chunk_args, chunk_groups, chunk_tiles, tiles_per_group, stream);
    };
    if(groups == 24 || groups == 96)
    {
        // Two equal grids were faster for these group counts on the single-row path.
        const int chunk_groups = groups / 2;
        const std::uint64_t chunk_tiles = tiles / 2;
        const auto* group_args = static_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(args);
        const int first = launch(group_args, chunk_groups, chunk_tiles);
        if(first != 0)
            return first;
        return launch(group_args + chunk_groups, chunk_groups, chunk_tiles);
    }
    return launch(args, groups, tiles);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_k_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group,
    bool full_tile,
    int fixed_k) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(!full_tile && fixed_k == 7168)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 224>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    if(full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group, bool full_tile) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
                              Row,
                              Row,
                              Row,
                              ck_tile::bf16_t,
                              ck_tile::bf16_t,
                              float,
                              ck_tile::bf16_t>(device_args,
                                               group_count,
                                               tile_slots,
                                               tiles_per_group,
                                               stream);
}
