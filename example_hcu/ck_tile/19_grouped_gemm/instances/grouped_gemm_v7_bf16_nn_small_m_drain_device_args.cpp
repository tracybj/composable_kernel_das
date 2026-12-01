// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Experimental instance 5007: 64x128x16.drain, four waves, four LDS stages.
// Common nonragged/nonempty M<=256, G<=1024, K<=4096.
// K>=64, K%16==0. N%128==0; no column tail stores.
#include "grouped_gemm_v7_small_experiment_launch.hpp"

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_k_device_args(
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
    if(full_tile) {
        if(fixed_k == 512 && tile_slots / group_count == 16)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
                    device_args, group_count, tile_slots, tiles_per_group, stream);
        if(fixed_k == 768) {
            if(tile_slots / group_count == 16)
                return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0, 48>,
                    Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
                        device_args, group_count, tile_slots, tiles_per_group, stream);
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0, 48>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                    device_args, group_count, tile_slots, tiles_per_group, stream);
        }
        if(fixed_k == 1024)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0, 64>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                    device_args, group_count, tile_slots, tiles_per_group, stream);
        if(fixed_k == 1536)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0, 96>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                    device_args, group_count, tile_slots, tiles_per_group, stream);
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_device_args(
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
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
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
