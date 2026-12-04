// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

// --- grouped_gemm_v7_bf16_nn_small_m128_device_args.cpp ---
namespace v7_tu_0 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Experimental instance 5003: 64x128x16, four waves, four stages.
// Selector contract: bf16 NN gfx936, common non-ragged M<=256, 64<=K<=4096,
// K%16==0, N%128==0, nonempty groups. No column tail stores.

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m128_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_m_launch::launch<GemmConfigV7SmallM<128>,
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
} // namespace v7_tu_0

// --- grouped_gemm_v7_bf16_nn_small_m64_device_args.cpp ---
namespace v7_tu_1 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Experimental instance 5004: 64x64x16, four waves, four stages.
// Selector contract: bf16 NN gfx936, common non-ragged M<=256, 64<=K<=4096,
// K%16==0, N%64==0, nonempty groups. No column tail stores.

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m64_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_m_launch::launch<GemmConfigV7SmallM<64>,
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
} // namespace v7_tu_1

// --- grouped_gemm_v7_bf16_nn_small_m_noslc_device_args.cpp ---
namespace v7_tu_2 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// P6f independent experimental instance 5017; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_noslc_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_cache_launch::launch<GemmConfigV7SmallCache,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_2

// --- grouped_gemm_v7_bf16_nn_small_m_k16_steady_device_args.cpp ---
namespace v7_tu_3 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// P6f independent experimental instance 5015; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_tpg_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int fixed_tpg, int fixed_k)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(fixed_tpg == -12 && fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false, 12, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == -1 && fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == 8 && fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 8, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == 12)
        return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 12, true>(
            args, groups, tiles, tiles_per_group, stream);
    return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
        args, groups, tiles, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_steady_launch::launch<GemmConfigV7Steady<0>,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_3

// --- grouped_gemm_v7_bf16_nn_small_m_square128_device_args.cpp ---
namespace v7_tu_4 {
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Experimental instance 5009: 128x128x16, four waves, four LDS stages.
// Common nonragged/nonempty M<=256, G<=1024, K<=4096.
// K>=64, K%16==0. N%128==0; no column tail stores.

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_square128_k_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group,
    int fixed_k,
    bool full_tile,
    int fixed_tpg) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if (fixed_k == 512 && full_tile && group_count == 64 && tile_slots / group_count == 4) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8>,
                                  Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 4, false, 2>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_k == 768) {
        if (full_tile && fixed_tpg == 16) {
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8>,
                                      Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
        }
        if (full_tile) {
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8>,
                                      Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
        }
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8>,
                                  Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_k > 768)
    {
        if (full_tile && fixed_tpg == 16)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 4>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
        if (full_tile)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 4>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 4>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (full_tile && fixed_tpg == 16) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, true>,
                                  Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (full_tile) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, true>,
                                  Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, true>,
                              Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_square128_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 4>,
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

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_k_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group, int fixed_k) {
    (void)num_cu;
    (void)fixed_k;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<4>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_fulltile_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<4>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x64_k32_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<4>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_tpg_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group, int fixed_tpg, int fixed_k) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if (fixed_tpg == -1 && fixed_k == 4096) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_tpg == 16 && fixed_k == 768) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, false, 4>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_tpg == 12 && fixed_k == 2048) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, false, 4>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 12, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_tpg == 16) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_tpg == 12) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 12, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_tpg == 8 && fixed_k == 2048) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 8, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if ((fixed_k == 1536 && group_count <= 8) ||
        (fixed_k == 2048 && tile_slots <= 64)) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, false, 4>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_fulltile_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x128_k32_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group, bool full_tile) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
        device_args, group_count, tile_slots, tiles_per_group, stream);
}

} // namespace v7_tu_4
