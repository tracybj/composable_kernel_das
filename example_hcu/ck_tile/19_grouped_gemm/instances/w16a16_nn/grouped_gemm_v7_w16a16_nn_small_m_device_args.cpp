// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "grouped_gemm_bf16_nn_candidates.hpp"

namespace v7_tu_0 {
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

namespace v7_tu_1 {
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

namespace v7_tu_2 {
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

namespace v7_tu_3 {
// P6f independent experimental instance 5015; attribute contract in selector.

namespace {
template <int Stages, bool TransposeMmac = false>
struct ByteOffsetBConfig : GemmConfigV7Steady<0, Stages>
{
    static constexpr bool kTransposeMmac = TransposeMmac;
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7SmallMK32Pgr4<
        Problem, 128, false, Stages, 4, /*ByteOffsetB=*/true, /*WaitBeforeMmac=*/true, TransposeMmac>;
};
} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_steady_packed_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles, ck_tile::index_t tpg)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    return v7_steady_launch::launch<ByteOffsetBConfig<128>,
        Row, Row, Row, Bf16, Bf16, float, Bf16, true, 0, false, true>(
            args, groups, tiles, tpg, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_transposed_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles, ck_tile::index_t tpg)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    return v7_steady_launch::launch<ByteOffsetBConfig<64, /*TransposeMmac=*/true>,
        Row, Row, Row, Bf16, Bf16, float, Bf16, true, 8, true>(
            args, groups, tiles, tpg, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k16_steady_tpg_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int fixed_tpg, int fixed_k)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(fixed_tpg == -12 && fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false, 12, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == -1 && fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == 8 && fixed_k == 2048)
        return v7_steady_launch::launch<ByteOffsetBConfig<64>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 8, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == 12 && fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 12, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_tpg == 12)
        return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 12, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_k == 1536)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 48>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_k == 2048)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_k == 3072)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 96>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
            args, groups, tiles, tiles_per_group, stream);
    if(fixed_k == 4096)
        return v7_steady_launch::launch<GemmConfigV7Steady<0, 128>, Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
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

namespace v7_tu_4 {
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

namespace {

template <int Rows>
struct GemmConfigV7ResidentA : GemmConfigV7SmallExperiment<6>
{
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7M128N256K16W8<Problem,
                                                                    false,
                                                                    7168 / 16,
                                                                    false,
                                                                    Rows>;
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_resident_a_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    return v7_small_experiment_launch::launch<GemmConfigV7ResidentA<2>,
        Row, Row, Row, Bf16, Bf16, float, Bf16>(args, groups, tiles, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_128x256_k16_w8_opt_device_args(
    void* device_args, int group_count, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tile_slots, ck_tile::index_t tiles_per_group,
    bool full_tile, int fixed_k, bool slc_b, bool m_le32) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if (fixed_k == 7168 && !full_tile) {
        if (m_le32)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6, 448, 0, 0, 4, false, 2, false, true>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
                    device_args, group_count, tile_slots, tiles_per_group, stream);
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6, 448, 0, 0, 4, false, 2, false, false>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (fixed_k == 1536 && full_tile && slc_b) {
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6, 96, 0, 0, 4, false, 2, true, false>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    if (full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<6>,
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

namespace {
using Bf16  = ck_tile::bf16_t;
using Half  = ck_tile::half_t;
using Row   = ck_tile::tensor_layout::gemm::RowMajor;
using Index = ck_tile::index_t;
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <class T, class Config>
using ProblemFor = typename ck_tile_v7_launch_detail::
    V7ProblemOf<Config, Row, Row, Row, T, T, float, T>::Problem;

template <class Grouped, bool Rotate>
struct UniformGrid
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* arg) const
    {
        const auto* descs = reinterpret_cast<const typename Grouped::TransKernelArg*>(
            ck_tile::cast_pointer_to_generic_address_space(arg));
        const Index group  = blockIdx.y;
        const Index groups = gridDim.y;
        Index n_tile       = blockIdx.x;
        // Shift each group by five column tiles. This is a permutation of its output.
        if constexpr(Rotate)
            n_tile = (blockIdx.x + 5u * blockIdx.y) % gridDim.x;
        const auto& d = descs[group].group_karg;
        Grouped{}.Run(d,
                      ck_tile::make_tuple(static_cast<Index>(blockIdx.z), n_tile),
                      0,
                      group,
                      groups,
                      false,
                      0,
                      1);
    }
};

template <class T, bool Rotate, class Config, class Pipe, class Epi>
int grid_launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Shape = typename ck_tile_v7_launch_detail::
        V7ProblemOf<Config, Row, Row, Row, T, T, float, T>::Shape;
    using Part             = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape,
                                                                        Config::TileParitionerGroupNum,
                                                                        Config::TileParitionerM01>;
    using Grouped          = ck_tile::GroupedGemmKernel<Part, Pipe, Epi>;
    constexpr auto threads = Pipe::BlockSize;
    const auto n           = static_cast<unsigned>(p.n.extent / Config::N_Tile);
    const auto g           = static_cast<unsigned>(p.group_count);
    const auto mt = static_cast<unsigned>((p.m.extent + Config::M_Tile - 1) / Config::M_Tile);
    const dim3 grid(n, g, mt);
    const auto kernel = ck_tile::make_kernel<threads, Config::kBlockPerCu>(
        UniformGrid<Grouped, Rotate>{},
        grid,
        dim3(threads),
        Grouped::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

using WideConfig = GemmConfigV7SmallExperiment<6>;

template <int Rows, int K, bool Trim, bool Resident>
struct Geometry : ck_tile::V7RectK16W8Geometry<128, 256, Resident ? 1 : 0>
{
    using Base = ck_tile::V7RectK16W8Geometry<128, 256, Resident ? 1 : 0>;
    static_assert((Rows == 1 || Rows == 2) && K % 512 == 0);
    static constexpr int kResidentK        = K;
    static constexpr int kResidentRowBytes = K * 2;
    static constexpr bool kTrimResidentM   = Trim;
    static constexpr int end = Base::kResidentBase + (Resident ? Rows * kResidentRowBytes : 0);
    // At 2 x 8192 the buffer fills 64 KiB. Inactive lanes may read row
    // zero because the predicated store never writes these rows.
    static constexpr bool kUsesZeroRow = Resident && end + 32 <= 65536;
    static constexpr int kZeroBase     = kUsesZeroRow ? end : Base::kResidentBase;
    static constexpr int kLdsBytes     = end + (kUsesZeroRow ? 32 : 0);
    static_assert(kLdsBytes <= 65536);
};

template <class G>
struct ResidentProblem : ProblemFor<Bf16, WideConfig>
{
    using RectGeometry = G;
};

template <int Rows, int K, bool Resident, bool Trim, bool SlcB, bool Rotate = false>
int tile(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Problem  = ResidentProblem<Geometry<Rows, K, Trim, Resident>>;
    using Schedule = ck_tile::Bf16NNScheduleV7RectK16W8<Problem, false, SlcB, K / 16, true,
                                                        Resident ? Rows : 0>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<Schedule>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<Bf16,
                                                               typename Pipeline::AccTile,
                                                               typename Pipeline::G,
                                                               false>;
    return grid_launch<Bf16, Rotate, WideConfig, Pipeline, Epilogue>(p, args, stream);
}

template <int Rows, int K>
int dispatch(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
             void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_resident;
    constexpr bool slc = K == 5120;
    if(id == TrimNoSlc)
        return tile<Rows, K, true, true, false>(p, args, stream);
    if constexpr(K == 5120)
        if(id == Rotate)
            return tile<Rows, K, true, true, true, true>(p, args, stream);
    if(id == Stream)
        return tile<Rows, K, false, false, slc>(p, args, stream);
    if(id == StreamTrim)
        return tile<Rows, K, false, true, slc>(p, args, stream);
    if(id == FullResident)
        return tile<Rows, K, true, false, slc>(p, args, stream);
    if(id == TrimSlc)
        return tile<Rows, K, true, true, true>(p, args, stream);
    return -1;
}
} // namespace

int launch_bf16_resident(const ck_tile::GroupedGemmProblem& p,
                         ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    if(!ck_tile::bf16_resident::supports(id, p))
        return -1;
    if(p.k.extent == 5120)
        return dispatch<1, 5120>(p, id, args, stream);
    if(p.k.extent == 7168)
        return dispatch<1, 7168>(p, id, args, stream);
    if(p.m.extent == 2)
        return dispatch<2, 8192>(p, id, args, stream);
    return dispatch<1, 8192>(p, id, args, stream);
}

namespace {
template <int Columns, int Waves, int Stages>
struct SteadyConfig : GemmConfigV7Steady<0, Stages, Waves>
{
    static constexpr int N_Tile = Columns;
};

template <int Columns, int Waves, int Stages, bool SlcB, bool WaitBeforeMmac, bool FullTile>
int steady_tile(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Config   = SteadyConfig<Columns, Waves, Stages>;
    using Pipeline = ck_tile::GemmPipelineV7SmallMK32Pgr4<ProblemFor<Half, Config>,
                                                          Columns,
                                                          SlcB,
                                                          Stages,
                                                          Waves,
                                                          false,
                                                          WaitBeforeMmac>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<Half,
                                                               typename Pipeline::AccTile,
                                                               typename Pipeline::G,
                                                               FullTile>;
    return grid_launch<Half, false, Config, Pipeline, Epilogue>(p, args, stream);
}

struct Fp16WideConfig : GemmConfigV7SmallM<128>
{
    static constexpr int M_Tile = 128, N_Tile = 256, M_Warp = 2, N_Warp = 4, kBlockPerCu = 1;
};
// The resident pitch includes the last partial 1 KiB stripe. A full 64 KiB
// allocation uses row zero for inactive MMAC lanes; the predicated epilogue
// observes only actual rows.
template <int Rows, int K, bool Trim>
struct ResidentGeometry : ck_tile::V7RectK16W8Geometry<128, 256, 1>
{
    static constexpr int kResidentK        = K;
    static constexpr int kResidentRowBytes = ((K * 2 + 1023) / 1024) * 1024;
    static constexpr bool kTrimResidentM   = Trim;
    static constexpr int end               = kResidentBase + Rows * kResidentRowBytes;
    static constexpr bool kUsesZeroRow     = end + 32 <= 65536;
    static constexpr int kZeroBase         = kUsesZeroRow ? end : kResidentBase;
    static constexpr int kLdsBytes         = end + (kUsesZeroRow ? 32 : 0);
    static_assert(kLdsBytes <= 65536);
};

template <int Rows, int K, bool Trim, bool SlcB, bool Rotate>
int resident_tile(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Geometry = ResidentGeometry<Rows, K, Trim>;
    using Schedule = ck_tile::Bf16NNScheduleV7RectK16W8<ProblemFor<Half, Fp16WideConfig>,
                                                        false,
                                                        SlcB,
                                                        K / 16,
                                                        true,
                                                        Rows,
                                                        Geometry>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<Schedule>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<Half,
                                                               typename Pipeline::AccTile,
                                                               typename Pipeline::G,
                                                               false>;
    return grid_launch<Half, Rotate, Fp16WideConfig, Pipeline, Epilogue>(p, args, stream);
}
} // namespace

int launch_fp16_nn_native(const ck_tile::GroupedGemmProblem& p,
                          ck_tile::GroupedGemmInstanceId id,
                          void* args,
                          hipStream_t stream)
{
    using Id = ck_tile::GroupedGemmInstanceId;
    if(id == Id::fp16_nn_steady_wait)
    {
        if(p.m.extent == 32 && p.k.extent == 768)
            return steady_tile<128, 4, 24, false, true, false>(p, args, stream);
        if(p.m.extent == 64 && p.k.extent == 2048)
            return steady_tile<128, 4, 64, false, true, true>(p, args, stream);
    }
    if(id == Id::fp16_nn_steady_w8)
    {
        if(p.m.extent == 32 && p.k.extent == 1536)
            return steady_tile<128, 8, 48, false, false, false>(p, args, stream);
        if(p.m.extent == 32 && p.k.extent == 2048)
            return steady_tile<128, 8, 64, false, false, false>(p, args, stream);
    }
    if(id == Id::fp16_nn_resident_noslc)
    {
        if(p.m.extent == 1 && p.k.extent == 7168)
            return resident_tile<1, 7168, true, false, false>(p, args, stream);
        if(p.m.extent == 1 && p.k.extent == 8192)
            return resident_tile<1, 8192, true, false, false>(p, args, stream);
        if(p.m.extent == 2 && p.k.extent == 8192)
            return resident_tile<2, 8192, true, false, false>(p, args, stream);
    }
    if(id == Id::fp16_nn_resident_rotate)
    {
        if(p.m.extent == 1 && p.k.extent == 5120)
            return resident_tile<1, 5120, true, true, true>(p, args, stream);
    }
    return -1;
}
