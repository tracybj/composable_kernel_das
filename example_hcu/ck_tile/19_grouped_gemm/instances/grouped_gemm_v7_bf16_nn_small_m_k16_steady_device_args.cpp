// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// P6f independent experimental instance 5015; attribute contract in selector.
#include "grouped_gemm_v7_steady_launch.hpp"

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
