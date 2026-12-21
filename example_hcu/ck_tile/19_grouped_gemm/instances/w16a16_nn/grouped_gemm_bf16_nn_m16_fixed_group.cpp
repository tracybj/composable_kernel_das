// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_m16_nwaves.hpp"

namespace {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};

template <bool CompactA>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Tagged = std::conditional_t<CompactA,ck_tile::M16SingleAWaveProblem<Problem>,Problem>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M16NWavesSchedule<Tagged, 24>>;
    using Store = ck_tile::M16NWavesStore<typename Pipeline::AccTile>;
    constexpr int tpg = 2048 / Config::N_Tile;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, tpg, true, 0,
        Row, Row, Row, Bf16, Bf16, float, Bf16>(
        args, p.group_count, static_cast<std::uint64_t>(p.group_count) * tpg, tpg, stream);
}
} // namespace

int launch_bf16_nn_m16_fixed_group(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                                   void* args, hipStream_t stream)
{
    if(id == ck_tile::Bf16M16CompactAId)
        return launch<true>(p,args,stream);
    return launch<false>(p,args,stream);
}
