// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_m16_short_k.hpp"

namespace {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};

template <bool Compact>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t num_cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Tagged = std::conditional_t<Compact, ck_tile::M16SingleAWaveProblem<Problem>, Problem>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M16NWavesSchedule<Tagged, 16>>;
    using Acc = typename Pipeline::AccTile;
    using Store = std::conditional_t<Compact, ck_tile::M16ShortKStore<Acc, 16, false>,
                                     ck_tile::M16NWavesStore<Acc>>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, 0, false, 0, Row, Row, Row, Bf16, Bf16, float, Bf16>(
        args, p.group_count, v7_small_m_launch::block_id_range(p, num_cu, Config::N_Tile),
        v7_small_m_launch::tiles_per_group(p, Config::N_Tile), stream);
}
} // namespace

int launch_bf16_nn_m16_short_k(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                               void* args, std::uint32_t num_cu, hipStream_t stream)
{
    if(id == ck_tile::Bf16M16ShortKId)
        return launch<false>(p, args, num_cu, stream);
    return launch<true>(p, args, num_cu, stream);
}
