// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_m16_nwaves.hpp"

namespace {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};
} // namespace

int launch_bf16_nn_m16_scan_panel(const ck_tile::GroupedGemmProblem& p, void* args,
                                  std::uint32_t num_cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Tagged = ck_tile::M16FixedBStrideProblem<Problem>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M16NWavesSchedule<Tagged, 24>>;
    using Store = ck_tile::M16NWavesStore<typename Pipeline::AccTile>;
    auto slots = v7_small_m_launch::block_id_range(p, num_cu, Config::N_Tile);
    auto tiles = v7_small_m_launch::tiles_per_group(p, Config::N_Tile);
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, 0, false, 0,
        Row, Row, Row, Bf16, Bf16, float, Bf16>(args, p.group_count, slots, tiles, stream);
}
