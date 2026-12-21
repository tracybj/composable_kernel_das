// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_fp16_nn_m16_nwaves.hpp"

namespace {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};
} // namespace

int launch_fp16_nn_m16_scan_panel(const ck_tile::GroupedGemmProblem& p, void* args,
                                  std::uint32_t num_cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Half, Half, float, Half>::Problem;
    using Tagged = ck_tile::Fp16M16FixedBStrideProblem<Problem>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::Fp16M16NWavesSchedule<Tagged, 24>>;
    using Store = ck_tile::Fp16M16NWavesStore<typename Pipeline::AccTile>;
    auto slots = v7_small_m_launch::block_id_range(p, num_cu, Config::N_Tile);
    auto tiles = v7_small_m_launch::tiles_per_group(p, Config::N_Tile);
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, 0, false, 0,
        Row, Row, Row, Half, Half, float, Half>(args, p.group_count, slots, tiles, stream);
}
