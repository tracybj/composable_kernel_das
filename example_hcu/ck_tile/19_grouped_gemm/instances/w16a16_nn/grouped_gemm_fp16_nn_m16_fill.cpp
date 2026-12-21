// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_fp16_nn_m16_fill.hpp"

namespace {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};

template <int Stages, int Variant>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t num_cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Half, Half, float, Half>::Problem;
    using Tagged = ck_tile::Fp16M16FillProblem<Problem, Variant>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::Fp16M16NWavesSchedule<Tagged, Stages>>;
    using Acc = typename Pipeline::AccTile;
    using Store = ck_tile::Fp16M16ShortKStore<Acc, Stages, true>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, 0, false, 0, Row, Row, Row, Half, Half, float, Half>(
        args, p.group_count, v7_small_m_launch::block_id_range(p, num_cu, Config::N_Tile),
        v7_small_m_launch::tiles_per_group(p, Config::N_Tile), stream);
}

template <int Variant>
int dispatch(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t num_cu, hipStream_t stream)
{
    return p.k.extent == 512 ? launch<16, Variant>(p, args, num_cu, stream)
                             : launch<24, Variant>(p, args, num_cu, stream);
}
} // namespace

int launch_fp16_nn_m16_fill(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                            void* args, std::uint32_t num_cu, hipStream_t stream)
{
    if(id == ck_tile::GroupedGemmInstanceId::fp16_nn_m16_prime_b)
        return dispatch<0>(p, args, num_cu, stream);
    return dispatch<1>(p, args, num_cu, stream);
}
