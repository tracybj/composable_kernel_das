// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace {
using Half = ck_tile::half_t;
using Row  = ck_tile::tensor_layout::gemm::RowMajor;

struct SingleConfig : GemmConfigV7SmallExperiment<1>
{
    template <typename Problem>
    using ExperimentPipeline =
        ck_tile::GemmPipelineV7SmallMK32S2A3B<Problem, false, 7168 / 32, true, false>;
};

int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto columns = static_cast<ck_tile::index_t>(p.n.extent / 128);
    const auto tiles   = static_cast<std::uint64_t>(p.group_count) * columns;
    return v7_small_experiment_launch::launch<SingleConfig, Row, Row, Row, Half, Half, float, Half>(
        args, p.group_count, tiles, columns, stream);
}
} // namespace

int launch_fp16_nn_singlerow(const ck_tile::GroupedGemmProblem& p,
                             ck_tile::GroupedGemmInstanceId id,
                             void* args,
                             hipStream_t stream)
{
    using Id = ck_tile::GroupedGemmInstanceId;
    if(id == Id::fp16_nn_single_k7168)
        return launch(p, args, stream);
    return -1;
}
