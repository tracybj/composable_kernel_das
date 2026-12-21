// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

// Instantiate the K32 small-M path at the loop counts missing from the
// existing BF16 launcher. The 7168 and dynamic-K paths already exist.
namespace {
template <int K, bool Full, int FixedTiles = 0>
int fixed(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using B = ck_tile::bf16_t;
    using Config = GemmConfigV7SmallExperiment<1, K / 32>;
    const auto tpg = static_cast<ck_tile::index_t>(p.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(p.group_count) * tpg;
    return v7_small_experiment_launch::launch<Config, Row, Row, Row, B, B, float, B,
                                             Full, FixedTiles, FixedTiles != 0>(
        args, p.group_count, tiles, tpg, stream);
}

template <bool Full>
int short_k(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.k.extent)
    {
    case 512: return p.n.extent == 2048 ? fixed<512, Full, 16>(p, args, stream)
                                       : fixed<512, Full>(p, args, stream);
    case 768: return p.n.extent == 2048 ? fixed<768, Full, 16>(p, args, stream)
                                       : fixed<768, Full>(p, args, stream);
    case 1024: return fixed<1024, Full>(p, args, stream);
    case 1536: return fixed<1536, Full>(p, args, stream);
    default: return -1;
    }
}
} // namespace

int launch_bf16_nn_fixed_k32(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    if(p.m.extent == 64)
        return short_k<true>(p, args, stream);
    switch(p.k.extent)
    {
    case 5120: return fixed<5120, false>(p, args, stream);
    case 6144: return fixed<6144, false>(p, args, stream);
    case 8192: return fixed<8192, false>(p, args, stream);
    default: return short_k<false>(p, args, stream);
    }
}
