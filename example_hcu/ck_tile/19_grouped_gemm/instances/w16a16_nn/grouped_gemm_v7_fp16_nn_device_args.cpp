// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_swizzle_wasp_launch.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_splitk.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

namespace {
template <typename Config, bool FullTile>
int launch_decode_tile(const ck_tile::GroupedGemmProblem& problem,
                       void* args,
                       std::uint32_t num_cu,
                       hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    const int groups = problem.group_count;
    const auto tiles = static_cast<std::uint64_t>(ck_tile::grouped_gemm_v7_experiment_tile_bound(
        problem, Config::M_Tile, Config::N_Tile));
    const auto cu = static_cast<std::uint64_t>(num_cu > 0 ? num_cu : 80);
    const auto slots = (tiles + cu - 1) / cu * cu;
    const auto tpg = groups > ck_tile::kGroupedGemmV7ScalarScanMaxGroups
                         ? static_cast<ck_tile::index_t>(tiles / groups)
                         : 0;
    return v7_small_experiment_launch::launch<Config, Row, Row, Row, Half, Half, float, Half, FullTile>(
        args, groups, slots, tpg, stream);
}
template <int Stages>
struct Fp16ByteOffsetBConfig : GemmConfigV7Steady<0, Stages>
{
    static constexpr bool kTransposeMmac = false;
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7SmallMK32Pgr4<
        Problem, 128, false, Stages, 4, true, true, false>;
};

struct Fp16SingleRowConfig : GemmConfigV7SmallExperiment<1>
{
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7SmallMK32S2A3B<
        Problem, false, 7168 / 32, true, false>;
};

int launch_m64_k32_steady(const ck_tile::GroupedGemmProblem& problem,
                          void* args,
                          hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    const int groups = problem.group_count;
    const auto tpg = static_cast<ck_tile::index_t>(problem.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const auto k = problem.k.extent;
    if(problem.m.extent == 64)
    {
        if(k == 2048 && tpg == 8)
            return v7_steady_launch::launch<Fp16ByteOffsetBConfig<64>, Row, Row, Row, Half, Half, float, Half, true, 8, true>(
                args, groups, tiles, tpg, stream);
        if(k == 2048 && tpg == 12)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, Half, Half, float, Half, true, 12, true>(
                args, groups, tiles, tpg, stream);
        if(k == 512 && tpg == 16)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 16>, Row, Row, Row, Half, Half, float, Half, true, 16, true>(
                args, groups, tiles, tpg, stream);
        if(k == 768 && tpg == 16)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 24>, Row, Row, Row, Half, Half, float, Half, true, 16, true>(
                args, groups, tiles, tpg, stream);
        if(k == 1024 && tpg == 32)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 32>, Row, Row, Row, Half, Half, float, Half, true, 32, true>(
                args, groups, tiles, tpg, stream);
        if(k == 1536 && tpg == 24)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 48>, Row, Row, Row, Half, Half, float, Half, true, 24, true>(
                args, groups, tiles, tpg, stream);
        if(k == 1536 && tpg == 32)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 48>, Row, Row, Row, Half, Half, float, Half, true, 32, true>(
                args, groups, tiles, tpg, stream);
        if(k == 3072 && tpg == 24)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 96>, Row, Row, Row, Half, Half, float, Half, true, 24, true>(
                args, groups, tiles, tpg, stream);
        if(k == 4096 && tpg == 24)
            return v7_steady_launch::launch<GemmConfigV7Steady<0, 128>, Row, Row, Row, Half, Half, float, Half, true, 24, true>(
                args, groups, tiles, tpg, stream);
        switch(k)
        {
        case 512:  return v7_steady_launch::launch<GemmConfigV7Steady<0, 16>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 768:  return v7_steady_launch::launch<GemmConfigV7Steady<0, 24>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 1024: return v7_steady_launch::launch<GemmConfigV7Steady<0, 32>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 1536: return v7_steady_launch::launch<GemmConfigV7Steady<0, 48>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 2048: return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 3072: return v7_steady_launch::launch<GemmConfigV7Steady<0, 96>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 4096: return v7_steady_launch::launch<GemmConfigV7Steady<0, 128>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        default:   return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        }
    }
    switch(k)
    {
    case 512:  return v7_steady_launch::launch<GemmConfigV7Steady<0, 16>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 768:  return v7_steady_launch::launch<GemmConfigV7Steady<0, 24>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 1024: return v7_steady_launch::launch<GemmConfigV7Steady<0, 32>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 1536: return v7_steady_launch::launch<GemmConfigV7Steady<0, 48>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 2048: return v7_steady_launch::launch<GemmConfigV7Steady<0, 64>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 3072: return v7_steady_launch::launch<GemmConfigV7Steady<0, 96>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 4096: return v7_steady_launch::launch<GemmConfigV7Steady<0, 128>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    default:   return v7_steady_launch::launch<GemmConfigV7Steady<0>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    }
}

int launch_m128_k32_steady(const ck_tile::GroupedGemmProblem& problem,
                           void* args,
                           hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    const int groups = problem.group_count;
    const auto tpg = static_cast<ck_tile::index_t>(problem.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const auto k = problem.k.extent;
    if(tpg == 16 && k == 768)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, false, 4>, Row, Row, Row, Half, Half, float, Half, true, 16, true>(
            args, groups, tiles, tpg, stream);
    if(tpg == 12 && k == 2048)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, false, 4>, Row, Row, Row, Half, Half, float, Half, true, 12, true>(
            args, groups, tiles, tpg, stream);
    if((k == 1536 && groups <= 8) || (k == 2048 && tiles <= 64))
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<2, 0, 0, 0, 8, false, 4>, Row, Row, Row, Half, Half, float, Half, true>(
            args, groups, tiles, tpg, stream);
    if(tpg == 16)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>, Row, Row, Row, Half, Half, float, Half, true, 16, true>(
            args, groups, tiles, tpg, stream);
    if(tpg == 12)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>, Row, Row, Row, Half, Half, float, Half, true, 12, true>(
            args, groups, tiles, tpg, stream);
    if(tpg == 8 && k == 2048)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>, Row, Row, Row, Half, Half, float, Half, true, 8, true>(
            args, groups, tiles, tpg, stream);
    if(tpg == 24 && k == 3072)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5, 96>, Row, Row, Row, Half, Half, float, Half, true, 24, true>(
            args, groups, tiles, tpg, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<5>, Row, Row, Row, Half, Half, float, Half, true>(
        args, groups, tiles, tpg, stream);
}

int launch_small_m_k32_exact(const ck_tile::GroupedGemmProblem& problem,
                             void* args,
                             hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    const int groups = problem.group_count;
    const auto tpg = static_cast<ck_tile::index_t>(problem.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const auto m = problem.m.extent;
    const auto n = problem.n.extent;
    const auto k = problem.k.extent;
    if(k == 7168 && n == 6144 && m == 1 && (groups == 24 || groups == 48 || groups == 96))
    {
        const auto run_single = [&](const void* chunk_args, int chunk_groups, std::uint64_t chunk_tiles) {
            return v7_small_experiment_launch::launch<Fp16SingleRowConfig, Row, Row, Row, Half, Half, float, Half>(
                chunk_args, chunk_groups, chunk_tiles, tpg, stream);
        };
        if(groups == 24 || groups == 96)
        {
            const int chunk_groups = groups / 2;
            const auto chunk_tiles = tiles / 2;
            const auto* group_args = static_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(args);
            const int first = run_single(group_args, chunk_groups, chunk_tiles);
            if(first != 0)
                return first;
            return run_single(group_args + chunk_groups, chunk_groups, chunk_tiles);
        }
        return run_single(args, groups, tiles);
    }
    if(k == 7168 && n == 6144 && m == 2 && groups == 96)
    {
        constexpr int chunk_groups = 48;
        const auto chunk_tiles = static_cast<std::uint64_t>(chunk_groups) * static_cast<std::uint64_t>(tpg);
        const auto* group_args = static_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(args);
        const auto run_chunk = [&](const void* chunk_args) {
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 224>, Row, Row, Row, Half, Half, float, Half, false>(
                chunk_args, chunk_groups, chunk_tiles, tpg, stream);
        };
        const int first = run_chunk(group_args);
        if(first != 0)
            return first;
        return run_chunk(group_args + chunk_groups);
    }
    if(m < 64 && k >= 5120)
    {
        switch(k)
        {
        case 5120: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 160>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
        case 6144: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 192>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
        case 7168: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 224>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
        case 8192: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 256>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
        default:   break;
        }
    }
    if(m == 64)
    {
        if(tpg == 16 && k == 512)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 16>, Row, Row, Row, Half, Half, float, Half, true, 16, true>(
                args, groups, tiles, tpg, stream);
        if(tpg == 16 && k == 768)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 24>, Row, Row, Row, Half, Half, float, Half, true, 16, true>(
                args, groups, tiles, tpg, stream);
        switch(k)
        {
        case 512:  return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 16>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 768:  return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 24>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 1024: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 32>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        case 1536: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 48>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        default:   return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>, Row, Row, Row, Half, Half, float, Half, true>(args, groups, tiles, tpg, stream);
        }
    }
    if(tpg == 16 && k == 512)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 16>, Row, Row, Row, Half, Half, float, Half, false, 16, true>(
            args, groups, tiles, tpg, stream);
    if(tpg == 16 && k == 768)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 24>, Row, Row, Row, Half, Half, float, Half, false, 16, true>(
            args, groups, tiles, tpg, stream);
    switch(k)
    {
    case 512:  return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 16>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 768:  return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 24>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 1024: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 32>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    case 1536: return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 48>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    default:   return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>, Row, Row, Row, Half, Half, float, Half, false>(args, groups, tiles, tpg, stream);
    }
}

template <typename Config,
          bool FullTile,
          int FixedTilesPerGroup = 0,
          bool DrainRing = true>
int launch_steady_packed_fp16(const void* kargs_dev,
                              int group_count,
                              std::uint64_t tile_slots,
                              ck_tile::index_t tiles_per_group,
                              hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, Row, Row, Row, Half, Half, float, Half>::Problem;
    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using G = typename Pipeline::G;
    using Epilogue = ck_tile::GroupedGemmV7DecodePackedFp16Epilogue<
        G, typename Pipeline::AccTile, FullTile, DrainRing>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, Config::M_Warp * Config::N_Warp * 64, FixedTilesPerGroup, true, 0,
        Row, Row, Row, Half, Half, float, Half>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}

int launch_small_m_packed_epi(const ck_tile::GroupedGemmProblem& problem,
                              void* args,
                              hipStream_t stream)
{
    const int groups = problem.group_count;
    const auto tpg = static_cast<ck_tile::index_t>(problem.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const auto m = problem.m.extent;
    const auto k = problem.k.extent;
    if(m <= 32)
    {
        auto dispatch_m32 = [&](auto full_tag) -> int {
            constexpr bool full = decltype(full_tag)::value;
            if(k == 512 && tpg == 16)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 16>, full, 16, true>(args, groups, tiles, tpg, stream);
            if(k == 768 && tpg == 16)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 24>, full, 16, true>(args, groups, tiles, tpg, stream);
            if(k == 1024 && tpg == 32)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 32>, full, 32, true>(args, groups, tiles, tpg, stream);
            if(k == 1536 && tpg == 24)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 48>, full, 24, true>(args, groups, tiles, tpg, stream);
            if(k == 1536 && tpg == 32)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 48>, full, 32, true>(args, groups, tiles, tpg, stream);
            if(k == 2048 && tpg == 8)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 64>, full, 8, true>(args, groups, tiles, tpg, stream);
            if(k == 2048 && tpg == 12)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 64>, full, 12, true>(args, groups, tiles, tpg, stream);
            if(k == 2048 && tpg == 48)
                return launch_steady_packed_fp16<GemmConfigV7Steady<1, 64>, full, 48, true>(args, groups, tiles, tpg, stream);
            switch(k)
            {
            case 512:  return launch_steady_packed_fp16<GemmConfigV7Steady<1, 16>, full>(args, groups, tiles, tpg, stream);
            case 768:  return launch_steady_packed_fp16<GemmConfigV7Steady<1, 24>, full>(args, groups, tiles, tpg, stream);
            case 1024: return launch_steady_packed_fp16<GemmConfigV7Steady<1, 32>, full>(args, groups, tiles, tpg, stream);
            case 1536: return launch_steady_packed_fp16<GemmConfigV7Steady<1, 48>, full>(args, groups, tiles, tpg, stream);
            case 2048: return launch_steady_packed_fp16<GemmConfigV7Steady<1, 64>, full>(args, groups, tiles, tpg, stream);
            default:   return launch_steady_packed_fp16<GemmConfigV7Steady<1>, full>(args, groups, tiles, tpg, stream);
            }
        };
        if(m == 32)
            return dispatch_m32(std::true_type{});
        return dispatch_m32(std::false_type{});
    }
    if(m == 64)
    {
        if(k == 2048 && tpg == 8)
            return launch_steady_packed_fp16<Fp16ByteOffsetBConfig<64>, true, 8, false>(args, groups, tiles, tpg, stream);
        if(k == 2048 && tpg == 12)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 64>, true, 12, false>(args, groups, tiles, tpg, stream);
        if(k == 512 && tpg == 16)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 16>, true, 16, false>(args, groups, tiles, tpg, stream);
        if(k == 768 && tpg == 16)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 24>, true, 16, false>(args, groups, tiles, tpg, stream);
        if(k == 1024 && tpg == 32)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 32>, true, 32, false>(args, groups, tiles, tpg, stream);
        if(k == 1536 && tpg == 24)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 48>, true, 24, false>(args, groups, tiles, tpg, stream);
        if(k == 1536 && tpg == 32)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 48>, true, 32, false>(args, groups, tiles, tpg, stream);
        if(k == 3072 && tpg == 24)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 96>, true, 24, false>(args, groups, tiles, tpg, stream);
        if(k == 4096 && tpg == 24)
            return launch_steady_packed_fp16<GemmConfigV7Steady<0, 128>, true, 24, false>(args, groups, tiles, tpg, stream);
        switch(k)
        {
        case 512:  return launch_steady_packed_fp16<GemmConfigV7Steady<0, 16>, true, 0, false>(args, groups, tiles, tpg, stream);
        case 768:  return launch_steady_packed_fp16<GemmConfigV7Steady<0, 24>, true, 0, false>(args, groups, tiles, tpg, stream);
        case 1024: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 32>, true, 0, false>(args, groups, tiles, tpg, stream);
        case 1536: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 48>, true, 0, false>(args, groups, tiles, tpg, stream);
        case 2048: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 64>, true, 0, false>(args, groups, tiles, tpg, stream);
        case 3072: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 96>, true, 0, false>(args, groups, tiles, tpg, stream);
        case 4096: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 128>, true, 0, false>(args, groups, tiles, tpg, stream);
        default:   return launch_steady_packed_fp16<GemmConfigV7Steady<0>, true, 0, true>(args, groups, tiles, tpg, stream);
        }
    }
    switch(k)
    {
    case 512:  return launch_steady_packed_fp16<GemmConfigV7Steady<0, 16>, false, 0, true>(args, groups, tiles, tpg, stream);
    case 768:  return launch_steady_packed_fp16<GemmConfigV7Steady<0, 24>, false, 0, true>(args, groups, tiles, tpg, stream);
    case 1024: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 32>, false, 0, true>(args, groups, tiles, tpg, stream);
    case 1536: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 48>, false, 0, true>(args, groups, tiles, tpg, stream);
    case 2048: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 64>, false, 0, true>(args, groups, tiles, tpg, stream);
    case 3072: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 96>, false, 0, true>(args, groups, tiles, tpg, stream);
    case 4096: return launch_steady_packed_fp16<GemmConfigV7Steady<0, 128>, false, 0, true>(args, groups, tiles, tpg, stream);
    default:   return launch_steady_packed_fp16<GemmConfigV7Steady<0>, false, 0, true>(args, groups, tiles, tpg, stream);
    }
}

using CoopGroupKernelArg = ck_tile::UniversalGemmKernelArgs<1, 1, 0>;

template <int Rows, int Depth, int FixedStages = 0, int FixedLda = 0, int FixedLdb = 0>
struct Fp16CoopPackedSchedule
{
    using G = ck_tile::decode_nn_cooperative::Geometry<Rows, 32, Depth, 4>;
    static constexpr int kBlockSize = 256;
    static constexpr int kLdsBytes = G::LdsBytes;
    static constexpr int kMinOccupancy = (kLdsBytes <= 32768) ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const CoopGroupKernelArg& d, int tile, int)
    {
        ck_tile::decode_nn_mainline::Params p{
            reinterpret_cast<const uint16_t*>(d.as_ptr[0]),
            reinterpret_cast<const uint16_t*>(d.bs_ptr[0]),
            reinterpret_cast<uint16_t*>(d.e_ptr),
            d.M, d.N, d.K, d.stride_As[0], d.stride_Bs[0], d.stride_E, tile * 128};
        ck_tile::decode_nn_cooperative::run<
            Rows, 32, Depth, true, true, 4, false, FixedStages, FixedLda, FixedLdb,
            ck_tile::half_t, true>(p);
    }
};

template <int Rows, int Depth, int FixedTilesPerGroup = 0>
int launch_coop_packed_k(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg, int k)
{
    switch(k)
    {
    case 512:  return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<Rows, Depth, 16>, FixedTilesPerGroup>(args, groups, stream, tiles, tpg);
    case 768:  return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<Rows, Depth, 24>, FixedTilesPerGroup>(args, groups, stream, tiles, tpg);
    case 1024: return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<Rows, Depth, 32>, FixedTilesPerGroup>(args, groups, stream, tiles, tpg);
    case 1536: return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<Rows, Depth, 48>, FixedTilesPerGroup>(args, groups, stream, tiles, tpg);
    case 2048: return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<Rows, Depth, 64>, FixedTilesPerGroup>(args, groups, stream, tiles, tpg);
    default:   return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<Rows, Depth, 0>, FixedTilesPerGroup>(args, groups, stream, tiles, tpg);
    }
}

int launch_coop_k32_packed(const ck_tile::GroupedGemmProblem& problem,
                           void* args,
                           hipStream_t stream)
{
    const int groups = problem.group_count;
    const int tpg = static_cast<int>(problem.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const int m = static_cast<int>(problem.m.extent);
    const int k = static_cast<int>(problem.k.extent);
    if(m <= 16)
    {
        if(tpg == 16)
            return launch_coop_packed_k<1, 3, 16>(args, groups, stream, tiles, tpg, k);
        return launch_coop_packed_k<1, 3, 0>(args, groups, stream, tiles, tpg, k);
    }
    if(m <= 32)
    {
        if(tpg == 8 && k == 2048)
            return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<2, 3, 64, 2048, 1024>, 8>(
                args, groups, stream, tiles, tpg);
        if(tpg == 12 && k == 2048)
            return ck_tile::launch_bf16_nn_decode_grid<Fp16CoopPackedSchedule<2, 3, 64, 2048, 1536>, 12>(
                args, groups, stream, tiles, tpg);
        if(tpg == 16)
            return launch_coop_packed_k<2, 3, 16>(args, groups, stream, tiles, tpg, k);
        if(tpg == 24)
            return launch_coop_packed_k<2, 3, 24>(args, groups, stream, tiles, tpg, k);
        if(tpg == 32)
            return launch_coop_packed_k<2, 3, 32>(args, groups, stream, tiles, tpg, k);
        return launch_coop_packed_k<2, 3, 0>(args, groups, stream, tiles, tpg, k);
    }
    if(tpg == 16)
        return launch_coop_packed_k<4, 4, 16>(args, groups, stream, tiles, tpg, k);
    if(tpg == 24)
        return launch_coop_packed_k<4, 4, 24>(args, groups, stream, tiles, tpg, k);
    if(tpg == 32)
        return launch_coop_packed_k<4, 4, 32>(args, groups, stream, tiles, tpg, k);
    return launch_coop_packed_k<4, 4, 0>(args, groups, stream, tiles, tpg, k);
}

template <int FixedStages = 0,
          int FixedTilesPerGroup = 0,
          bool SingleMTile = true,
          int FixedNTiles = 0>
int launch_tail128_packed_fp16(const void* kargs_dev,
                               int group_count,
                               std::uint64_t tile_slots,
                               ck_tile::index_t tiles_per_group,
                               hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    using Config = GemmConfigV7Tail128;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, Row, Row, Row, Half, Half, float, Half>::Problem;
    using Pipeline = ck_tile::GemmPipelineV7Tail128<Problem, 128, FixedStages, false>;
    using G = typename Pipeline::G;
    using Epilogue = ck_tile::GroupedGemmV7DecodePackedFp16Epilogue<
        G, typename Pipeline::AccTile, true, true>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, 256, FixedTilesPerGroup, SingleMTile, FixedNTiles,
        Row, Row, Row, Half, Half, float, Half>(
        kargs_dev, group_count, tile_slots, tiles_per_group, stream);
}

int launch_m128_packed_tail(const ck_tile::GroupedGemmProblem& problem,
                            void* args,
                            hipStream_t stream)
{
    const int groups = problem.group_count;
    const auto m_tiles = static_cast<ck_tile::index_t>(problem.m.extent / 128);
    const auto n_tiles = static_cast<ck_tile::index_t>(problem.n.extent / 128);
    const auto tpg = m_tiles * n_tiles;
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const auto k = problem.k.extent;
    if(m_tiles == 2)
    {
        if(n_tiles == 2 && k == 512)
            return launch_tail128_packed_fp16<32, 4, false, 2>(args, groups, tiles, tpg, stream);
        return launch_tail128_packed_fp16<0, 0, false, 0>(args, groups, tiles, tpg, stream);
    }
    if(tpg == 2 && k == 512)
        return launch_tail128_packed_fp16<32, 2, true, 0>(args, groups, tiles, tpg, stream);
    if(tpg == 16 && k == 512)
        return launch_tail128_packed_fp16<32, 16, true, 0>(args, groups, tiles, tpg, stream);
    if(tpg == 16 && k == 768)
        return launch_tail128_packed_fp16<48, 16, true, 0>(args, groups, tiles, tpg, stream);
    if(tpg == 24 && k == 1536)
        return launch_tail128_packed_fp16<96, 24, true, 0>(args, groups, tiles, tpg, stream);
    if(tpg == 32 && k == 1536)
        return launch_tail128_packed_fp16<96, 32, true, 0>(args, groups, tiles, tpg, stream);
    switch(k)
    {
    case 512:  return launch_tail128_packed_fp16<32, 0, true, 0>(args, groups, tiles, tpg, stream);
    case 768:  return launch_tail128_packed_fp16<48, 0, true, 0>(args, groups, tiles, tpg, stream);
    case 1024: return launch_tail128_packed_fp16<64, 0, true, 0>(args, groups, tiles, tpg, stream);
    case 1536: return launch_tail128_packed_fp16<96, 0, true, 0>(args, groups, tiles, tpg, stream);
    case 2048: return launch_tail128_packed_fp16<128, 0, true, 0>(args, groups, tiles, tpg, stream);
    default:   return launch_tail128_packed_fp16<0, 0, true, 0>(args, groups, tiles, tpg, stream);
    }
}

template <int Rows, bool VectorA, int FixedIters, bool FullTile>
struct Fp16SplitKN64Schedule
{
    static constexpr int kBlockSize = 256;
    static constexpr int kLdsBytes = 32768;
    static constexpr int kMinOccupancy = 2;

    CK_TILE_DEVICE static void run_tile(const CoopGroupKernelArg& d, int tile, int)
    {
        ck_tile::decode_nn_splitk::Params p{
            reinterpret_cast<const uint16_t*>(d.as_ptr[0]),
            reinterpret_cast<const uint16_t*>(d.bs_ptr[0]),
            reinterpret_cast<uint16_t*>(d.e_ptr),
            d.M, d.N, d.K, d.stride_As[0], d.stride_Bs[0], d.stride_E, 0, tile * 64};
        ck_tile::decode_nn_splitk::run<
            Rows, 4, 1, false, VectorA, 4, false, FixedIters, FullTile, ck_tile::half_t>(p);
    }
};

template <int Rows, bool VectorA, int FixedIters, bool FullTile, int FixedTpg = 0>
int launch_splitk_n64_tpg(void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg)
{
    return ck_tile::launch_bf16_nn_decode_grid<
        Fp16SplitKN64Schedule<Rows, VectorA, FixedIters, FullTile>, FixedTpg>(
        args, groups, stream, tiles, tpg);
}

template <int Rows, bool VectorA, int FixedIters, bool FullTile>
int dispatch_splitk_n64_tpg(void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg)
{
    switch(tpg)
    {
    case 32: return launch_splitk_n64_tpg<Rows, VectorA, FixedIters, FullTile, 32>(args, groups, stream, tiles, tpg);
    case 48: return launch_splitk_n64_tpg<Rows, VectorA, FixedIters, FullTile, 48>(args, groups, stream, tiles, tpg);
    case 64: return launch_splitk_n64_tpg<Rows, VectorA, FixedIters, FullTile, 64>(args, groups, stream, tiles, tpg);
    default: return launch_splitk_n64_tpg<Rows, VectorA, FixedIters, FullTile, 0>(args, groups, stream, tiles, tpg);
    }
}

template <int Rows, bool VectorA, bool FullTile>
int dispatch_splitk_n64_k(void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg, int k)
{
    switch(k)
    {
    case 512:  return dispatch_splitk_n64_tpg<Rows, VectorA, 8, FullTile>(args, groups, stream, tiles, tpg);
    case 768:  return dispatch_splitk_n64_tpg<Rows, VectorA, 12, FullTile>(args, groups, stream, tiles, tpg);
    case 1024: return dispatch_splitk_n64_tpg<Rows, VectorA, 16, FullTile>(args, groups, stream, tiles, tpg);
    case 1536: return dispatch_splitk_n64_tpg<Rows, VectorA, 24, FullTile>(args, groups, stream, tiles, tpg);
    case 2048: return dispatch_splitk_n64_tpg<Rows, VectorA, 32, FullTile>(args, groups, stream, tiles, tpg);
    default:   return dispatch_splitk_n64_tpg<Rows, VectorA, 0, FullTile>(args, groups, stream, tiles, tpg);
    }
}

int launch_splitk_n64_mmac(const ck_tile::GroupedGemmProblem& problem,
                           void* args,
                           hipStream_t stream)
{
    const int groups = problem.group_count;
    const int tpg = static_cast<int>(problem.n.extent / 64);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const int m = static_cast<int>(problem.m.extent);
    const int k = static_cast<int>(problem.k.extent);
    if(m <= 16)
    {
        if(m == 16)
            return dispatch_splitk_n64_k<1, false, true>(args, groups, stream, tiles, tpg, k);
        return dispatch_splitk_n64_k<1, false, false>(args, groups, stream, tiles, tpg, k);
    }
    if(m <= 32)
    {
        if(m == 32)
            return dispatch_splitk_n64_k<2, true, true>(args, groups, stream, tiles, tpg, k);
        return dispatch_splitk_n64_k<2, true, false>(args, groups, stream, tiles, tpg, k);
    }
    if(m == 64)
        return dispatch_splitk_n64_k<4, true, true>(args, groups, stream, tiles, tpg, k);
    return dispatch_splitk_n64_k<4, true, false>(args, groups, stream, tiles, tpg, k);
}

template <int Depth, bool SlcB, int FixedStages>
struct Fp16CoopDirectSchedule
{
    using G = ck_tile::decode_nn_cooperative::Geometry<1, 32, Depth, 4>;
    static constexpr int kBlockSize = 256;
    static constexpr int kLdsBytes = G::LdsBytes;
    static constexpr int kMinOccupancy = (kLdsBytes <= 32768) ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const CoopGroupKernelArg& d, int tile, int)
    {
        ck_tile::decode_nn_mainline::Params p{
            reinterpret_cast<const uint16_t*>(d.as_ptr[0]),
            reinterpret_cast<const uint16_t*>(d.bs_ptr[0]),
            reinterpret_cast<uint16_t*>(d.e_ptr),
            d.M, d.N, d.K, d.stride_As[0], d.stride_Bs[0], d.stride_E, tile * 128};
        ck_tile::decode_nn_cooperative::run<
            1, 32, Depth, true, SlcB, 4, true, FixedStages, 0, 0, ck_tile::half_t, false>(p);
    }
};

template <int Depth, int FixedStages, int FixedTpg = 0>
int launch_coop_direct_tpg(void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg)
{
    return ck_tile::launch_bf16_nn_decode_grid<
        Fp16CoopDirectSchedule<Depth, true, FixedStages>, FixedTpg>(
        args, groups, stream, tiles, tpg);
}

template <int Depth, int FixedStages>
int dispatch_coop_direct_tpg(void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg)
{
    if constexpr(Depth == 6)
    {
        switch(tpg)
        {
        case 48: return launch_coop_direct_tpg<6, FixedStages, 48>(args, groups, stream, tiles, tpg);
        case 56: return launch_coop_direct_tpg<6, FixedStages, 56>(args, groups, stream, tiles, tpg);
        case 64: return launch_coop_direct_tpg<6, FixedStages, 64>(args, groups, stream, tiles, tpg);
        default: return launch_coop_direct_tpg<6, FixedStages, 0>(args, groups, stream, tiles, tpg);
        }
    }
    switch(tpg)
    {
    case 16: return launch_coop_direct_tpg<3, FixedStages, 16>(args, groups, stream, tiles, tpg);
    case 24: return launch_coop_direct_tpg<3, FixedStages, 24>(args, groups, stream, tiles, tpg);
    case 32: return launch_coop_direct_tpg<3, FixedStages, 32>(args, groups, stream, tiles, tpg);
    default: return launch_coop_direct_tpg<3, FixedStages, 0>(args, groups, stream, tiles, tpg);
    }
}

int launch_coop_direct(const ck_tile::GroupedGemmProblem& problem,
                       void* args,
                       hipStream_t stream)
{
    const int groups = problem.group_count;
    const int tpg = static_cast<int>(problem.n.extent / 128);
    const auto tiles = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(tpg);
    const int k = static_cast<int>(problem.k.extent);
    if(k >= 5120)
    {
        switch(k)
        {
        case 5120: return dispatch_coop_direct_tpg<6, 160>(args, groups, stream, tiles, tpg);
        case 6144: return dispatch_coop_direct_tpg<6, 192>(args, groups, stream, tiles, tpg);
        case 7168: return dispatch_coop_direct_tpg<6, 224>(args, groups, stream, tiles, tpg);
        case 8192: return dispatch_coop_direct_tpg<6, 256>(args, groups, stream, tiles, tpg);
        default:   return dispatch_coop_direct_tpg<6, 0>(args, groups, stream, tiles, tpg);
        }
    }
    switch(k)
    {
    case 512:  return dispatch_coop_direct_tpg<3, 16>(args, groups, stream, tiles, tpg);
    case 768:  return dispatch_coop_direct_tpg<3, 24>(args, groups, stream, tiles, tpg);
    case 1024: return dispatch_coop_direct_tpg<3, 32>(args, groups, stream, tiles, tpg);
    case 1536: return dispatch_coop_direct_tpg<3, 48>(args, groups, stream, tiles, tpg);
    case 2048: return dispatch_coop_direct_tpg<3, 64>(args, groups, stream, tiles, tpg);
    default:   return dispatch_coop_direct_tpg<3, 0>(args, groups, stream, tiles, tpg);
    }
}

} // namespace

int launch_fp16_nn_v7(const ck_tile::GroupedGemmProblem& problem,
                      ck_tile::GroupedGemmInstanceId id,
                      void* args,
                      std::uint32_t num_cu,
                      hipStream_t stream)
{
    using Id = ck_tile::GroupedGemmInstanceId;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    const int groups = problem.group_count;
    if(id == Id::fp16_nn_rect_k16_w8)
        return launch_decode_tile<GemmConfigV7SmallExperiment<6>, true>(problem, args, num_cu, stream);
    if(id == Id::fp16_nn_m64_k32_pgr4)
    {
        if(problem.m.extent == 64)
            return launch_decode_tile<GemmConfigV7Steady<0>, true>(problem, args, num_cu, stream);
        return launch_decode_tile<GemmConfigV7Steady<0>, false>(problem, args, num_cu, stream);
    }
    if(id == Id::fp16_nn_m128_k32_pgr4)
        return launch_decode_tile<GemmConfigV7SmallExperiment<5>, true>(problem, args, num_cu, stream);
    if(id == Id::fp16_nn_m64_k32_steady)
        return launch_m64_k32_steady(problem, args, stream);
    if(id == Id::fp16_nn_m128_k32_steady)
        return launch_m128_k32_steady(problem, args, stream);
    if(id == Id::fp16_nn_small_m_k32_exact)
        return launch_small_m_k32_exact(problem, args, stream);
    if(id == Id::fp16_nn_small_m_packed_epi)
        return launch_small_m_packed_epi(problem, args, stream);
    if(id == Id::fp16_nn_coop_k32_packed)
        return launch_coop_k32_packed(problem, args, stream);
    if(id == Id::fp16_nn_m128_packed_tail)
        return launch_m128_packed_tail(problem, args, stream);
    if(id == Id::fp16_nn_splitk_n64_mmac)
        return launch_splitk_n64_mmac(problem, args, stream);
    if(id == Id::fp16_nn_coop_direct)
        return launch_coop_direct(problem, args, stream);
    if(id == Id::v7_fp16_nn_tail256)
    {
        const auto tiles = ck_tile::grouped_gemm_v7_experiment_tile_bound(problem, 128, 256);
        const auto tiles_per_group = static_cast<ck_tile::index_t>(tiles / groups);
        if(problem.m.extent % 128 == 0 && problem.n.extent % 256 == 0)
            return v7_tail256_launch::launch<GemmConfigV7Tail256, Row, Row, Row, Half, Half,
                                             float, Half, true>(args, groups, tiles, tiles_per_group, stream);
        return v7_tail256_launch::launch<GemmConfigV7Tail256, Row, Row, Row, Half, Half,
                                         float, Half>(args, groups, tiles, tiles_per_group, stream);
    }
    if(id == Id::v7_fp16_nn_small_m_k32)
    {
        const auto slots = v7_small_m_launch::block_id_range(problem, num_cu, 128);
        const auto tpg = v7_small_m_launch::tiles_per_group(problem, 128);
        using Config = GemmConfigV7SmallExperiment<1>;
        if(problem.m.extent % 64 == 0)
            return v7_small_experiment_launch::launch<Config, Row, Row, Row, Half, Half, float,
                                                      Half, true>(args, groups, slots, tpg, stream);
        return v7_small_experiment_launch::launch<Config, Row, Row, Row, Half, Half, float,
                                                  Half>(args, groups, slots, tpg, stream);
    }

    const auto slots = v7_uniform_launch::block_id_range(problem, num_cu);
    const auto tpg = v7_uniform_launch::tiles_per_group(problem);
    if(id == Id::v7_fp16_nn_long_k64)
    {
        const auto spec = v7_swizzle_launch::select_v7_nn_wasp_swizzle_spec(
            problem.m.extent, problem.n.extent, num_cu);
        return v7_wasp_nn_launch::launch<false, 1, Half>(
            args, groups, slots, tpg, v7_swizzle_launch::pack_v7_nn_swizzle_spec(spec), stream);
    }
    if(id == Id::v7_fp16_nn_swizzle_noslc)
    {
        const auto spec = v7_swizzle_launch::select_v7_nn_swizzle_spec(
            problem.m.extent, problem.n.extent, problem.k.extent, num_cu);
        return v7_swizzle_launch::launch<true, Half>(
            args, groups, slots, tpg, v7_swizzle_launch::pack_v7_nn_swizzle_spec(spec), stream);
    }
    if(id == Id::v7_fp16_nn_uniform)
    {
        using Config = GemmConfigV7Uniform<Half, CK_TILE_PIPELINE_COMPUTE_V7>;
        return v7_uniform_launch::launch<Config, Row, Row, Row, Half, Half, float, Half>(
            args, groups, slots, tpg, stream);
    }
    return -1;
}

int launch_fp16_nn_singlerow(const ck_tile::GroupedGemmProblem& p,
                             ck_tile::GroupedGemmInstanceId id,
                             void* args,
                             hipStream_t stream)
{
    if(id != ck_tile::GroupedGemmInstanceId::fp16_nn_single_k7168)
        return -1;

    using Row  = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    const auto columns = static_cast<ck_tile::index_t>(p.n.extent / 128);
    const auto tiles   = static_cast<std::uint64_t>(p.group_count) * columns;
    return v7_small_experiment_launch::launch<Fp16SingleRowConfig, Row, Row, Row, Half, Half, float, Half>(
        args, p.group_count, tiles, columns, stream);
}

int launch_fp16_nn_chunk(const ck_tile::GroupedGemmProblem& p,
                         ck_tile::GroupedGemmInstanceId id,
                         void* args,
                         hipStream_t stream)
{
    using Id  = ck_tile::GroupedGemmInstanceId;
    int chunk = 0;
    Id inner  = Id::fp16_nn_small_m_k32_exact;
    if(id == Id::fp16_nn_chunk8)
        chunk = 8;
    if(id == Id::fp16_nn_chunk16)
        chunk = 16;
    if(chunk == 0)
        return -1;
    const int groups = p.group_count;
    auto* descs      = static_cast<ck_tile::GemmTransKernelArgImpl<0>*>(args);
    auto part        = p;
    for(int first = 0; first < groups; first += chunk)
    {
        part.group_count = std::min(chunk, groups - first);
        const int status = launch_fp16_nn_v7(part, inner, descs + first, 0, stream);
        if(status)
            return status;
    }
    return 0;
}
