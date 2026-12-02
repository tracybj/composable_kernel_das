// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_v7_small_m_launch.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_small_m_k32.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_small_m_k32_decode.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_small_m_k16_decode.hpp"
template <int Kind, int FixedStages = 0, int FixedLda = 0, int FixedLdb = 0, int Waves = 4, bool EarlyB = false, bool SlcB = false, bool NarrowM = false>
struct GemmConfigV7SmallExperiment : GemmConfigV7SmallM<128>
{
    // K32 4-stage 128x128 & 128x256x16 8-wave occupy 48-64KB LDS (1 CTA/CU); others occupy <=32KB (2 CTAs/CU).
    static constexpr ck_tile::index_t M_Tile = (Kind == 0 || Kind == 2 || Kind == 4 || Kind == 5 || Kind == 6) ? 128 : 64;
    static constexpr ck_tile::index_t N_Tile = (Kind == 3) ? 64 : ((Kind == 6) ? 256 : 128);
    static constexpr ck_tile::index_t M_Warp = (Kind == 0 || (Kind == 2 && Waves == 8)) ? 4 : 2;
    static constexpr ck_tile::index_t N_Warp = (Kind == 0) ? 1 : ((Kind == 6) ? 4 : 2);
    static constexpr int kBlockPerCu = (Kind == 5 || Kind == 6) ? 1 : 2;
    template <typename Problem>
    using ExperimentPipeline = std::conditional_t<Kind == 1,
        ck_tile::GemmPipelineV7SmallMK32S2A3B<Problem, false, FixedStages>,
        std::conditional_t<Kind == 2, ck_tile::GemmPipelineV7M128K32S2<Problem, false, FixedStages, Waves, EarlyB>,
        std::conditional_t<Kind == 3, ck_tile::GemmPipelineV7SmallMK32<Problem, 64>,
        std::conditional_t<Kind == 4, ck_tile::GemmPipelineV7Square128Pgr4<Problem, 128>,
        std::conditional_t<Kind == 5, ck_tile::GemmPipelineV7M128K32<Problem, 128, false, FixedLda, FixedLdb, FixedStages>,
        std::conditional_t<Kind == 6, ck_tile::GemmPipelineV7M128N256K16W8<Problem, SlcB, FixedStages, NarrowM>,
                           ck_tile::GemmPipelineV7M128N128K16Miwt8x2<Problem, 128, false, FixedStages>>>>>>>;
};
namespace v7_small_experiment_launch {
template <typename Config,
          typename ALayout,
          typename BLayout,
          typename CLayout,
          typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          bool FullTile = false,
          int FixedTilesPerGroup = 0,
          bool SingleMTile = false,
          int FixedNTiles = 0>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  hipStream_t stream)
{
    using Shape = ck_tile::TileGemmShape<
        ck_tile::sequence<Config::M_Tile, Config::N_Tile, Config::K_Tile>,
        ck_tile::sequence<Config::M_Warp, Config::N_Warp, Config::K_Warp>,
        ck_tile::sequence<Config::M_Warp_Tile, Config::N_Warp_Tile, Config::K_Warp_Tile>>;

    using Traits = ck_tile::TileGemmUniversalTraits<Config::kPadM,
                                                    Config::kPadN,
                                                    Config::kPadK,
                                                    Config::DoubleSmemBuffer,
                                                    ALayout,
                                                    BLayout,
                                                    CLayout,
                                                    Config::TransposeC,
                                                    false,
                                                    false,
                                                    1,
                                                    false,
                                                    false,
                                                    Config::SupportsFastRowMajorB,
                                                    Config::SupportsFastColumnMajorA>;

    using Problem = ck_tile::UniversalGemmPipelineProblem<ADataType,
                                                          BDataType,
                                                          AccDataType,
                                                          Shape,
                                                          Traits,
                                                          Config::Scheduler,
                                                          true,
                                                          ck_tile::TailNumber::Full,
                                                          ck_tile::null_type,
                                                          ck_tile::null_type,
                                                          false,
                                                          2,
                                                          2>;

    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using Epilogue =
        ck_tile::GroupedGemmV7SmallMStoreEpilogue<CDataType, typename Pipeline::AccTile, typename Pipeline::G, FullTile>;
    using Partitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape,
                                                                  Config::TileParitionerGroupNum,
                                                                  Config::TileParitionerM01>;
    using Kernel = ck_tile::GroupedGemmV7UniformKernel<
        ck_tile::GroupedGemmKernel<Partitioner, Pipeline, Epilogue>, FixedTilesPerGroup, SingleMTile, FixedNTiles>;

    // The grid is one CTA per tile slot and the kernel's block ids are index_t.
    if(kargs_dev == nullptr || group_count <= 0 || tile_slots == 0 ||
       tile_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()) ||
       tiles_per_group < 0)
    {
        return -1;
    }

    const dim3 grid(static_cast<unsigned>(tile_slots));
    const dim3 block(Kernel::BlockSize());

    const auto kernel = ck_tile::make_kernel<Pipeline::BlockSize, Config::kBlockPerCu>(
        Kernel{},
        grid,
        block,
        Kernel::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(kargs_dev),
        group_count,
        tiles_per_group);
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

} // namespace v7_small_experiment_launch
