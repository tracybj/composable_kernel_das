// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "../grouped_gemm_v7_decode_packed_bf16_epilogue.hpp"
#include "grouped_gemm_v7_small_m_launch.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_small_m_k32_decode.hpp"
template <int Kind, int FixedStages = 0, int Waves = 4>
struct GemmConfigV7Steady : GemmConfigV7SmallM<128>
{
    static constexpr ck_tile::index_t M_Tile = (Kind == 1) ? 32 : 64;
    static constexpr ck_tile::index_t M_Warp = (Waves == 8) ? 4 : 2;
    static constexpr ck_tile::index_t N_Warp = 2;
    static constexpr int kBlockPerCu = (Kind == 1) ? 2 : 1;
    static constexpr int kFixedStages = FixedStages;
    static constexpr bool kTransposeMmac = false;
    template <typename Problem>
    using ExperimentPipeline = std::conditional_t<Kind == 1,
        ck_tile::GemmPipelineV7SmallM32K32<Problem, FixedStages>,
        ck_tile::GemmPipelineV7SmallMK32Pgr4<Problem, 128, false, FixedStages, Waves>>;
};
namespace v7_steady_launch {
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
          bool PackedStore = false>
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
    using G = typename Pipeline::G;
    using Packed = ck_tile::GroupedGemmV7DecodePackedBf16Epilogue<G, typename Pipeline::AccTile>;
    using OriginalEpilogue = std::conditional_t<PackedStore, Packed,
        ck_tile::GroupedGemmV7SmallMStoreEpilogue<CDataType, typename Pipeline::AccTile, G, FullTile>>;
    using Epilogue = std::conditional_t<Config::kTransposeMmac,
        ck_tile::GroupedGemmV7TransposedBf16Epilogue<G, typename Pipeline::AccTile>,
        OriginalEpilogue>;
    static_assert(!Config::kTransposeMmac || (FullTile && std::is_same_v<CDataType, ck_tile::bf16_t>));
    if constexpr(PackedStore)
    {
        static_assert(FullTile && std::is_same_v<CDataType, ck_tile::bf16_t>);
        static_assert(G::kNumStages == 4 && Config::kFixedStages > 0 && Config::kFixedStages % 4 == 0);
        // The final CTA barrier drains VMEM. It leaves only the last two input
        // slots in use, so the output slabs can reuse the first two slots.
        static_assert(Packed::kSlicesPerBatch * Packed::kSliceBytes * G::kWaves <=
                      2 * static_cast<unsigned>(G::kLdsBytesPerStage));
    }
    using Partitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape,
                                                                  Config::TileParitionerGroupNum,
                                                                  Config::TileParitionerM01>;
    using Kernel = ck_tile::GroupedGemmV7UniformKernel<
        ck_tile::GroupedGemmKernel<Partitioner, Pipeline, Epilogue>, FixedTilesPerGroup, SingleMTile>;

    // The grid is one CTA per tile slot and the kernel's block ids are index_t.
    if(kargs_dev == nullptr || group_count <= 0 || tile_slots == 0 ||
       tile_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()) ||
       tiles_per_group < 0)
    {
        return -1;
    }

    const dim3 grid(static_cast<unsigned>(tile_slots));
    const dim3 block(Kernel::BlockSize());

    const auto kernel = ck_tile::make_kernel<Config::M_Warp * Config::N_Warp * 64, Config::kBlockPerCu>(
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

} // namespace v7_steady_launch
