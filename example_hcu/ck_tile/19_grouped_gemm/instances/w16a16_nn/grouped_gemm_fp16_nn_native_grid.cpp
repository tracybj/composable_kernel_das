// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace {
using Half  = ck_tile::half_t;
using Row   = ck_tile::tensor_layout::gemm::RowMajor;
using Index = ck_tile::index_t;
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <class Config>
using ProblemFor = typename ck_tile_v7_launch_detail::
    V7ProblemOf<Config, Row, Row, Row, Half, Half, float, Half>::Problem;

template <class Grouped, bool Rotate>
struct UniformGrid
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* arg) const
    {
        const auto* descs = reinterpret_cast<const typename Grouped::TransKernelArg*>(
            ck_tile::cast_pointer_to_generic_address_space(arg));
        const Index group  = blockIdx.y;
        const Index groups = gridDim.y;
        Index n_tile       = blockIdx.x;
        // Shift each group by five column tiles. This is a permutation of its output.
        if constexpr(Rotate)
            n_tile = (blockIdx.x + 5u * blockIdx.y) % gridDim.x;
        const auto& d = descs[group].group_karg;
        Grouped{}.Run(d,
                      ck_tile::make_tuple(static_cast<Index>(blockIdx.z), n_tile),
                      0,
                      group,
                      groups,
                      false,
                      0,
                      1);
    }
};

template <bool Rotate, class Config, class Pipe, class Epi>
int grid_launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Shape = typename ck_tile_v7_launch_detail::
        V7ProblemOf<Config, Row, Row, Row, Half, Half, float, Half>::Shape;
    using Part             = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape,
                                                                        Config::TileParitionerGroupNum,
                                                                        Config::TileParitionerM01>;
    using Grouped          = ck_tile::GroupedGemmKernel<Part, Pipe, Epi>;
    constexpr auto threads = Pipe::BlockSize;
    const auto n           = static_cast<unsigned>(p.n.extent / Config::N_Tile);
    const auto g           = static_cast<unsigned>(p.group_count);
    const auto mt = static_cast<unsigned>((p.m.extent + Config::M_Tile - 1) / Config::M_Tile);
    const dim3 grid(n, g, mt);
    const auto kernel = ck_tile::make_kernel<threads, Config::kBlockPerCu>(
        UniformGrid<Grouped, Rotate>{},
        grid,
        dim3(threads),
        Grouped::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

template <int Columns, int Waves, int Stages>
struct SteadyConfig : GemmConfigV7Steady<0, Stages, Waves>
{
    static constexpr int N_Tile = Columns;
};

template <int Columns, int Waves, int Stages, bool SlcB, bool WaitBeforeMmac, bool FullTile>
int steady_tile(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Config   = SteadyConfig<Columns, Waves, Stages>;
    using Pipeline = ck_tile::GemmPipelineV7SmallMK32Pgr4<ProblemFor<Config>,
                                                          Columns,
                                                          SlcB,
                                                          Stages,
                                                          Waves,
                                                          false,
                                                          WaitBeforeMmac>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<Half,
                                                               typename Pipeline::AccTile,
                                                               typename Pipeline::G,
                                                               FullTile>;
    return grid_launch<false, Config, Pipeline, Epilogue>(p, args, stream);
}

struct WideConfig : GemmConfigV7SmallM<128>
{
    static constexpr int M_Tile = 128, N_Tile = 256, M_Warp = 2, N_Warp = 4, kBlockPerCu = 1;
};
// The resident pitch includes the last partial 1 KiB stripe. A full 64 KiB
// allocation uses row zero for inactive MMAC lanes; the predicated epilogue
// observes only actual rows.
template <int Rows, int K, bool Trim>
struct ResidentGeometry : ck_tile::V7RectK16W8Geometry<128, 256, 1>
{
    static constexpr int kResidentK        = K;
    static constexpr int kResidentRowBytes = ((K * 2 + 1023) / 1024) * 1024;
    static constexpr bool kTrimResidentM   = Trim;
    static constexpr int end               = kResidentBase + Rows * kResidentRowBytes;
    static constexpr bool kUsesZeroRow     = end + 32 <= 65536;
    static constexpr int kZeroBase         = kUsesZeroRow ? end : kResidentBase;
    static constexpr int kLdsBytes         = end + (kUsesZeroRow ? 32 : 0);
    static_assert(kLdsBytes <= 65536);
};

template <int Rows, int K, bool Trim, bool SlcB, bool Rotate>
int resident_tile(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Geometry = ResidentGeometry<Rows, K, Trim>;
    using Schedule = ck_tile::Bf16NNScheduleV7RectK16W8<ProblemFor<WideConfig>,
                                                        false,
                                                        SlcB,
                                                        K / 16,
                                                        true,
                                                        Rows,
                                                        Geometry>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<Schedule>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<Half,
                                                               typename Pipeline::AccTile,
                                                               typename Pipeline::G,
                                                               false>;
    return grid_launch<Rotate, WideConfig, Pipeline, Epilogue>(p, args, stream);
}
} // namespace

int launch_fp16_nn_native(const ck_tile::GroupedGemmProblem& p,
                          ck_tile::GroupedGemmInstanceId id,
                          void* args,
                          hipStream_t stream)
{
    using Id = ck_tile::GroupedGemmInstanceId;
    if(id == Id::fp16_nn_steady_wait)
    {
        if(p.m.extent == 32 && p.k.extent == 768)
            return steady_tile<128, 4, 24, false, true, false>(p, args, stream);
        if(p.m.extent == 64 && p.k.extent == 2048)
            return steady_tile<128, 4, 64, false, true, true>(p, args, stream);
    }
    if(id == Id::fp16_nn_steady_w8)
    {
        if(p.m.extent == 32 && p.k.extent == 1536)
            return steady_tile<128, 8, 48, false, false, false>(p, args, stream);
        if(p.m.extent == 32 && p.k.extent == 2048)
            return steady_tile<128, 8, 64, false, false, false>(p, args, stream);
    }
    if(id == Id::fp16_nn_resident_noslc)
    {
        if(p.m.extent == 1 && p.k.extent == 7168)
            return resident_tile<1, 7168, true, false, false>(p, args, stream);
        if(p.m.extent == 1 && p.k.extent == 8192)
            return resident_tile<1, 8192, true, false, false>(p, args, stream);
        if(p.m.extent == 2 && p.k.extent == 8192)
            return resident_tile<2, 8192, true, false, false>(p, args, stream);
    }
    if(id == Id::fp16_nn_resident_rotate)
    {
        if(p.m.extent == 1 && p.k.extent == 5120)
            return resident_tile<1, 5120, true, true, true>(p, args, stream);
    }
    return -1;
}
