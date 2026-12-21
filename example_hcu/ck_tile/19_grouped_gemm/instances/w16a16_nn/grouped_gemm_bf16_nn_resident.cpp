// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

#include "grouped_gemm_bf16_nn_resident.hpp"

namespace {
using Bf16  = ck_tile::bf16_t;
using Row   = ck_tile::tensor_layout::gemm::RowMajor;
using Index = ck_tile::index_t;
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <class Config>
using ProblemFor = typename ck_tile_v7_launch_detail::
    V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;

template <class Grouped, bool Rotate>
struct ResidentGrid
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
        V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Shape;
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
        ResidentGrid<Grouped, Rotate>{},
        grid,
        dim3(threads),
        Grouped::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

using WideConfig = GemmConfigV7SmallExperiment<6>;

template <int Rows, int K, bool Trim, bool Resident>
struct Geometry : ck_tile::V7RectK16W8Geometry<128, 256, Resident ? 1 : 0>
{
    using Base = ck_tile::V7RectK16W8Geometry<128, 256, Resident ? 1 : 0>;
    static_assert((Rows == 1 || Rows == 2) && K % 512 == 0);
    static constexpr int kResidentK        = K;
    static constexpr int kResidentRowBytes = K * 2;
    static constexpr bool kTrimResidentM   = Trim;
    static constexpr int end = Base::kResidentBase + (Resident ? Rows * kResidentRowBytes : 0);
    // At 2 x 8192 the buffer fills 64 KiB. Inactive lanes may read row
    // zero because the predicated store never writes these rows.
    static constexpr bool kUsesZeroRow = Resident && end + 32 <= 65536;
    static constexpr int kZeroBase     = kUsesZeroRow ? end : Base::kResidentBase;
    static constexpr int kLdsBytes     = end + (kUsesZeroRow ? 32 : 0);
    static_assert(kLdsBytes <= 65536);
};

template <class G>
struct ResidentProblem : ProblemFor<WideConfig>
{
    using RectGeometry = G;
};

template <int Rows, int K, bool Resident, bool Trim, bool SlcB, bool Rotate = false>
int tile(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Problem  = ResidentProblem<Geometry<Rows, K, Trim, Resident>>;
    using Schedule = ck_tile::Bf16NNScheduleV7RectK16W8<Problem, false, SlcB, K / 16, true,
                                                        Resident ? Rows : 0>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<Schedule>;
    using Epilogue = ck_tile::GroupedGemmV7SmallMStoreEpilogue<Bf16,
                                                               typename Pipeline::AccTile,
                                                               typename Pipeline::G,
                                                               false>;
    return grid_launch<Rotate, WideConfig, Pipeline, Epilogue>(p, args, stream);
}

template <int Rows, int K>
int dispatch(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
             void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_resident;
    constexpr bool slc = K == 5120;
    if(id == TrimNoSlc)
        return tile<Rows, K, true, true, false>(p, args, stream);
    if constexpr(K == 5120)
        if(id == Rotate)
            return tile<Rows, K, true, true, true, true>(p, args, stream);
    if(id == Stream)
        return tile<Rows, K, false, false, slc>(p, args, stream);
    if(id == StreamTrim)
        return tile<Rows, K, false, true, slc>(p, args, stream);
    if(id == FullResident)
        return tile<Rows, K, true, false, slc>(p, args, stream);
    if(id == TrimSlc)
        return tile<Rows, K, true, true, true>(p, args, stream);
    return -1;
}
} // namespace

int launch_bf16_resident(const ck_tile::GroupedGemmProblem& p,
                         ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    if(!ck_tile::bf16_resident::supports(id, p))
        return -1;
    if(p.k.extent == 5120)
        return dispatch<1, 5120>(p, id, args, stream);
    if(p.k.extent == 7168)
        return dispatch<1, 7168>(p, id, args, stream);
    if(p.m.extent == 2)
        return dispatch<2, 8192>(p, id, args, stream);
    return dispatch<1, 8192>(p, id, args, stream);
}
