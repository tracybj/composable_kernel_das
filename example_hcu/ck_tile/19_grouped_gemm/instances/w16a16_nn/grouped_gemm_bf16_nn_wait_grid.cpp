// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_wait_grid.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile::bf16_wait_grid {
namespace {
using Row = tensor_layout::gemm::RowMajor;
using Config = GemmConfigV7Steady<0, 64, 4>;
using Types = ck_tile_v7_launch_detail::V7ProblemOf<
    Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>;
static_assert(Config::M_Tile == 64 && Config::N_Tile == 128);

// Match the original full-tile store for aligned matrices. All six arms
// share the same fallback for an unaligned output address or row stride.
template <class G, class Tile, bool Full>
struct Store : GroupedGemmV7SmallMStoreEpilogue<bf16_t, Tile, G, Full>
{
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Tile& tile, void* lds)
    {
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
            GroupedGemmV7SmallMStoreEpilogue<bf16_t, Tile, G, Full>::store_tile(p, tile, lds);
        else
        {
            // The alternate epilogue handles both row tails and unaligned addresses.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            GroupedGemmV7DecodePackedBf16Epilogue<G, Tile>::template store_tile<true>(p, tile, lds);
        }
    }
};

template <class Grouped>
struct UniformGrid
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* arg) const
    {
        const auto* descs = reinterpret_cast<const typename Grouped::TransKernelArg*>(
            cast_pointer_to_generic_address_space(arg));
        const index_t group = blockIdx.y;
        Grouped{}.Run(descs[group].group_karg,
                      make_tuple(static_cast<index_t>(blockIdx.z), static_cast<index_t>(blockIdx.x)),
                      0, group, static_cast<index_t>(gridDim.y), false, 0, 1);
    }
};

template <bool Before>
int launch(const GroupedGemmProblem& p, Id id, void* args, hipStream_t stream)
{
    using Pipe = GemmPipelineV7SmallMK32Pgr4<typename Types::Problem, 128, false, 64, 4, false, Before>;
    using Epi  = Store<typename Pipe::G, typename Pipe::AccTile, true>;
    static_assert(Pipe::BlockSize == 256);
    const auto cols = static_cast<index_t>(p.n.extent / Config::N_Tile);
    if(id == GridBefore || id == GridAfter)
    {
        using Part = GemmSpatiallyLocalTilePartitioner<typename Types::Shape,
                                                       Config::TileParitionerGroupNum,
                                                       Config::TileParitionerM01>;
        using Grouped = GroupedGemmKernel<Part, Pipe, Epi>;
        const auto kernel = make_kernel<Pipe::BlockSize, Config::kBlockPerCu>(
            UniformGrid<Grouped>{}, dim3(cols, p.group_count, 1), dim3(Pipe::BlockSize),
            Grouped::GetSmemSize(), cast_pointer_to_constant_address_space(args));
        launch_kernel(stream_config{stream}, kernel);
        return 0;
    }
    // A zero count selects the original scan. A positive count lets the
    // same 1D kernel compute the group directly from the flat block index.
    const auto tpg = (id == DirectBefore || id == DirectAfter) ? cols : 0;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipe, Epi, Pipe::BlockSize, 0, false, 0, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, p.group_count, static_cast<uint64_t>(p.group_count) * cols, tpg, stream);
}
} // namespace
} // namespace ck_tile::bf16_wait_grid

int launch_bf16_wait_grid(const ck_tile::GroupedGemmProblem& p,
                          ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_wait_grid;
    if(!supports(id, p))
        return -1;
    if(id == GridBefore || id == ScanBefore || id == DirectBefore)
        return launch<true>(p, id, args, stream);
    return launch<false>(p, id, args, stream);
}
