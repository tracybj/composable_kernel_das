// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_tiles.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile::bf16_tiles {
namespace {
using Row = tensor_layout::gemm::RowMajor;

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

template <class Config, bool Full, int Fixed = 0>
int launch(const GroupedGemmProblem& p, void* args, hipStream_t stream, uint64_t slots, index_t tpg)
{
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;
    using Pipe = typename Config::template ExperimentPipeline<Problem>;
    using Epilogue = Store<typename Pipe::G, typename Pipe::AccTile, Full>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipe, Epilogue, Pipe::BlockSize, Fixed, (Fixed > 0), 0,
        Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(args, p.group_count, slots, tpg, stream);
}
} // namespace
} // namespace ck_tile::bf16_tiles

int launch_bf16_tiles_steady(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                             void* args, uint32_t num_cu, hipStream_t stream)
{
    using namespace ck_tile::bf16_tiles;
    const auto tpg = static_cast<ck_tile::index_t>(p.n.extent / 128);
    const auto tiles = static_cast<uint64_t>(p.group_count) * tpg;
    const auto which = implementation(id);
    if(which == Pad64 || which == Pad128)
    {
        const uint64_t cu = num_cu ? num_cu : 80;
        const auto slots = is_control(id) ? tiles : (tiles + cu - 1) / cu * cu;
        // Both grid sizes use the original small-group scan.
        if(which == Pad64)
            return launch<GemmConfigV7Steady<0>, true>(p, args, stream, slots, 0);
        return launch<GemmConfigV7SmallExperiment<5>, true>(p, args, stream, slots, 0);
    }
    if(which == Steady128)
    {
        if(is_control(id))
            return launch<GemmConfigV7SmallExperiment<5>, true, 24>(p, args, stream, tiles, tpg);
        return launch<GemmConfigV7SmallExperiment<5, 96>, true, 24>(p, args, stream, tiles, tpg);
    }
    if(which != Steady64)
        return -1;
    // Only the group lookup changes in the Scan64 diagnostic.
    if(is_control(id))
        return launch<GemmConfigV7Steady<0>, false>(p, args, stream, tiles, tpg);
    const auto count = id == Scan64 ? 0 : tpg;
    switch(p.k.extent)
    {
    case 1536: return launch<GemmConfigV7Steady<0, 48>, false>(p, args, stream, tiles, count);
    case 3072: return launch<GemmConfigV7Steady<0, 96>, false>(p, args, stream, tiles, count);
    case 4096: return launch<GemmConfigV7Steady<0, 128>, false>(p, args, stream, tiles, count);
    default: return -1;
    }
}
