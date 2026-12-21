// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "grouped_gemm_bf16_nn_candidates.hpp"

namespace v7_tu_0 {
// Instance 5008: 64x128x32, four waves, two A slots and three B slots.
// Common nonragged/nonempty M<=256, G<=1024.
// K>=128, K%32==0. N%128==0; no column tail stores.

namespace {

struct GemmConfigV7SingleRow : GemmConfigV7SmallExperiment<1>
{
    template <typename Problem>
    using ExperimentPipeline = ck_tile::GemmPipelineV7SmallMK32S2A3B<Problem,
                                                                     false,
                                                                     7168 / 32,
                                                                     true,
                                                                     false>;
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_single_row_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    const auto launch = [&](const void* chunk_args, int chunk_groups, std::uint64_t chunk_tiles) {
        return v7_small_experiment_launch::launch<GemmConfigV7SingleRow,
            Row, Row, Row, Bf16, Bf16, float, Bf16>(
            chunk_args, chunk_groups, chunk_tiles, tiles_per_group, stream);
    };
    if(groups == 24 || groups == 96)
    {
        // Two equal grids were faster for these group counts on the single-row path.
        const int chunk_groups = groups / 2;
        const std::uint64_t chunk_tiles = tiles / 2;
        const auto* group_args = static_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(args);
        const int first = launch(group_args, chunk_groups, chunk_tiles);
        if(first != 0)
            return first;
        return launch(group_args + chunk_groups, chunk_groups, chunk_tiles);
    }
    return launch(args, groups, tiles);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_k_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group,
    bool full_tile,
    int fixed_k) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(!full_tile && fixed_k == 7168)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1, 224>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, false>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    if(full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group, bool full_tile) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<1>,
                              Row,
                              Row,
                              Row,
                              ck_tile::bf16_t,
                              ck_tile::bf16_t,
                              float,
                              ck_tile::bf16_t>(device_args,
                                               group_count,
                                               tile_slots,
                                               tiles_per_group,
                                               stream);
}
} // namespace v7_tu_0

namespace v7_tu_1 {
// P6f independent experimental instance 5014; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_steady_k_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int /*fixed_k*/)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_steady_launch::launch<GemmConfigV7Steady<1>,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32_steady_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_steady_launch::launch<GemmConfigV7Steady<1>,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_1

namespace v7_tu_2 {
// Experimental instance 5010: 64x64x32, four waves, four LDS stages.
// Common nonragged/nonempty M<=256, G<=1024, K<=4096.
// K>=128, K%32==0. N%64==0; no column tail stores.

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_k32n64_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<3>,
                              Row,
                              Row,
                              Row,
                              ck_tile::bf16_t,
                              ck_tile::bf16_t,
                              float,
                              ck_tile::bf16_t>(device_args,
                                               group_count,
                                               tile_slots,
                                               tiles_per_group,
                                               stream);
}
} // namespace v7_tu_2

namespace v7_tu_3 {
// Experimental instance 5007: 64x128x16.drain, four waves, four LDS stages.
// Common nonragged/nonempty M<=256, G<=1024, K<=4096.
// K>=64, K%16==0. N%128==0; no column tail stores.

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_k_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group,
    bool full_tile,
    int fixed_k) {
    (void)num_cu;
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(full_tile) {
        if((fixed_k == 512 || fixed_k == 768) && tile_slots / group_count == 16)
            return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
                Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true, 16, true>(
                    device_args, group_count, tile_slots, tiles_per_group, stream);
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    }
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
        Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t>(
            device_args, group_count, tile_slots, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_small_m_drain_device_args(
    void* device_args,
    int group_count,
    std::uint32_t num_cu,
    hipStream_t stream,
    std::uint64_t tile_slots,
    ck_tile::index_t tiles_per_group, bool full_tile) {
    (void)num_cu;   // the grid is sized by tile_slots, not by the CU count
    if (device_args == nullptr || group_count <= 0 ||
        group_count > ck_tile::kGroupedGemmV7NnMaxGroups || tile_slots == 0) {
        return -1;
    }

    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(full_tile)
        return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
            Row, Row, Row, ck_tile::bf16_t, ck_tile::bf16_t, float, ck_tile::bf16_t, true>(
                device_args, group_count, tile_slots, tiles_per_group, stream);
    return v7_small_experiment_launch::launch<GemmConfigV7SmallExperiment<0>,
                              Row,
                              Row,
                              Row,
                              ck_tile::bf16_t,
                              ck_tile::bf16_t,
                              float,
                              ck_tile::bf16_t>(device_args,
                                               group_count,
                                               tile_slots,
                                               tiles_per_group,
                                               stream);
}
} // namespace v7_tu_3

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
