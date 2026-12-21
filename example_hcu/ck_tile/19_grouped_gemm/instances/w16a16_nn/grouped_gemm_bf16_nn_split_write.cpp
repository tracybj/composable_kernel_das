// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_split_write.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile::bf16_split_write {
namespace {
using Row = tensor_layout::gemm::RowMajor;
template<int Config>
using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
    GemmConfigV7SmallExperiment<Config>, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;

// Only the last MMAC flag transposes the accumulators. Both pipelines keep 64 K steps
// and use the actual leading dimensions from each group's device descriptor.
using Head = GemmPipelineV7M128K32<Problem<5>, 128, false, 0, 0, 64, true>;
using Tail = GemmPipelineV7SmallMK32Pgr4<Problem<1>, 128, false, 64, 4, false, false, true>;
static_assert(Head::BlockSize == 256 && Tail::BlockSize == Head::BlockSize);
static_assert(Head::G::kLdsBytes >= Tail::G::kLdsBytes);
static_assert(Head::G::kBlockM == 128 && Tail::G::kBlockM == 64);
static_assert(Head::G::kBlockN == 128 && Tail::G::kBlockN == 128);

struct SplitWrite
{
    static constexpr int TilesPerGroup = 1024 / Head::G::kBlockN;
    static constexpr int Tiles = 32 * TilesPerGroup;
    static constexpr int HeadTiles = (Tiles / 80) * 80;
    static constexpr int Blocks = HeadTiles + 2 * (Tiles - HeadTiles);

    template<class Pipe>
    CK_TILE_DEVICE static void compute(const V7UniformTileParams& p)
    {
        typename Pipe::AccTile acc;
        Pipe::run_tile(p, acc, nullptr);
        // With reversed MMAC operands, adjacent lanes own adjacent output columns.
        GroupedGemmV7TransposedBf16Epilogue<typename Pipe::G, typename Pipe::AccTile>
            ::store_tile(p, acc, nullptr);
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        const int b = get_block_1d_id();
        // First 240 blocks compute whole tiles. The last 32 blocks own disjoint row halves.
        const int tile = b < HeadTiles ? b : HeadTiles + (b - HeadTiles) / 2;
        const auto* desc = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& arg = desc[tile / TilesPerGroup].group_karg;
        V7UniformTileParams p{};
        p.a_ptr = arg.as_ptr[0];
        p.b_ptr = arg.bs_ptr[0];
        p.d_ptr = arg.e_ptr;
        p.a_stride = arg.stride_As[0];
        p.b_stride = arg.stride_Bs[0];
        p.d_stride = arg.stride_E;
        p.m = 128;
        p.n = 1024;
        p.k = 2048;
        p.n_start = (tile % TilesPerGroup) * Head::G::kBlockN;
        if(b < HeadTiles)
            compute<Head>(p);
        else
        {
            p.m_start = ((b - HeadTiles) % 2) * Tail::G::kBlockM;
            compute<Tail>(p);
        }
    }
};
} // namespace
} // namespace ck_tile::bf16_split_write

int launch_bf16_split_write(const ck_tile::GroupedGemmProblem& p,
                            ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_split_write;
    if(!args || !supports(id, p))
        return -1;
    const auto kernel = ck_tile::make_kernel<Head::BlockSize, 1>(
        SplitWrite{}, dim3(SplitWrite::Blocks), dim3(Head::BlockSize), Head::G::kLdsBytes,
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}
