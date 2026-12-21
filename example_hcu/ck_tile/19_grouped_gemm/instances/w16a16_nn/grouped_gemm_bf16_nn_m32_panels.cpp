// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_m32_columns.hpp"

namespace ck_tile {
template <typename P, int Stages, int Depth>
struct M32CheckedSchedule : M32PanelSchedule<P, Stages, Depth>
{
    using Base = M32PanelSchedule<P, Stages, Depth>;
    using typename Base::AccTile;

    template <int N>
    CK_TILE_DEVICE static void checked(const V7UniformTileParams& p, AccTile& acc)
    {
        if(p.a_stride == p.k && p.b_stride == N &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) == 0)
        {
            Base::template run_dense<N>(p, acc);
            return;
        }
        scalar(p, acc);
    }

    CK_TILE_DEVICE static void scalar(const V7UniformTileParams& p, AccTile& acc)
    {
        // Each descriptor can have its own pitches or half-aligned subviews.
        // Keep the transposed MMAC order so that the same store handles both paths.
        const int lane = threadIdx.x % 64;
        const int row = p.m_start + lane % 16;
        const int col = p.n_start + (threadIdx.x / 64) * 32 + lane % 16;
        const auto* a = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b = static_cast<const uint16_t*>(p.b_ptr);
        acc = {};
        for(int base = 0; base < p.k; base += 16)
        {
            const int k = base + 4 * (lane / 16);
            v7u::vec4_bf16 av[2], bv[2];
            static_for<0, 2, 1>{}([&](auto t) {
                __builtin_memcpy(&av[t], a + static_cast<int64_t>(row + 16 * t) * p.a_stride + k,
                                 sizeof(av[t]));
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[t][decltype(j)::value] = b[static_cast<int64_t>(k + j) * p.b_stride + col + 16 * t];
                });
            });
            static_for<0, 2, 1>{}([&](auto m) {
                static_for<0, 2, 1>{}([&](auto n) {
                    acc.v[2 * m + n] = v7u::mmac_bf16(bv[n], av[m], acc.v[2 * m + n]);
                });
            });
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        static_assert(Stages <= 24);
        checked<2048>(p, acc);
    }
};

template <typename P, int N, int Stages, int Depth>
struct M32LongSchedule : M32CheckedSchedule<P, Stages, Depth>
{
    using Base = M32CheckedSchedule<P, Stages, Depth>;
    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, typename Base::AccTile& acc, void*)
    {
        Base::template checked<N>(p, acc);
    }
};
} // namespace ck_tile

namespace {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 32, M_Warp = 1, N_Warp = 4;
};

template <int Stages, int Depth>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M32CheckedSchedule<Problem, Stages, Depth>>;
    using Store = ck_tile::GroupedGemmV7TransposedBf16Epilogue<typename Pipeline::G, typename Pipeline::AccTile>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, 0, false, 0, Row, Row, Row, Bf16, Bf16, float, Bf16>(
        args, p.group_count, v7_small_m_launch::block_id_range(p, cu, Config::N_Tile),
        v7_small_m_launch::tiles_per_group(p, Config::N_Tile), stream);
}

template <int N, int K>
int launch_long(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M32LongSchedule<Problem, N, K / 32, 4>>;
    using Store = ck_tile::GroupedGemmV7TransposedBf16Epilogue<typename Pipeline::G, typename Pipeline::AccTile>;
    constexpr int tpg = N / 128;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, tpg, true, 0, Row, Row, Row, Bf16, Bf16, float, Bf16>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
} // namespace

int launch_bf16_nn_m32_panels(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t cu,
                              hipStream_t stream)
{
    if(p.k.extent == 1536)
    {
        // Two aligned 128+32 panels per CU at most on the 80-CU target.
        if(static_cast<int64_t>(p.group_count) * p.n.extent == 24576)
        {
            if(p.n.extent == 3072) return ck_tile::launch_m32_columns<3072, 4>(p, args, stream);
            if(p.n.extent == 4096) return ck_tile::launch_m32_columns<4096, 4>(p, args, stream);
        }
        if(p.n.extent == 3072) return launch_long<3072, 1536>(p, args, stream);
        if(p.n.extent == 4096) return launch_long<4096, 1536>(p, args, stream);
        return -1;
    }
    if(p.k.extent == 2048)
    {
        if(p.n.extent == 1024) return launch_long<1024, 2048>(p, args, stream);
        if(p.n.extent == 6144) return launch_long<6144, 2048>(p, args, stream);
        return -1;
    }
    if(p.group_count == 32)
        return launch<24, 4>(p, args, cu, stream);
    return p.k.extent == 512 ? launch<16, 3>(p, args, cu, stream)
                             : launch<24, 3>(p, args, cu, stream);
}
