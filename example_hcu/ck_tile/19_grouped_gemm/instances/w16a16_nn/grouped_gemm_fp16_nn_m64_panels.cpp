// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_fp16_nn_m64_panels.hpp"
#include "grouped_gemm_fp16_nn_m64_columns.hpp"

namespace ck_tile {
// K and N are fixed by the public instance guard. The per-group descriptors
// still permit arbitrary pitches and offsets, including half-aligned subviews.
template <typename P, int N, int Stages, int Layout>
struct Fp16M64CheckedSchedule : Fp16M64PanelSchedule<P, N, Stages, Layout>
{
    using Base = Fp16M64PanelSchedule<P, N, Stages, Layout>;
    using typename Base::AccTile;
    using typename Base::G;
    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        if(p.a_stride == Stages * 32 && p.b_stride == N &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) == 0)
        {
            Base::run_panels(p, acc);
            return;
        }
        constexpr int cols = G::kBlockN / G::kWaveTileN;
        const int lane = threadIdx.x % 64;
        const int wid = threadIdx.x / 64;
        const int row = wid / cols * G::kWaveTileM + lane % 16;
        const int col = p.n_start + wid % cols * G::kWaveTileN + lane % 16;
        const auto* a = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b = static_cast<const uint16_t*>(p.b_ptr);
        acc = {};
#pragma clang loop unroll(disable)
        for(int t = 0; t < Stages * 32; t += 16)
        {
            const int k = t + 4 * (lane / 16);
            v7u::vec4_bf16 av[G::kMTilesPerWave], bv[G::kNTilesPerWave];
            static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
                __builtin_memcpy(&av[m], a + static_cast<int64_t>(row + 16 * m) * p.a_stride + k,
                                 sizeof(av[m]));
            });
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[n][decltype(j)::value] = b[static_cast<int64_t>(k + j) * p.b_stride + col + 16 * n];
                });
            });
            static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
                static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                    constexpr int pos = decltype(m)::value * G::kNTilesPerWave + decltype(n)::value;
                    acc.v[pos] = v7u::mmac_w16<half_t>(av[m], bv[n], acc.v[pos]);
                });
            });
        }
    }
};

template <typename G, typename Acc>
struct Fp16M64CheckedStore : GroupedGemmV7DecodePackedFp16Epilogue<G, Acc, true>
{
    using Base = GroupedGemmV7DecodePackedFp16Epilogue<G, Acc, true>;
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Acc& acc, void* smem)
    {
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
        {
            Base::store_tile(p, acc, smem);
            return;
        }
        constexpr int cols = G::kBlockN / G::kWaveTileN;
        const int lane = threadIdx.x % 64;
        const int wid = threadIdx.x / 64;
        const int row = wid / cols * G::kWaveTileM + lane % 16;
        const int col = p.n_start + wid % cols * G::kWaveTileN + lane / 16;
        auto* out = static_cast<half_t*>(p.d_ptr);
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    out[static_cast<int64_t>(row + 16 * m) * p.d_stride + col + n * 16 + j * 4] =
                        v7u_epi_detail::fp32_to<half_t>(acc.v[m * G::kNTilesPerWave + n][decltype(j)::value]);
                });
            });
        });
    }
};
} // namespace ck_tile

namespace {
template <int K>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    using C = GemmConfigV7SmallExperiment<1>;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<C, Row, Row, Row, Half, Half, float, Half>::Problem;
    using Schedule = ck_tile::Fp16M64CheckedSchedule<Problem, 4096, K / 32, 1>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<Schedule>;
    using Store = ck_tile::Fp16M64CheckedStore<typename Pipeline::G, typename Pipeline::AccTile>;
    constexpr int tpg = 4096 / 128;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        C, Pipeline, Store, Pipeline::BlockSize, tpg, true, 0, Row, Row, Row, Half, Half, float, Half>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
} // namespace

int launch_fp16_nn_m64_early_a(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.k.extent)
    {
    case 1024: return launch<1024>(p, args, stream);
    case 1536: return launch<1536>(p, args, stream);
    case 2048: return launch<2048>(p, args, stream);
    default: return -1;
    }
}

namespace {
template <int K>
int launch_columns(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const int tpg = (p.n.extent + 159) / 160;
    return ck_tile::launch_bf16_nn_decode_grid<ck_tile::Fp16M64AlignedTile<K / 32>>(
        args, p.group_count, stream, static_cast<uint64_t>(p.group_count) * tpg, tpg);
}
} // namespace

int launch_fp16_nn_m64_columns(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.k.extent)
    {
    case 1536: return launch_columns<1536>(p, args, stream);
    case 3072: return launch_columns<3072>(p, args, stream);
    case 4096: return launch_columns<4096>(p, args, stream);
    default: return -1;
    }
}
