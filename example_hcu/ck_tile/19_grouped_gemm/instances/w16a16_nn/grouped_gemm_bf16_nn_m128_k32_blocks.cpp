// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile {
// Keep the four A and B panels in separate LDS rings. All eight waves read B
// first, including during startup. Each wave accumulates 32 rows by 64 columns.
template <typename P, int Stages>
struct M128K32Blocks : Bf16NNScheduleV7M128K32S2<P, false, Stages, 8, false, 4>
{
    using Base = Bf16NNScheduleV7M128K32S2<P, false, Stages, 8, false, 4>;
    using typename Base::G;
    using typename Base::AccTile;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    using typename Base::Addr;
    static constexpr unsigned bBase = 4 * G::kLdsBytesA;
    static_assert(G::kLdsBytes == 65536 && G::kWaves == 8 && G::kMTilesPerWave == 2);
    static_assert(Stages >= 8 && Stages % 4 == 0);

    template <int I>
    CK_TILE_DEVICE static void load_a(const Addr& s, int panel)
    {
        const unsigned off = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(panel) * 64u);
        v7u::buffer_load_dwordx4_idxen_lds(
            s.a_rsrc, s.a_pair[0], off, s.m0_a_base + (I % 4) * G::kLdsBytesA);
    }

    template <int I>
    CK_TILE_DEVICE static void load_b(const Addr& s, int panel)
    {
        const unsigned off = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>(panel) * 32u * s.b_stride_bytes);
        v7u::buffer_load_dwordx4_idxen_lds(
            s.b_rsrc, s.b_pair, off, s.m0_b_base + (I % 4) * G::kLdsBytesB);
    }

    template <int I>
    CK_TILE_DEVICE static void read(const Addr& s, AOpBank& a, BOpBank& b)
    {
        v7k32::read_b<G, (I % 4) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        v7m128k32::read_a<G, (I % 4) * G::kLdsBytesA>(s.a_rd, a[I % 2]);
    }

    template <int I, bool Drain>
    CK_TILE_DEVICE static void step(const Addr& s, int start, AccTile& acc, AOpBank& a, BOpBank& b)
    {
        // The previous barrier retired the read of panel I. Reuse its slot for I+4.
        if constexpr(!Drain)
        {
            load_b<I>(s, start + I + 4);
            load_a<I>(s, start + I + 4);
        }
        if constexpr(!Drain || I < 3)
            read<I + 1>(s, a, b);
        Base::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(!Drain || I < 2)
        {
            // Publish I+2. Two newer A/B pairs can stay in flight during steady state.
            v7u::wait_all_buffer_data_arrived<false>(Drain ? (I == 0 ? 2 : 0) : 4);
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64;
        Addr s;
        s.m0_b_base = __builtin_amdgcn_readfirstlane(bBase + wave * 1024u);
        const unsigned pitchB = p.b_stride * 2u;
        s.b_stride_bytes = pitchB;
        const unsigned row = threadIdx.x / 16;
        const unsigned bK = row % 4 + 8 * ((row % 16) / 4) + 4 * (row / 16);
        const unsigned bCol = p.n_start + 8u * ((lane % 16) ^ (4u * (row % 2)));
        const unsigned strideB = v7u::fast_srd_stride(pitchB);
        s.b_pair = bK | (static_cast<uint64_t>(bK * (pitchB - strideB) + 2u * bCol) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, strideB, Stages * 32u * pitchB, false);
        load_b<0>(s, 0);
        __builtin_amdgcn_sched_barrier(0);

        const unsigned pitchA = p.a_stride * 2u, strideA = v7u::fast_srd_stride(pitchA);
        s.m0_a_base = __builtin_amdgcn_readfirstlane(wave * 1024u);
        s.a_rsrc = v7u::make_buffer_rsrc(p.a_ptr, strideA, 128u * pitchA, true);
        const unsigned ar = wave * 16 + lane / 4;
        const unsigned off = ar * (pitchA - strideA) + ((lane % 4) ^ ((ar / 2) % 4)) * 16u;
        s.a_pair[0] = ar | (static_cast<uint64_t>(off) << 32);
        load_a<0>(s, 0);
        static_for<1, 4, 1>{}([&](auto i) {
            load_b<decltype(i)::value>(s, i);
            load_a<decltype(i)::value>(s, i);
        });
        static_for<0, 2, 1>{}([&](auto i) {
            const unsigned r = lane % 16;
            s.a_rd[i] = (wave / 2 * 32 + r) * 64u +
                        ((lane / 16) ^ ((r / 2) % 4)) * 16u + i * 1024u;
            const unsigned octet = (wave % 2) * 8 + 4 * i + lane % 4;
            s.b_rb[i] = bBase + (lane / 4) * 256u + 16u * (octet ^ (4u * ((lane / 4) % 2)));
        });
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(6);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(4);
        v7u::wait_all_warp_arrived();
#pragma clang loop unroll(disable)
        for(int k = 0; k < Stages - 4; k += 4)
            static_for<0, 4, 1>{}([&](auto i) {
                step<decltype(i)::value, false>(s, k, acc, a, b);
            });
        static_for<0, 4, 1>{}([&](auto i) {
            step<decltype(i)::value, true>(s, Stages - 4, acc, a, b);
        });
    }
};

// All waves share the input rings. Finish the final LDS reads before reusing
// their storage for the BF16 vector stores. Descriptors may have padded or
// offset outputs, so only assume 16-byte alignment for the dense store path.
template <typename G, typename Acc>
struct M128K32Store : GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>
{
    using Packed = GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>;
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Acc& acc, void* smem)
    {
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
        {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            Packed::store_tile(p, acc, smem);
            return;
        }

        const int lane = threadIdx.x % G::kWaveSize;
        const int wave = threadIdx.x / G::kWaveSize;
        const int row  = p.m_start + wave / 2 * G::kWaveTileM + lane % 16;
        const int col  = p.n_start + wave % 2 * G::kWaveTileN + lane / 16;
        auto* dst = static_cast<bf16_t*>(p.d_ptr);
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    dst[static_cast<long_index_t>(row + 16 * m) * p.d_stride + col + 16 * n + 4 * j] =
                        v7u_epi_detail::fp32_to<bf16_t>(acc.v[m * G::kNTilesPerWave + n][decltype(j)::value]);
                });
            });
        });
    }
};
} // namespace ck_tile

namespace {
template <int N, int K>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using C = GemmConfigV7SmallExperiment<2, K / 32, 0, 0, 8, false, 4>;
    using P = typename ck_tile_v7_launch_detail::V7ProblemOf<C, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M128K32Blocks<P, K / 32>>;
    using Store = ck_tile::M128K32Store<typename Pipeline::G, typename Pipeline::AccTile>;
    constexpr int tpg = N / 128;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        C, Pipeline, Store, Pipeline::BlockSize, tpg, true, 0, Row, Row, Row, Bf16, Bf16, float, Bf16>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
} // namespace

int launch_bf16_nn_m128_k32_blocks(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    if(p.n.extent == 2048 && p.k.extent == 512)
        return launch<2048, 512>(p, args, stream);
    if(p.n.extent == 2048 && p.k.extent == 768)
        return launch<2048, 768>(p, args, stream);
    if(p.n.extent == 3072 && p.k.extent == 1536)
        return launch<3072, 1536>(p, args, stream);
    if(p.n.extent == 4096 && p.k.extent == 1536)
        return launch<4096, 1536>(p, args, stream);
    return -1;
}
