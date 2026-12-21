// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile {
// All four waves cover the same 32 rows and disjoint 32-column output stripes.
// The four A slots are filled in pairs, separately from the B ring.
template <typename P, int Depth>
struct Fp16M32PanelProblem : P {};

template <int Depth>
struct Fp16M32PanelGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr bool kTransposeOutput = true;
    static constexpr index_t kBlockM = 32, kWaveTileN = 32, kNTilesPerWave = 2;
    static constexpr index_t kMmacPerStage = 4, kReadsPerStage = 4;
    static constexpr index_t kNumStagesA = 4, kNumStagesB = Depth;
    static constexpr index_t kLdsBytesA = 2048, kLdsBaseB = 0;
    static constexpr index_t kLdsBaseA = Depth * kLdsBytesB;
    static constexpr index_t kLdsBytes = kLdsBaseA + kNumStagesA * kLdsBytesA;
    static_assert(Depth >= 3 && Depth <= 5 && kLdsBytes <= 49152);
};

template <typename P, int Depth>
struct V7S2A3BGeometryOf<Fp16M32PanelProblem<P, Depth>>
{
    using type = Fp16M32PanelGeometry<Depth>;
};

template <typename P, int Stages, int Depth>
struct Fp16M32PanelSchedule : Bf16NNScheduleV7SmallMK32S2A3B<Fp16M32PanelProblem<P, Depth>, false, Stages>
{
    using Base = Bf16NNScheduleV7SmallMK32S2A3B<Fp16M32PanelProblem<P, Depth>, false, Stages>;
    using typename Base::G;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    static_assert(Stages == 16 || Stages == 24 ||
                  ((Stages == 48 || Stages == 64) && (Depth == 3 || Depth == 4)));

    // Each pair of waves fills one 32 x 32 A panel. All waves issue the
    // same number of requests, so the vmcnt thresholds are wave independent.
    template <int First>
    CK_TILE_DEVICE static void load_pair(const Addr& s)
    {
        static_assert(First % 2 == 0 && First + 1 < Stages);
        Base::issue_load_a(s, First, (First % 4) * G::kLdsBytesA);
    }

    template <int Stage>
    CK_TILE_DEVICE static void read(const Addr& s, AOpBank& a, BOpBank& b)
    {
        constexpr unsigned off_b = (Stage % Depth) * G::kLdsBytesB;
        constexpr unsigned off_a = (Stage % 4) * G::kLdsBytesA;
        v7k32::read_b<G, off_b>(s.b_rb, b[Stage % 2]);
        Base::template read_a<off_a>(s, a[Stage % 2]);
    }

    template <int I, int Left = Stages - I>
    CK_TILE_DEVICE static void step(Addr& s, AccTile& acc, AOpBank& a, BOpBank& b, int start = 0)
    {
        // A[I+3,I+4] reuses the slots of [I-1,I]. The preceding barrier
        // covers the last read of I. B[I+Depth] reuses slot I independently.
        constexpr bool refill = I % 2 == 1 && Left > 3;
        if constexpr(refill)
            Base::issue_load_a(s, start + I + 3, ((I + 3) % 4) * G::kLdsBytesA);
        if constexpr(Left > Depth)
            Base::issue_load_b(s, start + I + Depth, (I % Depth) * G::kLdsBytesB);
        if constexpr(Left > 1)
            read<I + 1>(s, a, b);
        Base::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(Left > 2)
        {
            // Next read is I+2. Leave only younger B panels and the optional
            // new pair outstanding. On drain the tail can contain fewer panels.
            constexpr int tail = Left - 3;
            constexpr int b_tail = tail < Depth - 2 ? tail : Depth - 2;
            // At depth five, A[I+2] follows B[I+3] on even iterations.
            constexpr int after_a = Left + 1 - Depth;
            constexpr int safe = after_a < 0 ? 0 : (after_a > 2 ? 2 : after_a);
            constexpr int remain = I >= 2 && I % 2 == 0 && safe < b_tail ? safe : b_tail;
            v7u::wait_all_buffer_data_arrived<false>(2 * remain + (refill ? 1 : 0));
            v7u::wait_all_warp_arrived();
        }
    }

    template <int N>
    CK_TILE_DEVICE static void run_dense(const V7UniformTileParams& p, AccTile& acc)
    {
        const unsigned lane = threadIdx.x % 64;
        const unsigned wid = threadIdx.x / 64;
        Addr s;
        s.n_stages = Stages;
        static_assert(N % 128 == 0);
        constexpr unsigned pitchB = N * 2u;
        const unsigned strideB = v7u::fast_srd_stride(pitchB);
        s.b_stride_bytes = pitchB;
        s.m0_b_base = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned row = wid * 4 + lane / 16;
        const unsigned b_k = (row & 3u) + 8u * (row / 4);
        const unsigned col = static_cast<unsigned>(p.n_start) + 8 * ((lane & 15u) ^ (4u * (row & 1u)));
        const unsigned b_offset = b_k * (pitchB - strideB) + col * 2u;
        s.b_pair = b_k | (static_cast<uint64_t>(b_offset) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, strideB, Stages * 32u * pitchB, false);
        Base::issue_load_b(s, 0, 0);
        __builtin_amdgcn_sched_barrier(0);

        constexpr unsigned pitch = Stages * 64u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned a_row = (wid % 2) * 16 + lane / 4;
        const unsigned a_kh = (lane % 4) ^ ((a_row / 2) % 4);
        const unsigned offset = a_row * (pitch - stride) + a_kh * 16 + (wid / 2) * 64;
        s.a_pair = a_row | (static_cast<uint64_t>(offset) << 32);
        s.a_rsrc = v7u::make_buffer_rsrc(p.a_ptr, stride, 32u * pitch, true);
        s.m0_a_base = __builtin_amdgcn_readfirstlane(G::kLdsBaseA + wid * 1024);
        load_pair<0>(s);
        Base::issue_load_b(s, 1, G::kLdsBytesB);
        load_pair<2>(s);
        static_for<2, Depth, 1>{}([&](auto i) { Base::issue_load_b(s, i, i * G::kLdsBytesB); });

        const unsigned r = lane % 16;
        s.a_rd[0] = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u;
        s.a_rd[1] = s.a_rd[0] + 1024u;
        s.b_rb[0] = (lane / 4) * 256u + 16u * ((4u * wid + lane % 4) ^ (4u * ((lane / 4) & 1u)));
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(2 * (Depth - 1) + 1);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(2 * (Depth - 2) + 1);
        v7u::wait_all_warp_arrived();
        if constexpr(Stages <= 24)
            static_for<0, Stages, 1>{}([&](auto i) { step<decltype(i)::value>(s, acc, a, b); });
        else
        {
            // One complete A/B ring period restores both slots and register
            // parity. Keep at least four steps for the drain. Left=5 means
            // all steady-state refills are live for both supported depths.
            constexpr int cycle = Depth == 3 ? 12 : 4;
            constexpr int main = (Stages - 4) / cycle * cycle;
#pragma clang loop unroll(disable)
            for(int k = 0; k < main; k += cycle)
            {
                static_for<0, cycle, 1>{}([&](auto i) {
                    step<decltype(i)::value, 5>(s, acc, a, b, k);
                });
            }
            static_for<0, Stages - main, 1>{}([&](auto i) {
                constexpr int j = decltype(i)::value;
                step<j, Stages - main - j>(s, acc, a, b, main);
            });
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        static_assert(Stages <= 24);
        run_dense<2048>(p, acc);
    }
};

template <typename AccTile, int Depth>
struct Fp16M32PanelStore : GroupedGemmV7SmallMStoreEpilogue<half_t, AccTile, Fp16M32PanelGeometry<Depth>>
{
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const AccTile& acc, void*)
    {
        const int lane = threadIdx.x % 64;
        const int column = p.n_start + (threadIdx.x / 64) * 32 + lane % 16;
        auto* dst = static_cast<half_t*>(p.d_ptr);
        static_for<0, 2, 1>{}([&](auto m) {
            static_for<0, 4, 1>{}([&](auto j) {
                const int row = p.m_start + lane / 16 + 4 * j + 16 * m;
                static_for<0, 2, 1>{}([&](auto n) {
                    dst[static_cast<int64_t>(row) * p.d_stride + column + 16 * n] =
                        v7u_epi_detail::fp32_to<half_t>(acc.v[2 * m + n][decltype(j)::value]);
                });
            });
        });
    }
};
} // namespace ck_tile
