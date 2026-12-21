// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile {
// Four waves compute either a 2x2 grid or four disjoint column stripes.
// Both paths use the same two A panels, three B panels and K32 MMAC order.
template <typename P, int Layout>
struct Fp16M64PanelProblem : P {};

template <int Layout>
struct Fp16M64PanelGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr index_t kWaveTileM = Layout == 1 ? 32 : 64;
    static constexpr index_t kWaveTileN = Layout == 1 ? 64 : 32;
    static constexpr index_t kMTilesPerWave = kWaveTileM / 16;
    static constexpr index_t kNTilesPerWave = kWaveTileN / 16;
    static constexpr index_t kLdsBaseB = 0, kLdsBaseA = 3 * kLdsBytesB;
    static_assert(kLdsBaseA + 2 * kLdsBytesA == 32768);
    static_assert(kMTilesPerWave * kNTilesPerWave == kMmacPerStage);
};

template <typename P, int Layout>
struct V7S2A3BGeometryOf<Fp16M64PanelProblem<P, Layout>>
{
    using type = Fp16M64PanelGeometry<Layout>;
};

template <typename P, int N, int Stages, int Layout>
struct Fp16M64PanelSchedule : Bf16NNScheduleV7SmallMK32S2A3B<Fp16M64PanelProblem<P, Layout>, false, Stages>
{
    using Base = Bf16NNScheduleV7SmallMK32S2A3B<Fp16M64PanelProblem<P, Layout>, false, Stages>;
    using typename Base::G;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    struct State : Addr
    {
        uint32_t rd[G::kMTilesPerWave];
    };

    struct EarlyState : State
    {
        v7u::vec8_bf16 pending[2];
        unsigned write_a;
    };

    template <int Bank>
    CK_TILE_DEVICE static void fetch_a(EarlyState& s, int panel)
    {
        const unsigned off = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(panel) * 64u);
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 idxen offen"
                     : "=&v"(s.pending[Bank]) : "v"(s.a_pair), "s"(s.a_rsrc), "s"(off) : "memory");
    }

    template <int I>
    CK_TILE_DEVICE static void read(const State& s, AOpBank& a, BOpBank& b)
    {
        v7k32::read_b<G, (I % 3) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        v7m128k32::read_a<G, (I % 2) * G::kLdsBytesA>(s.rd, a[I % 2]);
    }

    // The previous barrier releases both slots for I. We have
    // A[I+2] in flight in registers, so it can issue A[I+3] alongside B[I+3].
    template <int I, int Left>
    CK_TILE_DEVICE static void step(EarlyState& s,
                                    int start, AccTile& acc, AOpBank& a, BOpBank& b)
    {
        if constexpr(Left >= 4)
            fetch_a<(I + 3) % 2>(s, start + I + 3);
        if constexpr(Left >= 4)
            Base::issue_load_b(s, start + I + 3, (I % 3) * G::kLdsBytesB);
        if constexpr(Left >= 2)
            read<I + 1>(s, a, b);
        Base::mmac_tile(acc, a, b, I % 2);
        if constexpr(Left >= 3)
        {
            // A[I+2] is older than both B[I+2] requests and all three
            // requests of I+3. During drain only the former two remain.
            v7u::wait_all_buffer_data_arrived<false>(Left >= 4 ? 5 : 2);
            asm volatile("ds_write_b128 %0, %1 offset:%2"
                         :: "v"(s.write_a), "v"(s.pending[I % 2]), "n"((I % 2) * G::kLdsBytesA)
                         : "memory");
        }
        if constexpr(Left >= 2)
            v7u::wait_lds_data_arrived<false>(0);
        if constexpr(Left >= 3)
        {
            v7u::wait_all_buffer_data_arrived<false>(Left >= 4 ? 3 : 0);
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_panels(const V7UniformTileParams& p, AccTile& acc)
    {
        static_assert(Stages >= 9 && N % 128 == 0);
        constexpr unsigned cols = G::kBlockN / G::kWaveTileN;
        const unsigned lane = threadIdx.x % 64;
        const unsigned wid = threadIdx.x / 64;
        EarlyState s;
        s.b_stride_bytes = p.b_stride * 2;
        s.m0_b_base = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned row = wid * 4 + lane / 16;
        const unsigned b_k = (row & 3u) + 8u * (row / 4);
        const unsigned col = static_cast<unsigned>(p.n_start) + 8 * ((lane & 15u) ^ (4u * (row & 1u)));
        const unsigned pitch_b = s.b_stride_bytes;
        const unsigned stride_b = v7u::fast_srd_stride(pitch_b);
        const unsigned b_off = b_k * (pitch_b - stride_b) + col * 2u;
        s.b_pair = b_k | (static_cast<uint64_t>(b_off) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, stride_b, Stages * 32u * pitch_b, false);
        Base::issue_load_b(s, 0, 0);
        __builtin_amdgcn_sched_barrier(0);

        const unsigned pitch = p.a_stride * 2u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned a_row = wid * 16 + lane / 4;
        const unsigned a_kh = (lane % 4) ^ ((a_row / 2) % 4);
        const unsigned offset = a_row * (pitch - stride) + a_kh * 16;
        s.a_pair = a_row | (static_cast<uint64_t>(offset) << 32);
        s.a_rsrc = v7u::make_buffer_rsrc(p.a_ptr, stride, 64u * pitch, true);
        s.m0_a_base = __builtin_amdgcn_readfirstlane(G::kLdsBaseA + wid * 1024);
        Base::issue_load_a(s, 0, 0);
        Base::issue_load_b(s, 1, G::kLdsBytesB);
        Base::issue_load_a(s, 1, G::kLdsBytesA);
        fetch_a<0>(s, 2);
        s.write_a = G::kLdsBaseA + threadIdx.x * 16u;
        Base::issue_load_b(s, 2, 2 * G::kLdsBytesB);

        const unsigned r = lane % 16;
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            s.rd[m] = G::kLdsBaseA + (wid / cols * G::kWaveTileM + r) * 64u +
                      ((lane / 16) ^ ((r / 2) % 4)) * 16u + m * 1024u;
        });
        static_for<0, G::kNTilesPerWave / 2, 1>{}([&](auto n) {
            const unsigned octet = wid % cols * (G::kWaveTileN / 8) + 4 * n + lane % 4;
            s.b_rb[n] = (lane / 4) * 256u + 16u * (octet ^ (4u * ((lane / 4) & 1u)));
        });
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(6);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(3);
        v7u::wait_all_warp_arrived();
        constexpr int main = (Stages - 3) / 6 * 6;
#pragma clang loop unroll(disable)
        for(int k = 0; k < main; k += 6)
            static_for<0, 6, 1>{}([&](auto i) { step<decltype(i)::value, 4>(s, k, acc, a, b); });
        static_for<0, Stages - main, 1>{}([&](auto i) {
            step<decltype(i)::value, Stages - main - decltype(i)::value>(s, main, acc, a, b);
        });
    }
};
} // namespace ck_tile
