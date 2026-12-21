// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_fp16_nn_m32_panels.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"

namespace ck_tile {
template <typename P, int Stages, int Depth>
struct Fp16M32CheckedSchedule;

// Keep 7330's paired A transactions, register banks, transposed MMAC order and
// store. The first four waves share one 128-column panel, the fifth owns its
// own 32 columns. Both B halves hold 5 * 1024 bytes in the same LDS slot.
template <int N, int Depth>
struct Fp16M32Columns
{
    static constexpr int Stages = 48;
    static_assert((N == 3072 || N == 4096) && Depth == 4);
    using R = tensor_layout::gemm::RowMajor;
    using C = GemmConfigV7SmallExperiment<1>;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        C, R, R, R, half_t, half_t, float, half_t>::Problem;
    using Checked = Fp16M32CheckedSchedule<Problem, Stages, Depth>;
    using Acc = typename Checked::AccTile;
    using A = typename Checked::AOpBank;
    using B = typename Checked::BOpBank;
    struct G : Fp16M32PanelGeometry<4>
    {
        static constexpr int kBlockN = 160, kWaves = 5, kThreads = 320;
        static constexpr int kNumStagesB = Depth;
        static constexpr int kLdsBytesB = kBlockN * 32 * 2;
        static constexpr int kLdsBaseA = kNumStagesB * kLdsBytesB;
        static constexpr int kLdsBytes = kLdsBaseA + 4 * kLdsBytesA;
    };
    struct State : Checked::Addr
    {
        unsigned wave;
    };
    static constexpr int kBlockSize = G::kThreads, kMinOccupancy = 1;
    static constexpr int kLdsBytes = G::kLdsBytes;
    static_assert(kLdsBytes == 49152);

    template <int I>
    CK_TILE_DEVICE static void issue_b(const State& s, int stage)
    {
        const unsigned m0 =
            __builtin_amdgcn_readfirstlane(s.m0_b_base + (I % Depth) * G::kLdsBytesB);
        const unsigned off = __builtin_amdgcn_readfirstlane(stage * 32u * N * 2u);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, off, m0);
        v7u::buffer_load_dwordx4_idxen_lds(
            s.b_rsrc, s.b_pair, off + 4u * N * 2u, m0 + G::kLdsBytesB / 2);
    }

    template <int NextB, bool NextA>
    CK_TILE_DEVICE static void publish(const State& s)
    {
        // The fifth wave never loads A. It has one fewer outstanding request
        // than the loaders when a younger pair of A panels is in flight.
        if(NextA && s.wave < 4)
            v7u::wait_all_buffer_data_arrived<false>(2 * NextB + 1);
        else
            v7u::wait_all_buffer_data_arrived<false>(2 * NextB);
        v7u::wait_all_warp_arrived();
    }

    template <int I>
    CK_TILE_DEVICE static void read(const State& s, A& a, B& b)
    {
        v7k32::read_b<G, (I % Depth) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        Checked::template read_a<(I % 4) * G::kLdsBytesA>(s, a[I % 2]);
    }

    template <int I, int Left>
    CK_TILE_DEVICE static void step(const State& s, int start, Acc& acc, A& a, B& b)
    {
        constexpr bool refill = I % 2 == 1 && Left > 3;
        if constexpr(refill)
            if(s.wave < 4)
                Checked::issue_load_a(s, start + I + 3, ((I + 3) % 4) * G::kLdsBytesA);
        if constexpr(Left > Depth)
            issue_b<I>(s, start + I + Depth);
        if constexpr(Left > 1)
            read<I + 1>(s, a, b);
        Checked::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(Left > 2)
        {
            constexpr int tail = Left - 3 < Depth - 2 ? Left - 3 : Depth - 2;
            publish<tail, refill>(s);
        }
    }

    CK_TILE_DEVICE static void dense(const V7UniformTileParams& p, unsigned wid, Acc& acc)
    {
        State s;
        s.wave = wid;
        const unsigned lane = threadIdx.x % 64;
        const unsigned rk = lane / 4;
        const bool stripe = wid == 4;
        constexpr unsigned pitch_b = N * 2u;
        const unsigned stride_b = v7u::fast_srd_stride(pitch_b);
        const unsigned line = stripe ? rk : 4 * wid + lane / 16;
        const unsigned k = (line & 3u) + 8u * (line / 4);
        const unsigned swizzle = (lane % 4) ^ (2u * (rk & 1u));
        const unsigned col = p.n_start + (stripe ? 128u + 8u * swizzle
                                                   : 8u * ((lane & 15u) ^ (4u * (line & 1u))));
        // A partial cluster can leave wave 4 without an output stripe. Keep
        // its load valid and let it participate in every workgroup barrier.
        const unsigned src = col < N ? col : 0u;
        const unsigned offset = k * (pitch_b - stride_b) + src * 2u;
        s.b_pair = k | (static_cast<uint64_t>(offset) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, stride_b, Stages * 32u * pitch_b, false);
        s.m0_b_base = wid * 1024u;
        issue_b<0>(s, 0);
        __builtin_amdgcn_sched_barrier(0);

        constexpr unsigned pitch = Stages * 64u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned ar = (wid % 2) * 16 + rk;
        const unsigned kh = (lane % 4) ^ ((ar / 2) % 4);
        const unsigned ao = ar * (pitch - stride) + 16 * kh + (wid / 2) * 64;
        s.a_pair = ar | (static_cast<uint64_t>(ao) << 32);
        s.a_rsrc = v7u::make_buffer_rsrc(p.a_ptr, stride, 32u * pitch, true);
        s.m0_a_base = G::kLdsBaseA + wid * 1024u;
        if(!stripe)
            Checked::issue_load_a(s, 0, 0);
        issue_b<1>(s, 1);
        if(!stripe)
            Checked::issue_load_a(s, 2, 2 * G::kLdsBytesA);
        static_for<2, Depth, 1>{}([&](auto i) { issue_b<decltype(i)::value>(s, i); });

        const unsigned r = lane % 16;
        s.a_rd[0] = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u;
        s.a_rd[1] = s.a_rd[0] + 1024u;
        s.b_rb[0] = stripe ? 4096u + rk * 64u + 16u * swizzle
                           : rk * 256u + 16u * ((wid * 4u + lane % 4) ^ (4u * (rk & 1u)));
        A a;
        B b;
        publish<Depth - 1, true>(s);
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        publish<Depth - 2, true>(s);
        // One complete period of both LDS rings preserves register parity.
        constexpr int cycle = Depth;
        constexpr int main = Stages - cycle;
#pragma clang loop unroll(disable)
        for(int start = 0; start < main; start += cycle)
            static_for<0, cycle, 1>{}([&](auto i) {
                step<decltype(i)::value, Depth + 1>(s, start, acc, a, b);
            });
        static_for<0, Stages - main, 1>{}([&](auto i) {
            step<decltype(i)::value, Stages - main - decltype(i)::value>(s, main, acc, a, b);
        });
    }

    template <typename D>
    CK_TILE_DEVICE static void run_tile(const D& d, int tile, int)
    {
        V7UniformTileParams p{d.as_ptr[0], d.bs_ptr[0], d.e_ptr, d.M, d.N, d.K,
                              d.stride_As[0], d.stride_Bs[0], d.stride_E, 0, 0};
        const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        // Four workgroups cover 640 columns. The main panels start at
        // 0, 128, 256, 384 and wave 4 fills 512, 544, 576, 608.
        // Both the scalar path and the store add wave * 32 to this origin.
        p.n_start = tile / 4 * 640 + (wave == 4 ? 384 + tile % 4 * 32 : tile % 4 * 128);
        const bool live = p.n_start + wave * 32u < N;
        Acc acc{};
        if(p.a_stride == Stages * 32 && p.b_stride == N &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) == 0)
            dense(p, wave, acc);
        else if(live)
            Checked::scalar(p, acc);
        if(live)
            Fp16M32PanelStore<Acc, 4>::store_tile(p, acc, nullptr);
    }
};

template <int N, int Depth>
int launch_fp16_m32_columns(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    constexpr int tpg = (N + 159) / 160;
    return launch_bf16_nn_decode_grid<Fp16M32Columns<N, Depth>, tpg>(
        args, p.group_count, stream, static_cast<uint64_t>(p.group_count) * tpg, tpg);
}
} // namespace ck_tile
