// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_fp16_nn_m64_panels.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"

namespace ck_tile {
// Each wave computes 64x32. The first four waves share A with all waves.
// Four K32 panels overlap B and A loads with the preceding MMACs.
template <int Stages>
struct Fp16M64AlignedTile
{
    // Four initial K32 loads and a steady loop in groups of four.
    static_assert(Stages >= 8 && Stages % 4 == 0);
    static constexpr int Waves = 5;
    struct G : Fp16M64PanelGeometry<2>
    {
        static constexpr int kWaves = Waves, kBlockN = 32 * Waves;
        static constexpr int kLdsBytesB = 2048 * Waves;
        static constexpr int kLdsBaseA = 4 * kLdsBytesB;
        static constexpr int kLdsBytes = kLdsBaseA + 4 * kLdsBytesA;
    };
    using C = GemmConfigV7SmallExperiment<1>;
    using R = tensor_layout::gemm::RowMajor;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        C, R, R, R, half_t, half_t, float, half_t>::Problem;
    using Base = Fp16M64PanelSchedule<Problem, 128, Stages, 2>;
    using A = typename Base::AOpBank;
    using B = typename Base::BOpBank;
    using Acc = typename Base::AccTile;
    struct State : Base::State
    {
        unsigned wave, delta;
    };
    static constexpr int kBlockSize = 64 * Waves;
    static constexpr int kMinOccupancy = 1;
    static constexpr int kLdsBytes = G::kLdsBytes;
    static_assert(kLdsBytes <= 65536);

    template <int I>
    CK_TILE_DEVICE static void issue(const State& s, int stage)
    {
        constexpr unsigned slot = (I % 4) * G::kLdsBytesB;
        const unsigned addr = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        const unsigned off = __builtin_amdgcn_readfirstlane(stage * 32u * s.b_stride_bytes);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, off, addr);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, off + s.delta, addr + Waves * 1024u);
        if(s.wave < 4)
            Base::issue_load_a(s, stage, (I % 4) * G::kLdsBytesA);
    }

    template <int Panels>
    CK_TILE_DEVICE static void publish(const State& s)
    {
        // A full panel is two B transactions everywhere, plus one A on waves 0..3.
        if(Panels == 0 || s.wave < 4)
            v7u::wait_all_buffer_data_arrived<false>(3 * Panels);
        else
            v7u::wait_all_buffer_data_arrived<false>(2 * Panels);
        v7u::wait_all_warp_arrived();
    }

    template <int I>
    CK_TILE_DEVICE static void read(const State& s, A& a, B& b)
    {
        v7k32::read_b<G, (I % 4) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        v7m128k32::read_a<G, (I % 4) * G::kLdsBytesA>(s.rd, a[I % 2]);
    }

    template <int I, bool Drain>
    CK_TILE_DEVICE static void step(const State& s, int stage, Acc& acc, A& a, B& b)
    {
        if constexpr(!Drain || I < 3)
            read<I + 1>(s, a, b);
        if constexpr(!Drain)
            issue<I>(s, stage + I + 4);
        Base::mmac_tile(acc, a, b, I % 2);
        if constexpr(!Drain || I < 3)
            v7u::wait_lds_data_arrived<false>(0);
        if constexpr(!Drain)
            publish<2>(s);
        else if constexpr(I < 2)
            publish<1 - I>(s);
    }

    CK_TILE_DEVICE static void fast(const V7UniformTileParams& p, unsigned wave, Acc& acc)
    {
        State s;
        const unsigned lane = threadIdx.x % 64;
        s.wave = wave;
        s.b_stride_bytes = 2 * p.b_stride;
        const unsigned pitch = s.b_stride_bytes;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned rk = lane / 4;
        const bool stripe = wave >= 4;
        // Waves 0..3 load the 128-column panel together. The last wave
        // reads its own 32-column stripe and shares the same A operands.
        const unsigned swizzle = (lane % 4) ^ ((rk & 1u) * 2u);
        const unsigned row = 4 * wave + lane / 16;
        // The two A operands per lane are K[8*q:8*q+4] and K[8*q+4:8*q+8].
        // Preserve the same interleave when a wave loads its own B stripe.
        const unsigned line = stripe ? rk : row;
        const unsigned k = (line & 3u) + 8u * (line / 4);
        const unsigned col = p.n_start + (stripe ? wave * 32u + 8u * swizzle
                                                : 8u * ((lane & 15u) ^ (4u * (row & 1u))));
        // Redirect inactive columns to a valid vector. Only live stripes issue stores.
        const unsigned src = col < static_cast<unsigned>(p.n) ? col : 0u;
        const unsigned offset = k * (pitch - stride) + src * 2u;
        s.b_pair = k | (static_cast<uint64_t>(offset) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, stride, Stages * 32u * pitch, false);
        s.delta = __builtin_amdgcn_readfirstlane(4u * pitch);
        s.m0_b_base = wave * 1024u;
        s.b_rb[0] = stripe ? wave * 1024u + rk * 64u + 16u * swizzle
                           : rk * 256u + 16u * ((wave * 4u + lane % 4) ^ (4u * (rk & 1u)));
        const unsigned a_pitch = Stages * 64u;
        const unsigned a_stride = v7u::fast_srd_stride(a_pitch);
        const unsigned ar = wave * 16 + lane / 4;
        const unsigned kh = (lane % 4) ^ ((ar / 2) % 4);
        const unsigned ao = ar * (a_pitch - a_stride) + 16 * kh;
        s.a_pair = ar | (static_cast<uint64_t>(ao) << 32);
        s.a_rsrc = v7u::make_buffer_rsrc(p.a_ptr, a_stride, 64u * a_pitch, true);
        s.m0_a_base = G::kLdsBaseA + wave * 1024u;
        static_for<0, 4, 1>{}([&](auto i) { issue<decltype(i)::value>(s, i); });
        const unsigned r = lane % 16;
        static_for<0, 4, 1>{}([&](auto m) {
            s.rd[m] = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u + m * 1024u;
        });
        A a;
        B b;
        publish<3>(s);
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        // Do not reuse slot zero until every wave has read the shared operands.
        // Later slots use the barrier at the end of the preceding step.
        publish<2>(s);
#pragma clang loop unroll(disable)
        for(int stage = 0; stage < Stages - 4; stage += 4)
            static_for<0, 4, 1>{}([&](auto i) {
                step<decltype(i)::value, false>(s, stage, acc, a, b);
            });
        static_for<0, 4, 1>{}([&](auto i) {
            step<decltype(i)::value, true>(s, Stages - 4, acc, a, b);
        });
        // Retire all shared operands before wave-local stores reuse LDS.
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }

    CK_TILE_DEVICE static void scalar(const V7UniformTileParams& p, int start, Acc& acc)
    {
        const int lane = threadIdx.x % 64;
        const auto* a = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b = static_cast<const uint16_t*>(p.b_ptr);
#pragma clang loop unroll(disable)
        for(int t = 0; t < Stages * 32; t += 16)
        {
            const int k = t + 4 * (lane / 16);
            v7u::vec4_bf16 av[4], bv[2];
            static_for<0, 4, 1>{}([&](auto m) {
                __builtin_memcpy(&av[m], a + static_cast<int64_t>(lane % 16 + 16 * m) * p.a_stride + k,
                                 sizeof(av[m]));
            });
            static_for<0, 2, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[n][decltype(j)::value] = b[static_cast<int64_t>(k + j) * p.b_stride +
                                                    start + lane % 16 + 16 * n];
                });
            });
            static_for<0, 8, 1>{}([&](auto j) {
                acc.v[j] = v7u::mmac_w16<half_t>(av[j / 2], bv[j % 2], acc.v[j]);
            });
        }
    }

    template <typename D>
    CK_TILE_DEVICE static void run_tile(const D& d, int tile, int)
    {
        V7UniformTileParams p{d.as_ptr[0], d.bs_ptr[0], d.e_ptr, d.M, d.N, d.K,
                              d.stride_As[0], d.stride_Bs[0], d.stride_E, 0, 0};
        const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        // The original loader and store both add 32*wave to this origin.
        // The first four waves see one shared 128-column panel. The fifth
        // selects its own disjoint 32-column panel in the same group.
        // Each set of four blocks covers 640 columns. The shared panels start
        // at offsets 0, 128, 256, 384. Stripes start at 512, 544, 576, 608.
        // For a partial set, N % 128 == 0 guarantees full main panels. All
        // waves reach the fast-path barriers before inactive stripes exit.
        const int cluster = tile / 4 * 640;
        const int pos = tile % 4;
        p.n_start = cluster + (wave == 4 ? 384 + pos * 32 : pos * 128);
        const int first = p.n_start + static_cast<int>(wave * 32);
        Acc acc{};
        if(p.a_stride == Stages * 32 && p.b_stride == p.n &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) == 0)
            fast(p, wave, acc);
        else if(first < p.n)
            scalar(p, first, acc);
        if(first >= p.n)
            return;
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0 &&
           p.d_stride <= 0x7fffffff / 64)
        {
            GroupedGemmV7DecodePackedFp16Epilogue<G, Acc, true, false>::store_tile(p, acc, nullptr);
            return;
        }
        const int lane = threadIdx.x % 64;
        auto* out = static_cast<half_t*>(p.d_ptr);
        static_for<0, 8, 1>{}([&](auto t) {
            static_for<0, 4, 1>{}([&](auto j) {
                out[static_cast<int64_t>(lane % 16 + (t / 2) * 16) * p.d_stride +
                    first + lane / 16 + (t % 2) * 16 + j * 4] =
                    v7u_epi_detail::fp32_to<half_t>(acc.v[t][decltype(j)::value]);
            });
        });
    }
};
} // namespace ck_tile
