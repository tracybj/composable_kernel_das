// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_k32_decode.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_policy.hpp"

namespace ck_tile {

// Preserve the 5008/7102 wave and operand layouts. One compressed B load
// produces two 16-byte stores. Use four A slots, two expanded B slots and
// prefetch packed B in registers while consuming the preceding stage.
struct W4A16NNGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr bool kTransposeOutput = true;
    static constexpr index_t kNumStagesA   = 4;
    static constexpr index_t kLdsBaseB     = kNumStagesA * kLdsBytesA;
    static constexpr index_t kNumStagesB   = 2;
    static constexpr index_t kPhaseCycle   = 4;
    static constexpr index_t kLdsBytes     = kLdsBaseB + kNumStagesB * kLdsBytesB;
};

template <class T, class Policy = W4A16NNPolicy<T>>
struct W4A16NNK32Pipeline
{
    using G       = W4A16NNGeometry;
    using AccTile = V7SmallMAccTile<G>;
    using Bytes8  = typename Policy::Bytes8;
    static_assert(G::kLdsBytes == 32768 && G::kStageK == 32);
    static_assert(G::kMTilesPerWave == 2 && G::kNTilesPerWave == 4);

    struct Address
    {
        v7u::buffer_rsrc_t a_rsrc;
        uint64_t a_pair;
        uint32_t a_base, a_kh, a_read[2], b_read[2], b_write;
        int b_pair, b_col;
    };

    CK_TILE_DEVICE static Address addresses(const V7UniformTileParams& p)
    {
        Address s;
        const unsigned tid    = threadIdx.x;
        const unsigned wid    = tid / 64;
        const unsigned lane   = tid % 64;
        const unsigned pitch  = p.a_stride * 2u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned row    = p.m_start + tid / 4;
        s.a_kh                = (lane & 3u) ^ ((lane >> 3) & 3u);
        const unsigned rem    = row * (pitch - stride) + s.a_kh * 16u;
        s.a_pair              = (row < static_cast<unsigned>(p.m) ? row : 0xffffffffu) |
                   (static_cast<uint64_t>(rem) << 32);
        s.a_rsrc           = v7u::make_buffer_rsrc(p.a_ptr, stride, p.m * pitch, true);
        s.a_base           = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned rho = lane & 15u;
        s.a_read[0]        = (wid / 2 * 32 + rho) * 64 + (((lane >> 4) ^ ((rho >> 1) & 3u)) * 16);
        s.a_read[1]        = s.a_read[0] + 1024;
        // V7 B layout: K rows 0..3,8..11,16..19,24..27 in slab 0,
        // their +4 counterparts in slab 1. Odd rows XOR the octet by four.
        s.b_pair                    = tid / 16;
        s.b_col                     = p.n_start + rho * 8;
        const unsigned k0           = 2 * s.b_pair;
        const unsigned physical_row = (k0 & 3u) + 4 * (k0 / 8) + 16 * ((k0 / 4) & 1u);
        s.b_write                   = G::kLdsBaseB + physical_row * 256 + rho * 16;
        const unsigned rk           = lane / 4;
#pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            const unsigned octet = (wid % 2) * 8 + 4 * i + (lane & 3u);
            s.b_read[i]          = G::kLdsBaseB + rk * 256 + 16 * (octet ^ (4 * (rk & 1u)));
        }
        return s;
    }

    CK_TILE_DEVICE static Bytes8 load_b(const V7UniformTileParams& p, const Address& s, int k)
    {
        Bytes8 v{0x88888888u, 0x88888888u};
        const int row = k / 2 + s.b_pair;
        if(row < p.k / 2 && s.b_col < p.n)
            __builtin_memcpy(
                &v, static_cast<const uint8_t*>(p.b_ptr) + row * p.b_stride + s.b_col, sizeof(v));
        return v;
    }

    CK_TILE_DEVICE static void
    load_a(const V7UniformTileParams& p, const Address& s, int k, unsigned slot)
    {
        const bool valid = k + static_cast<int>(s.a_kh) * 8 < p.k;
        const auto pair  = valid ? s.a_pair : (s.a_pair | 0xffffffffu);
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, pair, k * 2u, s.a_base + slot * G::kLdsBytesA);
    }

    CK_TILE_DEVICE static void publish_b(const Address& s, Bytes8 v, unsigned slot)
    {
        const auto even    = Policy::template unpack<0>(v);
        const auto odd     = Policy::template unpack<4>(v);
        const uint32_t dst = s.b_write + slot * G::kLdsBytesB;
        asm volatile("ds_write_b128 %0, %1\n\t"
                     "ds_write_b128 %2, %3 offset:256"
                     :
                     : "v"(dst), "v"(even), "v"(dst ^ 64u), "v"(odd)
                     : "memory");
    }

    CK_TILE_DEVICE static void sync()
    {
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<true>(0);
    }

    CK_TILE_DEVICE static void
    run_tail(const V7UniformTileParams& p, const Address& s, AccTile& acc, int start_k)
    {
        const auto first = load_b(p, s, start_k);
        load_a(p, s, start_k, 0);
        publish_b(s, first, 0);
        sync();
        unsigned slot = 0;
#pragma unroll 1
        for(int k = start_k; k < p.k; k += G::kStageK)
        {
            const int next = k + G::kStageK;
            Bytes8 packed{};
            if(next < p.k)
            {
                packed = load_b(p, s, next);
                load_a(p, s, next, slot ^ 1u);
            }
            uint32_t ar[2], br[2];
#pragma unroll
            for(int i = 0; i < 2; ++i)
            {
                ar[i] = s.a_read[i] + slot * G::kLdsBytesA;
                br[i] = s.b_read[i] + slot * G::kLdsBytesB;
            }
            v7u::vec4_bf16 av[4], bv[8];
            v7k32::read_b<G, 0>(br, bv);
            v7k32::read_a<G, 0>(ar, av);
            if(next < p.k)
                publish_b(s, packed, slot ^ 1u);
            v7u::wait_lds_data_arrived<false>(0);
#pragma unroll
            for(int h = 0; h < 2; ++h)
#pragma unroll
                for(int i = 0; i < G::kMmacPerStage; ++i)
                    acc.v[i] = v7u::mmac_w16<T>(bv[h * 4 + i % 4], av[h * 2 + i / 4], acc.v[i]);
            // D2L completion is tracked by VM. The workgroup barrier also
            // protects both slots against reuse by earlier finishing waves.
            v7u::wait_all_buffer_data_arrived<true>(0);
            slot ^= 1u;
        }
    }

    // In steady state, MMAC uses the previous operand bank (i-1).
    // LDS reads fill the other bank (i), packed B(i+1) expands to LDS,
    // and the global loads for i+3 reuse the now-free A slot of i-1.
    struct Prefetch
    {
        v7u::buffer_rsrc_t b_rsrc;
        uint32_t b_byte;
        int b_step;
        Bytes8 packed[G::kPhaseCycle];
    };

    template <int Slot>
    CK_TILE_DEVICE static void issue(const Address& s, Prefetch& f, int stage)
    {
        const unsigned b_offset = __builtin_amdgcn_readfirstlane(stage * f.b_step);
        const unsigned a_offset = __builtin_amdgcn_readfirstlane(stage * 64u);
        const unsigned m0       = __builtin_amdgcn_readfirstlane(s.a_base + Slot * G::kLdsBytesA);
        asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen"
                     : "=v"(f.packed[Slot])
                     : "v"(f.b_byte), "s"(f.b_rsrc), "s"(b_offset)
                     : "memory");
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, a_offset, m0);
    }

    template <int Pending>
    CK_TILE_DEVICE static void wait_pair(Bytes8& packed)
    {
        // One packed B load and one A direct-to-LDS request per wave per stage.
        asm volatile("s_waitcnt vmcnt(%1)" : "+v"(packed) : "n"(2 * Pending) : "memory");
    }

    struct Operands
    {
        v7u::vec4_bf16 a[4], b[8];
    };

    // Left is capped at four. Drain the last three slots without issuing
    // speculative loads, decreasing the number of outstanding request pairs.
    CK_TILE_DEVICE static void compute(const Operands& cur, AccTile& acc)
    {
#pragma unroll
        for(int h = 0; h < 2; ++h)
#pragma unroll
            for(int j = 0; j < G::kMmacPerStage; ++j)
            {
                acc.v[j] = v7u::mmac_w16<T>(cur.b[h * 4 + j % 4], cur.a[h * 2 + j / 4], acc.v[j]);
                if(j == 0 && h == 0)
                    v7u::set_prio<3>();
            }
        v7u::set_prio<1>();
    }

    template <int Slot, int Left = 4, bool First = false, bool Early = false>
    CK_TILE_DEVICE static void
    step(const Address& s, Prefetch& f, AccTile& acc, Operands (&bank)[2], int i)
    {
        constexpr int next    = (Slot + 1) % G::kPhaseCycle;
        constexpr int pending = Left >= 4 ? 2 : Left - 2;
        auto& in              = bank[Slot % 2];
        auto& cur             = bank[next % 2];
        if constexpr(Early)
        {
            compute(cur, acc);
            __builtin_amdgcn_sched_barrier(0);
        }
        v7k32::read_b<G, (Slot % 2) * G::kLdsBytesB>(s.b_read, in.b);
        v7k32::read_a<G, Slot * G::kLdsBytesA>(s.a_read, in.a);
        if constexpr(Left >= 4)
            issue<(Slot + 3) % G::kPhaseCycle>(s, f, i + 3);

        if constexpr(Left > 1)
        {
            wait_pair<pending>(f.packed[next]);
            publish_b(s, f.packed[next], next % 2);
        }
        if constexpr(!Early && !First)
        {
            __builtin_amdgcn_sched_barrier(0);
            compute(cur, acc);
        }
        // All waves must finish reading the current slots before reuse.
        // The last step only consumes registers and stores its own output.
        v7u::wait_lds_data_arrived<(Left > 1)>(0);
        if constexpr(Left == 1)
            compute(in, acc);
    }

    template <bool Early>
    CK_TILE_DEVICE static void
    loop(const Address& s, Prefetch& f, AccTile& acc, Operands (&bank)[2], int stages, int start)
    {
#pragma unroll 1
        for(int i = 0; i < stages - 4; i += 4)
        {
            start += 4;
            if(start == stages)
                start = 0;
            step<1, 4, false, Early>(s, f, acc, bank, start - 3);
            step<2, 4, false, Early>(s, f, acc, bank, start - 2);
            step<3, 4, false, Early>(s, f, acc, bank, start - 1);
            step<0, 4, false, Early>(s, f, acc, bank, start);
        }
    }

    CK_TILE_DEVICE static void
    run_blocks(const V7UniformTileParams& p, const Address& s, AccTile& acc, int stages)
    {
        Prefetch f;
        f.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, 0, p.k / 2 * p.b_stride, false);
        // N is divisible by 16. Invalid 8-column spans never contribute to C.
        f.b_byte = s.b_pair * p.b_stride + (s.b_col < p.n ? s.b_col : p.n - 8);
        f.b_step = 16 * p.b_stride;
        // Rotate the complete K128 groups only. The masked tail stays at the end.
        int start = p.n <= 1024 && stages >= 16 ? (blockIdx.z & 3) * 4 : 0;
        issue<0>(s, f, start);
        issue<1>(s, f, start + 1);
        issue<2>(s, f, start + 2);
        wait_pair<2>(f.packed[0]);
        publish_b(s, f.packed[0], 0);
        v7u::wait_lds_data_arrived<true>(0);
        Operands bank[2];
        step<0, 4, true>(s, f, acc, bank, start);
        // Stagger BF16 compute and unpack across waves at identical barriers.
        if(threadIdx.x < 128)
            loop<true>(s, f, acc, bank, stages, start);
        else
            loop<false>(s, f, acc, bank, stages, start);
        step<1, 3>(s, f, acc, bank, 0);
        step<2, 2>(s, f, acc, bank, 0);
        step<3, 1>(s, f, acc, bank, 0);
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc)
    {
        constexpr int period = G::kPhaseCycle * G::kStageK;
        const int prefix     = p.k / period * period;
        const Address s      = addresses(p);
        if(prefix != 0)
            run_blocks(p, s, acc, prefix / G::kStageK);
        if(prefix != p.k)
        {
            // The tail reuses the LDS ring. Finish all prefix reads first.
            v7u::wait_all_warp_arrived();
            run_tail(p, s, acc, prefix);
        }
    }
};
} // namespace ck_tile
