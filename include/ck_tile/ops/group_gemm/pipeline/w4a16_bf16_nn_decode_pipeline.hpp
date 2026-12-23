// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_policy.hpp"

namespace ck_tile {

// A wave owns all M rows and 64 independent N columns. Each stage puts
// 16 rows of 64 packed bytes directly in private LDS. All waves share A.
template <int Rows>
struct W4A16NNDecodeGeometry
{
    static_assert(Rows == 1 || Rows == 2);
    static constexpr int Waves             = 4;
    static constexpr int Depth             = 4;
    static constexpr int kMTilesPerWave    = Rows;
    static constexpr int kBlockM           = Rows * 16;
    static constexpr int kBlockN           = Waves * 64;
    static constexpr int kStageK           = 32;
    static constexpr int kThreads          = Waves * 64;
    static constexpr int kLdsBytes         = (Waves + 2 * Rows) * Depth * 1024;
    static constexpr int kMmacPerStage     = Rows * 4;
    static constexpr bool kTransposeOutput = true;
};

template <class T, int Rows>
struct W4A16NNDecodePipeline
{
    using G                    = W4A16NNDecodeGeometry<Rows>;
    static constexpr int Waves = G::Waves;
    static constexpr int Depth = G::Depth;
    using AccTile              = V7SmallMAccTile<G>;
    using Policy               = W4A16NNDecodePolicy<T>;
    using V8                   = typename Policy::V8;
    using Words                = typename Policy::Words;

    struct Address
    {
        v7u::buffer_rsrc_t a, b;
        uint64_t pair[Rows];
        unsigned b_offset, b_step, wave_base, read, ra, wa;
    };

    struct Stage
    {
        V8 a[Rows];
    };

    CK_TILE_DEVICE static Address addresses(const V7UniformTileParams& p)
    {
        const unsigned lane   = threadIdx.x % 64;
        const unsigned wave   = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const unsigned pitch  = p.a_stride * 2u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        Address s;
        s.a = v7u::make_buffer_rsrc(p.a_ptr, stride, p.m * pitch, true);
#pragma unroll
        for(int r = 0; r < Rows; ++r)
        {
            const unsigned m      = r * 16 + lane / 4;
            const unsigned offset = m * (pitch - stride) + ((lane & 3) ^ ((lane >> 3) & 3)) * 16;
            s.pair[r]             = (m < static_cast<unsigned>(p.m) ? m : 0xffffffffu) |
                        (static_cast<uint64_t>(offset) << 32);
        }
        s.b                = v7u::make_buffer_rsrc(p.b_ptr, 0, (p.k / 2) * p.b_stride, false);
        const unsigned col = p.n_start + wave * 64 + (lane & 3) * 16;
        s.b_offset  = (lane / 4) * p.b_stride + (col < static_cast<unsigned>(p.n) ? col : 0u);
        s.b_step    = p.b_stride;
        s.wave_base = wave * Depth * 1024;
        s.wa        = Waves * Depth * 1024 + wave * 1024;
        s.ra   = Waves * Depth * 1024 + (lane & 15) * 64 + ((lane >> 4) ^ ((lane >> 1) & 3)) * 16;
        s.read = s.wave_base + lane * 16;
        return s;
    }

    // Offsets into K are in logical elements. B packs two per byte.
    template <int Slot>
    CK_TILE_DEVICE static void issue_b(const Address& s, int stage)
    {
        v7u::buffer_load_dwordx4_offen_lds(
            s.b, s.b_offset, (stage / 2) * s.b_step, s.wave_base + Slot * 1024);
    }

    CK_TILE_DEVICE static void issue_a(const Address& s, int start, unsigned base)
    {
        const unsigned offset = __builtin_amdgcn_readfirstlane(start * 2u + threadIdx.x / 64 * 64u);
#pragma unroll
        for(int r = 0; r < Rows; ++r)
            v7u::buffer_load_dwordx4_idxen_lds(
                s.a, s.pair[r], offset, s.wa + base + r * Depth * 1024);
    }

    template <int Slot, int Pending>
    CK_TILE_DEVICE static Words read(const Address& s, Stage& cur, unsigned base)
    {
        if constexpr(Slot != 0)
            asm volatile("s_waitcnt vmcnt(%0)" : : "n"(Pending) : "memory");
        Words b;
        asm volatile("ds_read_m32x16_b16 %0, %1 offset:%2"
                     : "=v"(b)
                     : "v"(s.read), "n"(Slot * 1024)
                     : "memory");
        asm volatile("ds_read_b128 %0, %1 offset:%2"
                     : "=v"(cur.a[0])
                     : "v"(s.ra + base), "n"(Slot * 1024)
                     : "memory");
        if constexpr(Rows == 2)
            asm volatile("ds_read_b128 %0, %1 offset:%2"
                         : "=v"(cur.a[1])
                         : "v"(s.ra + base), "n"((Depth + Slot) * 1024)
                         : "memory");
        return b;
    }

    CK_TILE_DEVICE static void compute(Stage& cur, Words b, AccTile& acc)
    {
        // One transposed 16-bit element holds adjacent N columns, both
        // containing an even and odd K nibble. Group each K parity for MMAC.
        if constexpr(Rows == 1)
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(b), "+v"(cur.a[0]) : : "memory");
        else
            asm volatile("s_waitcnt lgkmcnt(0)"
                         : "+v"(b), "+v"(cur.a[0]), "+v"(cur.a[1])
                         :
                         : "memory");
        v7u::vec4_bf16 a[Rows][2];
#pragma unroll
        for(int r = 0; r < Rows; ++r)
        {
            const V8 x = cur.a[r];
            a[r][0]    = __builtin_shufflevector(x, x, 0, 2, 4, 6);
            a[r][1]    = __builtin_shufflevector(x, x, 1, 3, 5, 7);
        }

#pragma unroll
        for(int f = 0; f < 2; ++f)
        {
#pragma unroll
            for(int h = 0; h < 2; ++h)
            {
                const auto v =
                    h == 0 ? Policy::template unpack<0>(b, f) : Policy::template unpack<4>(b, f);
#pragma unroll
                for(int r = 0; r < Rows; ++r)
                {
                    const int j = r * 4 + f * 2;
                    acc.v[j]    = v7u::mmac_w16<T>(
                        __builtin_shufflevector(v, v, 0, 1, 2, 3), a[r][h], acc.v[j]);
                    acc.v[j + 1] = v7u::mmac_w16<T>(
                        __builtin_shufflevector(v, v, 4, 5, 6, 7), a[r][h], acc.v[j + 1]);
                }
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc)
    {
        const Address s = addresses(p);
        static_assert(Depth == Waves && Depth == 4);
        constexpr unsigned group = Depth * Rows * 1024;
        unsigned base            = 0;
        // Stagger independent experts by whole K128 groups to spread B
        // requests. Only rotate complete groups, keeping scale per output.
        const unsigned start = p.k % 512 == 0 ? (blockIdx.z & 3u) * 128 : 0;
        // Pad only the first group to K128. Discard invalid A subrows via
        // the resource descriptor and redirect their unused B loads to byte 0.
        const unsigned head = (p.k - 1) % 128 + 1;
        const unsigned lane = threadIdx.x % 64;
        const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const unsigned kh   = (lane & 3) ^ ((lane >> 3) & 3);
#pragma unroll
        for(int r = 0; r < Rows; ++r)
        {
            const auto pair = wave * 32 + kh * 8 < head ? s.pair[r] : (s.pair[r] | 0xffffffffu);
            v7u::buffer_load_dwordx4_idxen_lds(
                s.a, pair, wave * 32 < head ? start * 2 + wave * 64 : 0, s.wa + r * Depth * 1024);
        }
        static_for<0, Depth, 1>{}([&](auto i) {
            const unsigned b_row = i * 16u + lane / 4;
            const unsigned off   = b_row < head / 2 ? s.b_offset + i * 16u * s.b_step : 0;
            v7u::buffer_load_dwordx4_offen_lds(
                s.b, off, start / 2 * s.b_step, s.wave_base + i * 1024);
        });
#pragma unroll 1
        for(unsigned k = head; k < static_cast<unsigned>(p.k); k += 128)
        {
            // A and B0 are ready. The three pending requests are B1..B3.
            // The barrier protects shared A across waves. B is wave-local.
            v7u::wait_all_buffer_data_arrived<true>(Depth - 1);
            unsigned pos = k + start;
            if(pos >= static_cast<unsigned>(p.k))
                pos -= p.k;
            issue_a(s, pos, base ^ group);
            static_for<0, Depth, 1>{}([&](auto i) {
                Stage x;
                // The next A bank contributes Rows additional VM requests.
                auto b = read<i.value, Depth - 1 + Rows>(s, x, base);
                compute(x, b, acc);
                issue_b<i.value>(s, pos + i * 32);
            });
            base ^= group;
        }
        v7u::wait_all_buffer_data_arrived<true>(Depth - 1);
        static_for<0, Depth, 1>{}([&](auto i) {
            Stage x;
            auto b = read<i.value, Depth - 1 - i.value>(s, x, base);
            compute(x, b, acc);
        });
        // MMAC consumes values from the entire wave. Keep all fragments
        // above any divergent lane mask for the last M/N tile.
#pragma unroll
        for(int j = 0; j < G::kMmacPerStage; ++j)
            asm volatile("" : "+v"(acc.v[j]));
    }
};
} // namespace ck_tile
