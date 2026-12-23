// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w4a16_bf16_nn_epilogue.hpp"

namespace ck_tile {

// Each of four waves owns 64 columns and one residue class of K32 steps.
// Cols waves cover the block's N range. Split waves per column range sum
// partial results in LDS before the only channel scale and conversion.
template <class T, int Rows, int Split, bool Compact = false>
struct W4A16NNWaveSplitPipeline
{
    static_assert(Split == 2 || Split == 4);
    static_assert(!Compact || (Split == 2 && Rows == 2));
    using Base                 = W4A16NNDecodePipeline<T, Rows>;
    using Address              = typename Base::Address;
    using Stage                = typename Base::Stage;
    using AccTile              = typename Base::AccTile;
    static constexpr int Cols  = 4 / Split;
    static constexpr int Depth = Base::Depth;
    static constexpr int Group = Split * Depth * 32;
    struct G : Base::G
    {
        static constexpr int kBlockN   = Cols * 64;
        static constexpr int kLdsBytes = 4 * (Compact ? 1 : Rows) * Depth * 1024;
    };

    template <int Slot>
    CK_TILE_DEVICE static void issue(const Address& s, unsigned k, Stage (&buf)[Depth])
    {
        Base::template issue_b<Slot>(s, k);
#pragma unroll
        for(int r = 0; r < Rows; ++r)
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 idxen offen"
                         : "=v"(buf[Slot].a[r])
                         : "v"(s.pair[r]), "s"(s.a), "s"(__builtin_amdgcn_readfirstlane(k * 2))
                         : "memory");
    }

    template <int Slot, int Pending>
    CK_TILE_DEVICE static void consume(const Address& s, Stage& x, AccTile& acc)
    {
        typename Base::Words b;
        asm volatile("s_waitcnt vmcnt(%1)\n\tds_read_m32x16_b16 %0, %2 offset:%3"
                     : "=v"(b)
                     : "n"(Pending), "v"(s.read), "n"(Slot * 1024)
                     : "memory");
        Base::compute(x, b, acc);
    }
    template <int Offset>
    CK_TILE_DEVICE static void put(unsigned base, v7u::vec4_fp32 x)
    {
        asm volatile("ds_write_b128 %0, %1 offset:%2" ::"v"(base), "v"(x), "n"(Offset) : "memory");
    }
    template <int Offset>
    CK_TILE_DEVICE static v7u::vec4_fp32 get(unsigned base)
    {
        v7u::vec4_fp32 peer;
        asm volatile("ds_read_b128 %0, %1 offset:%2"
                     : "=v"(peer)
                     : "v"(base), "n"(Offset)
                     : "memory");
        return peer;
    }
    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc)
    {
        const unsigned lane = threadIdx.x % 64;
        const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        Address s{};
        s.b         = v7u::make_buffer_rsrc(p.b_ptr, 0, (p.k / 2) * p.b_stride, false);
        s.b_step    = p.b_stride;
        s.wave_base = wave * Depth * 1024;
        s.read      = s.wave_base + lane * 16;
        s.b_offset  = (lane / 4) * p.b_stride + p.n_start + (wave % Cols) * 64 + (lane & 3) * 16;
        const unsigned pitchA  = p.a_stride * 2;
        const unsigned strideA = v7u::fast_srd_stride(pitchA);
        // A comes directly to the consuming lane. An out-of-range row
        // uses the same hardware-zeroed index as the shared-A decoder.
        s.a = v7u::make_buffer_rsrc(p.a_ptr, strideA, p.m * pitchA, true);
        Stage buf[Depth];
#pragma unroll
        for(int r = 0; r < Rows; ++r)
        {
            const unsigned m   = lane % 16 + r * 16;
            const unsigned off = m * (pitchA - strideA) + lane / 16 * 16;
            s.pair[r]          = (m < static_cast<unsigned>(p.m) ? m : 0xffffffffu) |
                        (static_cast<uint64_t>(off) << 32);
        }
        // The V2 probe guarantees complete groups. Each stage issues
        // one compressed B load to LDS and one A load per row fragment.
        const unsigned k0 = (wave / Cols) * 32;
        unsigned pos      = p.k >= Group * 4 ? (blockIdx.z & 3u) * Group : 0;
        static_for<0, Depth, 1>{}(
            [&](auto i) { issue<i.value>(s, k0 + pos + i * 32 * Split, buf); });
        constexpr unsigned pending = (Depth - 1) * (1 + Rows);
#pragma unroll 1
        for(unsigned k = Group; k < static_cast<unsigned>(p.k); k += Group)
        {
            pos += Group;
            if(pos >= static_cast<unsigned>(p.k))
                pos -= p.k;
            static_for<0, Depth, 1>{}([&](auto i) {
                consume<i.value, pending>(s, buf[i], acc);
                issue<i.value>(s, k0 + pos + i * 32 * Split, buf);
            });
        }
        static_for<0, Depth, 1>{}(
            [&](auto i) { consume<i.value, (Depth - 1 - i.value) * (1 + Rows)>(s, buf[i], acc); });

        // Reuse the drained LDS ring. Only waves owning the first split store C.
        constexpr int length = Rows * 4;
        constexpr int stride = 64 * 16;
        constexpr int pitch  = stride * length;
        // With two K partitions only the non-owner needs to publish its
        // sums. Its two 8 KiB wave tiles can reuse the entire 16 KiB B ring.
        constexpr int skip = Compact ? Cols : 0;
        static_assert((4 - skip) * pitch <= G::kLdsBytes);
        v7u::wait_lds_data_arrived<true>(0);
        const unsigned base = wave * pitch + lane * 16;
        if(wave >= skip)
            static_for<0, length, 1>{}(
                [&](auto i) { put<i.value * stride>(base - skip * pitch, acc.v[i]); });
        v7u::wait_lds_data_arrived<true>(0);
        if(wave < Cols)
        {
            static_for<1, Split, 1>{}([&](auto part) {
                AccTile temp;
                static_for<0, length, 1>{}([&](auto i) {
                    temp.v[i] = get<(part.value * Cols - skip) * pitch + i.value * stride>(base);
                });
                // Inline DS reads require a wait before the FP32 add.
                v7u::wait_lds_data_arrived<false>(0);
                static_for<0, length, 1>{}([&](auto i) { acc.v[i] += temp.v[i]; });
            });
        }
    }

    struct Store
    {
        CK_TILE_DEVICE static void
        store_tile(const V7UniformTileParams& p, const T* scale, const AccTile& acc)
        {
            if(threadIdx.x < Cols * 64)
                W4A16NNDecodeEpilogue<T, typename Base::G>::store_tile(p, scale, acc);
        }
    };
};
} // namespace ck_tile
