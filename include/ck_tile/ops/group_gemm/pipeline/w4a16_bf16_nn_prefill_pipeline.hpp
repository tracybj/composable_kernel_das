// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_policy.hpp"

namespace ck_tile {

enum class W4A16NNPrefillMode
{
    Standard,
    EightWave,
    EightWavePaired,
    Interleaved
};

template <int Size, int N, W4A16NNPrefillMode Mode = W4A16NNPrefillMode::Standard>
struct W4A16NNPrefillGeometry
{
    static_assert((Size == 64 || Size == 128 || Size == 256) && (N == 128 || N == 256));
    static_assert(Size != 256 || N == 256);
    static constexpr bool Eight =
        Mode == W4A16NNPrefillMode::EightWave || Mode == W4A16NNPrefillMode::EightWavePaired;
    static_assert(!Eight || (Size == 128 && N == 256));
    static constexpr int kBlockM        = Size;
    static constexpr int kBlockN        = N;
    static constexpr int kStageK        = 16;
    static constexpr int kWaveSize      = 64;
    static constexpr int kThreads       = Size == 256 || Eight ? 512 : 256;
    static constexpr int kWaveTileM     = Size == 64 && N == 128 ? 32 : 64;
    static constexpr int kWaveTileN     = Size == 64 || Eight ? 64 : N / 2;
    static constexpr int kWavesN        = N / kWaveTileN;
    static constexpr int kMTilesPerWave = kWaveTileM / 16;
    static constexpr int kNTilesPerWave = kWaveTileN / 16;
    static constexpr int kMmacPerStage  = kMTilesPerWave * kNTilesPerWave;
    static constexpr int kPanel         = Size * kStageK * 2;
    static constexpr int kPanelB        = N * kStageK * 2;
    static constexpr int kLoadA         = kPanel / kThreads;
    static constexpr bool kPairedColumns =
        Size == 256 || Mode == W4A16NNPrefillMode::EightWavePaired;
    static_assert(kLoadA == 8 || kLoadA == 16);
    static_assert(kThreads == kWaveSize * kWavesN * (Size / kWaveTileM));
    // Four A panels, two expanded B panels. Original B stays in global memory.
    static constexpr int kLdsBytes         = kPanel * 4 + 2 * kPanelB;
    static constexpr bool kTransposeOutput = true;
};

// Cooperative K16 pipeline. Read A directly into LDS and unpack the original
// B bytes once per block. The 64-row and eight-wave paths share 8-byte A loads.
template <class T,
          int Size,
          int N,
          bool Tail               = false,
          W4A16NNPrefillMode Mode = W4A16NNPrefillMode::Standard>
struct W4A16NNPrefillPipeline
{
    using G                          = W4A16NNPrefillGeometry<Size, N, Mode>;
    using AccTile                    = V7SmallMAccTile<G>;
    using V4                         = v7u::vec4_bf16;
    static constexpr int Frags       = G::kNTilesPerWave;
    static constexpr int Panel       = G::kPanel;
    static constexpr int PanelB      = G::kPanelB;
    static constexpr bool Wide       = N * 8 / G::kThreads == 8;
    static constexpr bool Interleave = Mode == W4A16NNPrefillMode::Interleaved;
    static constexpr bool Uniform    = Size == 64 && N == 128 && !Interleave;
    static_assert(!Interleave || (Size == 64 && N == 128 && !Tail));
    static_assert(!Tail || (!G::kPairedColumns && (Size == 64 || (N == 256 && Size == 128))));
    using Raw = std::conditional_t<Wide, ext_vector_t<unsigned, 2>, unsigned>;

    struct Address
    {
        v7u::buffer_rsrc_t a, b;
        uint64_t pair;
        unsigned wa, ra, wb, rb[Frags / 2], offset, step;
    };

    CK_TILE_DEVICE static Address addresses(const V7UniformTileParams& p)
    {
        const unsigned tid  = threadIdx.x;
        const unsigned wave = __builtin_amdgcn_readfirstlane(tid / 64);
        const unsigned lane = tid % 64;
        // All waves load disjoint rows of A. For 8-byte loads, XOR the K
        // quarter with bits 2:3 of the row so a group of 16 lanes reading
        // b64 spans all 32 banks. For 16-byte loads swap the two halves.
        constexpr unsigned parts = 32 / G::kLoadA;
        const unsigned row       = p.m_start + tid / parts;
        const unsigned kh        = (tid % parts) ^ ((tid / parts / 4) & (parts - 1));
        const unsigned pitch     = p.a_stride * 2u;
        const unsigned stride    = v7u::fast_srd_stride(pitch);
        Address s;
        s.a    = v7u::make_buffer_rsrc(p.a_ptr, stride, p.m * pitch, true);
        s.pair = row | (static_cast<uint64_t>(row * (pitch - stride) + kh * G::kLoadA) << 32);
        s.wa   = wave * (64 * G::kLoadA);
        const unsigned mr   = (wave / G::kWavesN) * G::kWaveTileM + (lane & 15);
        const unsigned swap = G::kLoadA == 8 ? ((lane >> 2) & 3u) : ((lane >> 1) & 2u);
        s.ra                = mr * 32 + ((lane >> 4) ^ swap) * 8;

        // Eight rows of K pairs. Write both K parities into a shared V7
        // panel. Phase-shift odd rows by four octets for transposed reads.
        const unsigned kpair = tid / (G::kThreads / 8);
        const unsigned col   = tid % (G::kThreads / 8) * (8 * N / G::kThreads);
        const unsigned n     = p.n_start + col;
        s.b                  = v7u::make_buffer_rsrc(p.b_ptr, 0, (p.k / 2) * p.b_stride, false);
        // Columns arrive in aligned groups of four or eight. For a
        // partial N tile, redirect unused loads and mask the stores.
        s.offset = kpair * p.b_stride + (Tail && n >= static_cast<unsigned>(p.n) ? 0u : n);
        s.step   = p.b_stride * 8;
        s.wb =
            4 * Panel + kpair * N * 4 + (G::kPairedColumns ? (col / 32) * 64 + col % 32 : col * 2);
        const unsigned k = lane / 4;
#pragma unroll
        for(int j = 0; j < Frags / 2; ++j)
        {
            const unsigned octet = (wave % G::kWavesN) * (G::kWaveTileN / 8) + j * 4 + (lane & 3);
            s.rb[j]              = 4 * Panel + k * N * 2 + (octet ^ ((k & 1) * 4)) * 16;
        }
        return s;
    }

    template <int Slot>
    CK_TILE_DEVICE static void issue(const Address& s, Raw (&raw)[4], int i)
    {
        const unsigned offset = __builtin_amdgcn_readfirstlane(i * s.step);
        if constexpr(Wide)
            asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen"
                         : "=v"(raw[Slot])
                         : "v"(s.offset), "s"(s.b), "s"(offset)
                         : "memory");
        else
            asm volatile("buffer_load_dword %0, %1, %2, %3 offen"
                         : "=v"(raw[Slot])
                         : "v"(s.offset), "s"(s.b), "s"(offset)
                         : "memory");
        if constexpr(G::kLoadA == 8)
            bf16_nn_tail::load_a<256>(
                s.a, s.pair, __builtin_amdgcn_readfirstlane(i * 32u), s.wa + Slot * Panel);
        else
            v7u::buffer_load_dwordx4_idxen_lds(s.a, s.pair, i * 32u, s.wa + Slot * Panel);
    }

    template <int Shift>
    CK_TILE_DEVICE static auto expand(Raw raw)
    {
        using Policy = W4A16NNDecodePolicy<T>;
        using Words  = typename Policy::Words;
        if constexpr(G::kPairedColumns)
        {
            const Words words{raw, 0, 0, 0};
            const auto v = bit_cast<Words>(Policy::template unpack<Shift>(words, 0));
            return v.xz;
        }
        else if constexpr(Wide)
        {
            const auto lo = Policy::template lookup<Shift, false>(raw[0]);
            const auto hi = Policy::template lookup<Shift, false>(raw[1]);
            return Words{lo[0], lo[1], hi[0], hi[1]};
        }
        else
            return Policy::template lookup<Shift, false>(raw);
    }

    struct Bank
    {
        V4 a[G::kMTilesPerWave], b[Frags];
    };

    template <bool Prioritize = true>
    CK_TILE_DEVICE static void compute(const Bank& b, AccTile& acc)
    {
#pragma unroll
        for(int j = 0; j < G::kMmacPerStage; ++j)
        {
            acc.v[j] = v7u::mmac_w16<T>(b.b[j % Frags], b.a[j / Frags], acc.v[j]);
            if(Prioritize && j == 0)
                v7u::set_prio<3>();
        }
        if constexpr(Prioritize)
            v7u::set_prio<1>();
    }

    template <int Slot, int Pending, bool Overlap = false>
    CK_TILE_DEVICE static void
    publish(const Address& s, Raw raw, const Bank* previous = nullptr, AccTile* acc = nullptr)
    {
        // B precedes A in the VM queue. The uniform schedule starts decoding B
        // while its matching A is still in flight, then waits for A at the barrier.
        constexpr int wait = 2 * Pending + (Uniform ? 1 : 0);
        asm volatile("s_waitcnt vmcnt(%1)" : "+v"(raw) : "n"(wait) : "memory");
        const auto even = expand<0>(raw);
        const auto odd  = expand<4>(raw);
        if constexpr(Overlap)
        {
            __builtin_amdgcn_sched_barrier(0);
            compute<false>(*previous, *acc);
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr(G::kPairedColumns)
        {
            // Two 16-column fragments per 32 original columns. The second
            // half contains the odd columns, eight dwords after the even ones.
            const unsigned base = s.wb + Slot * PanelB;
            asm volatile("ds_write2_b32 %0, %1, %2 offset0:0 offset1:8\n\t"
                         "ds_write2_b32 %3, %4, %5 offset0:0 offset1:8"
                         :
                         : "v"(base),
                           "v"(even[0]),
                           "v"(even[1]),
                           "v"((base ^ 64u) + N * 2),
                           "v"(odd[0]),
                           "v"(odd[1])
                         : "memory");
        }
        else if constexpr(Wide)
            asm volatile("ds_write_b128 %0, %1 offset:%4\n\t"
                         "ds_write_b128 %2, %3 offset:%5"
                         :
                         : "v"(s.wb),
                           "v"(even),
                           "v"(s.wb ^ 64u),
                           "v"(odd),
                           "n"(Slot * PanelB),
                           "n"(Slot * PanelB + N * 2)
                         : "memory");
        else
            asm volatile("ds_write_b64 %0, %1 offset:%4\n\t"
                         "ds_write_b64 %2, %3 offset:%5"
                         :
                         : "v"(s.wb),
                           "v"(even),
                           "v"(s.wb ^ 64u),
                           "v"(odd),
                           "n"(Slot * PanelB),
                           "n"(Slot * PanelB + N * 2)
                         : "memory");
    }

    // During step i, consume registers i-1, read LDS i, expand B(i+1)
    // into the alternate LDS slot and issue B/A(i+3) into the retired slot.
    // Every issue adds two VM requests. Drain without speculative loads.
    template <int Slot, int Left = 4, bool First = false, bool Early = false>
    CK_TILE_DEVICE static void
    step(const Address& s, Raw (&raw)[4], Bank (&banks)[2], AccTile& acc, int i)
    {
        constexpr int next = (Slot + 1) % 4;
        auto& in           = banks[Slot % 2];
        if constexpr(Early)
        {
            compute(banks[next % 2], acc);
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr(Uniform)
        {
            if constexpr(Left >= 4)
                issue<(Slot + 3) % 4>(s, raw, i + 3);
            bf16_nn_tail::read_a<G, Slot * Panel>(s.ra, in.a);
        }
        if constexpr(Frags == 8)
            v7u::ds_read_m32x16_x8<(Slot % 2) * PanelB>(s.rb, in.b);
        else
            v7u::ds_read_m32x16_x4<(Slot % 2) * PanelB>(s.rb, in.b);
        if constexpr(!Uniform)
        {
            bf16_nn_tail::read_a<G, Slot * Panel>(s.ra, in.a);
            if constexpr(Left >= 4)
                issue<(Slot + 3) % 4>(s, raw, i + 3);
        }

        constexpr bool overlap = Interleave && !Early && !First && Left > 1;
        if constexpr(Left > 1)
            publish<next % 2, Left - 2, overlap>(s, raw[next], &banks[next % 2], &acc);
        if constexpr(!First && !Early && !overlap)
        {
            __builtin_amdgcn_sched_barrier(0);
            compute(banks[next % 2], acc);
        }
        if constexpr(Uniform && Left > 1)
        {
            // Drain this A and the shared panel writes before any wave reads
            // the next stage. Leave the newer B/A pairs outstanding.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(0)\n\ts_barrier"
                         :
                         : "n"(2 * (Left - 2))
                         : "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        else
            v7u::wait_lds_data_arrived<(Left > 1)>(0);
        if constexpr(Left == 1)
            compute(in, acc);
    }

    template <bool Early>
    CK_TILE_DEVICE static void
    main_loop(const Address& s, Raw (&raw)[4], Bank (&banks)[2], AccTile& acc, int pos, int stages)
    {
#pragma unroll 1
        for(int i = 4; i < stages; i += 4)
        {
            pos += 4;
            if(pos == stages)
                pos = 0;
            // pos is the next prefetch group. step(i) issues panel i+3.
            step<1, 4, false, Early>(s, raw, banks, acc, pos - 3);
            step<2, 4, false, Early>(s, raw, banks, acc, pos - 2);
            step<3, 4, false, Early>(s, raw, banks, acc, pos - 1);
            step<0, 4, false, Early>(s, raw, banks, acc, pos);
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc)
    {
        const Address s = addresses(p);
        Raw raw[4];
        Bank banks[2];
        // Rotate by complete K64 groups. The largest first group begins
        // at K1344 (narrow matrices) or K448. Never rotate the masked tail.
        int start = 0;
        if constexpr(!Tail && Size == 64 && N == 128)
        {
            if(p.n <= 1024 && p.k >= 1536)
                start = (blockIdx.z & 7u) * 12;
            else if(p.k >= 512)
                start = ((blockIdx.z * 3u) & (Uniform ? 3u : 7u)) * 4;
        }
        else if(!Tail && p.k >= 512 && p.n <= 1024 && p.m <= 256)
            start = (blockIdx.z & 3u) * 8;
        issue<0>(s, raw, start);
        issue<1>(s, raw, start + 1);
        issue<2>(s, raw, start + 2);
        publish<0, 2>(s, raw[0]);
        if constexpr(Uniform)
            asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
        v7u::wait_lds_data_arrived<true>(0);
        step<0, 4, true>(s, raw, banks, acc, start);
        // Split at a wave boundary. Both halves execute identical barriers,
        // with one half issuing MMAC while the other unpacks the next panel.
        const int stages = Tail ? p.k / 64 * 4 : p.k / G::kStageK;
        if constexpr(Uniform)
            main_loop<false>(s, raw, banks, acc, start, stages);
        else if(threadIdx.x < G::kThreads / 2)
            main_loop<true>(s, raw, banks, acc, start, stages);
        else
            main_loop<false>(s, raw, banks, acc, start, stages);

        step<1, 3>(s, raw, banks, acc, 0);
        step<2, 2>(s, raw, banks, acc, 0);
        step<3, 1>(s, raw, banks, acc, 0);
        // The prefix drains its four-slot ring. Finish at most three
        // outstanding K16 panels, protecting slot zero between panels.
        if constexpr(Tail)
        {
#pragma unroll 1
            for(int i = stages; i < p.k / G::kStageK; ++i)
            {
                v7u::wait_all_warp_arrived();
                issue<0>(s, raw, i);
                publish<0, 0>(s, raw[0]);
                if constexpr(Uniform)
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                v7u::wait_lds_data_arrived<true>(0);
                step<0, 1, true>(s, raw, banks, acc, i);
            }
        }
    }
};
} // namespace ck_tile
