// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_problem.hpp"
#include "int8_nn_tile_partitioner.hpp"
#include "int8_nn_block_policy.hpp"
#include "int8_nn_scale_policy.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// Single-Kernel Zero-Barrier Wave-Private Direct-to-LDS B + Direct-VGPR A + Intra-WG LSU
template <int BM, int BN, int WN, int LSU, int Band = 1, bool SlcB = false, class Options = DefaultWavePrivateOptions, typename OutDataType = bf16_t>
struct Int8NNWavePrivateLsuPipeline
{
    static constexpr int Waves         = WN * LSU;
    static constexpr int Threads       = Waves * 64;
    static constexpr int RM            = BM / 16;
    static constexpr int RN            = BN / (WN * 16);
    static constexpr int WaveSlotBytes = (RN == 4) ? 2048 : 1024;
    static constexpr int MainLdsBytes  = Waves * 4 * WaveSlotBytes;
    static constexpr int BN_Stride     = BN;
    static constexpr int RedLdsBytes =
        (LSU > 1) ? ((Options::HalfReduction ? 1 : LSU) * BM * BN_Stride * 4) : 0;
    static constexpr int LdsBytes      = MainLdsBytes > RedLdsBytes ? MainLdsBytes : RedLdsBytes;
    static constexpr int LoadsPerIter  = (RN == 4 ? 2 : 1) + RM;
    static_assert((BM == 16 || BM == 32) && (RN == 2 || RN == 4) &&
                  (LSU == 1 || LSU == 2 || LSU == 4 || LSU == 8));
    static_assert(LdsBytes <= 65536);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes) { return Int8NNBlockPolicy::resource(p, bytes); }
    template <bool Slc = false>
    CK_TILE_DEVICE static void direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        Int8NNBlockPolicy::direct_load_scalar<Slc>(r, vaddr, soffset, base);
    }
    CK_TILE_DEVICE static void load_a_vgpr(V2& dst, V4 r, unsigned vaddr, unsigned soffset)
    {
        Int8NNBlockPolicy::load_a_vgpr(dst, r, vaddr, soffset);
    }
    template <unsigned ImmOffset>
    CK_TILE_DEVICE static void buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        Int8NNBlockPolicy::buffer_store_int32<ImmOffset, false>(val, vaddr, r, soffset);
    }
    CK_TILE_DEVICE static void buffer_store_dwordx4(V4 val, unsigned vaddr, V4 r, unsigned soffset)
    {
        asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen" : : "v"(val), "v"(vaddr), "s"(r), "s"(soffset) : "memory");
    }
    template <unsigned ImmOffset = 0>
    CK_TILE_DEVICE static void buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        Int8NNBlockPolicy::buffer_store_short<ImmOffset, false>(val, vaddr, r, soffset);
    }

    template <int S, int RN_Val>

    CK_TILE_DEVICE static void
    do_issue_lds_read(V4& q0, V4& q1, unsigned addr0, unsigned addr1)
    {
        constexpr unsigned SOff = static_cast<unsigned>(S * WaveSlotBytes);
        asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                     : "=v"(q0)
                     : "v"(addr0), "n"(SOff)
                     : "memory");
        if constexpr (RN_Val > 2)
        {
            asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                         : "=v"(q1)
                         : "v"(addr1), "n"(SOff)
                         : "memory");
        }
    }

    template <int RN_Val, int RM_Val>
    CK_TILE_DEVICE static void do_compute_slot(V4 (&acc)[RM_Val][RN_Val],
                                               const V2 (&a_pipe_slot)[RM_Val],
                                               const V4& q0,
                                               const V4& q1)
    {
        if constexpr (RN_Val == 4)
        {
            V2 bv[4] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}, V2{q1[0], q1[1]}, V2{q1[2], q1[3]}};
#pragma unroll
            for (int r = 0; r < RM_Val; ++r)
            {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(
                        acc[r][c], a_pipe_slot[r], bv[c]);
            }
        }
        else
        {
            V2 bv[2] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}};
#pragma unroll
            for (int r = 0; r < RM_Val; ++r)
            {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(
                        acc[r][c], a_pipe_slot[r], bv[c]);
            }
        }
    }

    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        constexpr bool SwapOperands    = Options::SwapOperands;
        constexpr bool HalfReduction   = Options::HalfReduction;
        constexpr int  BReadMode       = Options::BReadMode;
        constexpr bool PairStages      = Options::PairStages;
        constexpr int  DppMode         = Options::DppMode;
        constexpr int  PrefetchMode    = Options::PrefetchMode;
        constexpr int  LayoutMode      = Options::LayoutMode;
        constexpr bool PhasedWait      = Options::PhasedWait;
        constexpr bool ScaledPairLoad  = Options::ScaledPairLoad;
        constexpr bool VectorLoadA     = Options::VectorLoadA;
        constexpr bool PairK           = Options::PairK;
        constexpr bool PreloadScale    = Options::PreloadScale;
        static_assert(!SwapOperands || (BM == 32 && BN == 128 && WN == 2 && LSU == 2));
        static_assert(!HalfReduction || (BM == 32 && LSU == 2));
        static_assert(!ScaledPairLoad || (BM == 32 && BN == 64 && WN == 1 && LSU == 4));
        static_assert(!VectorLoadA || (BM == 32 && BN == 64 && WN == 1 && LSU == 4));
        constexpr bool CacheScaleB = ScaledPairLoad;
        constexpr bool FixedScaleTile = ScaledPairLoad && !VectorLoadA;
        constexpr int ReductionStride = BN;
        constexpr int ProbeLoads = LoadsPerIter - ((ScaledPairLoad || VectorLoadA) ? 1 : 0);
        constexpr int SharedABytes = LSU * (PairStages ? 4 : 2) * 32 * 32;
        constexpr int HalfRedBytes = BM * BN * sizeof(int);
        constexpr int StorageBytes =
            (SwapOperands && HalfReduction)
                ? (SharedABytes > HalfRedBytes ? SharedABytes : HalfRedBytes)
                : LdsBytes;
        __shared__ __align__(16) unsigned char storage[StorageBytes];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
        const int wave_s = __builtin_amdgcn_readfirstlane(wave);
        const int wn     = wave_s % WN;
        const int lk     = wave_s / WN;
        int mi = blockIdx.y, ni = blockIdx.x;
        if constexpr (Band > 1)
        {
            const int mt = (d.m + BM - 1) / BM, nt = (d.n + BN - 1) / BN;
            const int linear = mi * nt + ni, band = linear / (nt * Band);
            const int rem = mt - band * Band, h = rem < Band ? rem : Band,
                      in = linear - band * nt * Band;
            mi           = band * Band + in % h;
            ni           = in / h;
        }
        const int mb      = __builtin_amdgcn_readfirstlane(mi * BM);
        const int nb      = __builtin_amdgcn_readfirstlane(ni * BN);
        const int nb_wave = __builtin_amdgcn_readfirstlane(nb + wn * (RN * 16));

        const auto ar = resource(d.a, static_cast<unsigned>(static_cast<long long>(d.m) * d.sa));
        const auto br = resource(d.b, static_cast<unsigned>(static_cast<long long>(d.k) * d.sb));
        V4 acc[RM][RN]{};

        const int kl = (lane / 16) * 8;
        unsigned a_vaddr[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int row = mb + r * 16 + (lane % 16);
            a_vaddr[r] = (row < d.m) ? (static_cast<unsigned>(row) * static_cast<unsigned>(d.sa) +
                                        static_cast<unsigned>(kl))
                                     : 0x80000000u;
        }

        unsigned b_vaddr0;
        unsigned b_vaddr1 = 0x80000000u;
        unsigned b_read_addr0;
        unsigned b_read_addr1 = 0;

        const unsigned base_lds      = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
        const unsigned wave_lds_base = __builtin_amdgcn_readfirstlane(base_lds + wave_s * (4 * WaveSlotBytes));
        const unsigned b_step32 = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sb) * 32u);

        if constexpr (RN == 4)
        {
            const int bk0          = lane / 4;
            const int bn0          = ((lane % 4) * 16) ^ ((bk0 & 3) * 16);
            const bool b_col_valid = (nb_wave + bn0 < d.n);
            b_vaddr0 = b_col_valid ? (static_cast<unsigned>(bk0) * static_cast<unsigned>(d.sb) +
                                      static_cast<unsigned>(nb_wave + bn0))
                                   : 0x80000000u;
            b_vaddr1 = b_col_valid
                           ? (static_cast<unsigned>(bk0 + 16) * static_cast<unsigned>(d.sb) +
                              static_cast<unsigned>(nb_wave + bn0))
                           : 0x80000000u;

            b_read_addr0 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(storage + wave_s * (4 * WaveSlotBytes) + (lane / 2) * 64 +
                                            (((lane % 2) * 16) ^ (((lane / 2) & 3) * 16))));
            b_read_addr1 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(storage + wave_s * (4 * WaveSlotBytes) + (lane / 2) * 64 +
                                            ((32 + (lane % 2) * 16) ^ (((lane / 2) & 3) * 16))));
        }
        else // RN == 2
        {
            const int bk0          = lane / 2;
            const int bn0          = ((lane % 2) * 16) ^ ((bk0 & 1) * 16);
            const bool b_col_valid = (nb_wave + bn0 < d.n);
            b_vaddr0 = b_col_valid ? (static_cast<unsigned>(bk0) * static_cast<unsigned>(d.sb) +
                                      static_cast<unsigned>(nb_wave + bn0))
                                   : 0x80000000u;

            b_read_addr0 = static_cast<unsigned>(
                reinterpret_cast<uintptr_t>(storage + wave_s * (4 * WaveSlotBytes) + (lane / 2) * 32 +
                                            (((lane % 2) * 16) ^ (((lane / 2) & 1) * 16))));
        }

        const int total_stages = (d.k + 31) / 32;
        const int my_iters     = (lk < total_stages) ? ((total_stages - 1 - lk) / LSU + 1) : 0;

        V2 a_pipe[4][RM];
        V4 a_wide[4];
        V2 b_pipe[2][RN];
        V4 b_wide[PrefetchMode == 2 ? 4 : 2][2];
        // Reserve the existing reduction storage and reuse its prefix for A.
        constexpr int AStageBytes = 32 * 32;
        auto a_slot = [&](int slot) {
            return storage + (lk * (PairStages ? 4 : 2) + slot) * AStageBytes;
        };
        [[maybe_unused]] auto load_shared_a = [&](int st, int slot, int producer = 0) {
            if (wn == producer)
            {
                const int row = lane / 2;
                const int offset = (lane % 2) * 16 ^ (((row >> (LayoutMode == 1 ? 0 : LayoutMode == 2 ? 1 : 2)) & 1) * 16);
                const unsigned addr = mb + row < d.m ? (mb + row) * d.sa + offset : 0x80000000u;
                const unsigned lds = __builtin_amdgcn_readfirstlane(
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(a_slot(slot))));
                direct_load_scalar<false>(ar, addr, static_cast<unsigned>(st * 32), lds);
            }
        };
        [[maybe_unused]] auto read_shared_a = [&](int slot, V2 (&a)[RM]) {
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int row = r * 16 + lane % 16;
                const int offset = (lane / 16) * 8 ^ (((row >> (LayoutMode == 1 ? 0 : LayoutMode == 2 ? 1 : 2)) & 1) * 16);
                const auto address = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(a_slot(slot) + row * 32 + offset));
                asm volatile("ds_read_b64 %0, %1" : "=v"(a[r]) : "v"(address) : "memory");
            }
        };
        auto transpose_4x4 = [&](unsigned v) {
            if constexpr (BReadMode != 0)
            {
                const unsigned x = DppMode != 0 ? __builtin_amdgcn_mov_dpp(v, 0xb1, 15, 15, true) : __shfl_xor(v, 1, 64);
                v = __builtin_amdgcn_perm(x, v, (lane & 1) ? 0x03070105u : 0x06020400u);
                const unsigned y = DppMode != 0 ? __builtin_amdgcn_mov_dpp(v, 0x4e, 15, 15, true) : __shfl_xor(v, 2, 64);
                return static_cast<unsigned>(
                    __builtin_amdgcn_perm(y, v, (lane & 2) ? 0x03020706u : 0x05040100u));
            }
            unsigned x = __shfl_xor(v, 1, 64);
            v = (lane & 1) ? ((x >> 8) & 0x00ff00ffu) | (v & 0xff00ff00u)
                           : (v & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
            x = __shfl_xor(v, 2, 64);
            return (lane & 2) ? (v & 0xffff0000u) | (x >> 16)
                              : (v & 0xffffu) | (x << 16);
        };
        auto read_reg_b = [&](int slot, V2 (&bv)[RN]) {
            if constexpr (BReadMode == 2)
            {
                // Within a group of four lanes, turn each dword's N bytes into K bytes.
                // Then transpose the four dwords across the four N-tile groups.
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    unsigned x0 = transpose_4x4(b_wide[slot][h][0]);
                    unsigned x1 = transpose_4x4(b_wide[slot][h][1]);
                    unsigned x2 = transpose_4x4(b_wide[slot][h][2]);
                    unsigned x3 = transpose_4x4(b_wide[slot][h][3]);
                    const bool g0 = (lane & 4) != 0;
                    const unsigned t0 = __shfl_xor(g0 ? x0 : x1, 4, 64);
                    const unsigned t1 = __shfl_xor(g0 ? x2 : x3, 4, 64);
                    x0 = g0 ? t0 : x0;
                    x1 = g0 ? x1 : t0;
                    x2 = g0 ? t1 : x2;
                    x3 = g0 ? x3 : t1;
                    const bool g1 = (lane & 8) != 0;
                    const unsigned u0 = DppMode == 2 ? __builtin_amdgcn_mov_dpp(g1 ? x0 : x2, 0x128, 15, 15, true) : __shfl_xor(g1 ? x0 : x2, 8, 64);
                    const unsigned u1 = DppMode == 2 ? __builtin_amdgcn_mov_dpp(g1 ? x1 : x3, 0x128, 15, 15, true) : __shfl_xor(g1 ? x1 : x3, 8, 64);
                    bv[0][h] = g1 ? u0 : x0;
                    bv[1][h] = g1 ? u1 : x1;
                    bv[2][h] = g1 ? x2 : u0;
                    bv[3][h] = g1 ? x3 : u1;
                }
            }
            else
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = V2{static_cast<int>(transpose_4x4(b_pipe[slot][c][0])),
                               static_cast<int>(transpose_4x4(b_pipe[slot][c][1]))};
            }
        };


        auto issue_global = [&](int it, int slot, bool check_k_tail) {
            const int st = (ScaledPairLoad || (VectorLoadA && PairK)) ? (lk + (it / 2) * LSU) * 2 + (it % 2)
                                             : lk + it * LSU;
            const unsigned a_soff = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(st * 32));
            const unsigned b_soff =
                __builtin_amdgcn_readfirstlane(static_cast<unsigned>(st) * b_step32);
            const unsigned s_lds = wave_lds_base + static_cast<unsigned>(slot * WaveSlotBytes);
            if constexpr (SwapOperands)
            {
                const unsigned row = (lane / 16) * 8 + lane % 4;

                if constexpr (BReadMode == 2)
                {
                    const unsigned col = nb_wave + ((lane / 4) % 4) * 16;
                    const unsigned baddr = row * d.sb + col;
                    V4 lo, hi;
                    asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
                                 "buffer_load_dwordx4 %1, %2, %3, %5 offen"
                                 : "=&v"(lo), "=&v"(hi)
                                 : "v"(baddr), "s"(br), "s"(b_soff), "s"(b_soff + 4 * d.sb)
                                 : "memory");
                    b_wide[slot][0] = lo;
                    b_wide[slot][1] = hi;
                }
                else
                {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
                    const int col = nb_wave + c * 16 + (lane % 16 & ~3);
                    const unsigned baddr = col + 3 < d.n ? row * d.sb + col : 0x80000000u;
                    int lo, hi;
                    asm volatile("buffer_load_dword %0, %2, %3, %4 offen\n\t"
                                 "buffer_load_dword %1, %2, %3, %5 offen"
                                 : "=&v"(lo), "=&v"(hi)
                                 : "v"(baddr), "s"(br), "s"(b_soff),
                                   "s"(b_soff + 4 * d.sb)
                                 : "memory");
                    b_pipe[slot][c] = V2{lo, hi};
                }
                }
                if constexpr (!PairStages)
                    load_shared_a(st, slot);
            }
            else
            {
                direct_load_scalar<SlcB>(br, b_vaddr0, b_soff, s_lds);
                if constexpr (RN > 2)
                    direct_load_scalar<SlcB>(br, b_vaddr1, b_soff, s_lds + 1024u);
                if constexpr (ScaledPairLoad || VectorLoadA)
                {
                    const unsigned row = mb + lane % 16 + ((lane & 16) != 0 ? 16 : 0);
                    const unsigned col = (lane / 32) * 16;
                    const unsigned address = row * d.sa + col;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                                 : "=v"(a_wide[slot])
                                 : "v"(address), "s"(ar), "s"(a_soff)
                                 : "memory");
                }
                else
                {
                    if (!check_k_tail || st * 32 + 32 <= d.k)
                    {
        #pragma unroll
                        for (int r = 0; r < RM; ++r)
                            load_a_vgpr(a_pipe[slot][r], ar, a_vaddr[r], a_soff);
                    }
                    else
                    {
        #pragma unroll
                        for (int r = 0; r < RM; ++r)
                        {
                            const unsigned vaddr_tail = (st * 32 + kl < d.k) ? a_vaddr[r] : 0x80000000u;
                            load_a_vgpr(a_pipe[slot][r], ar, vaddr_tail, a_soff);
                        }
                    }
                }
            }
        };

        V4 q0, q1;
        auto consume_slot = [&](auto slot_c) {
            constexpr int S = decltype(slot_c)::value;
            do_issue_lds_read<S, RN>(q0, q1, b_read_addr0, b_read_addr1);
            if constexpr (ScaledPairLoad || VectorLoadA)
            {
                __builtin_amdgcn_sched_barrier(0);
                const auto data = a_wide[S];
                const bool high = (lane & 16) != 0;
                const int x = __shfl_xor(high ? data[0] : data[2], 16, 64);
                const int y = __shfl_xor(high ? data[1] : data[3], 16, 64);
                V2 av[RM] = {high ? V2{x, y} : V2{data[0], data[1]},
                             high ? V2{data[2], data[3]} : V2{x, y}};
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                do_compute_slot<RN, RM>(acc, av, q0, q1);
            }
            else if constexpr (RN == 4)
            {
                // q0 and q1 are two independent ds_read_m32x32_b8 ops; overlap q0 MMACs with q1 LDS latency.
                asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
                V2 bv0[2] = {V2{q0[0], q0[1]}, V2{q0[2], q0[3]}};
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][0], a_pipe[S][r], bv0[0]);
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][1], a_pipe[S][r], bv0[1]);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                V2 bv1[2] = {V2{q1[0], q1[1]}, V2{q1[2], q1[3]}};
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][2], a_pipe[S][r], bv1[0]);
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][3], a_pipe[S][r], bv1[1]);
                }
            }
            else
            {
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                do_compute_slot<RN, RM>(acc, a_pipe[S], q0, q1);
            }
        };

        if constexpr (PairStages)
        {
            auto load_pair_a = [&](int it, int base_slot) {
                load_shared_a(lk + it * LSU, base_slot, 0);
                load_shared_a(lk + (it + 1) * LSU, base_slot + 1, 1);
            };
            auto compute_stage = [&](int a_index, int b_index, int prefetch_it = -1) {
                V2 av[RM], bv[RN];
                read_shared_a(a_index, av);
                read_reg_b(b_index, bv);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if constexpr (PrefetchMode == 1)
                {
                    // The current B fragment is in bv, so the source slot can be reused.
                    __builtin_amdgcn_sched_barrier(0);
                    if (prefetch_it >= 0)
                        issue_global(prefetch_it, b_index, false);
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int col = 0; col < RN; ++col)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(
                            acc[r][col], av[r], bv[col]);
                __builtin_amdgcn_sched_barrier(0);
            };
            load_pair_a(0, 0);
            issue_global(0, 0, false);
            issue_global(1, 1, false);
            if constexpr (PrefetchMode == 2)
            {
                for (int it = 0; it < my_iters; it += 4)
                {
                    static_for<0, 2, 1>{}([&](auto phase) {
                        constexpr int current = decltype(phase)::value * 2;
                        constexpr int next = current ^ 2;
                        const int pair_it = it + current;
                        if (pair_it < my_iters)
                        {
                            if constexpr (PhasedWait)
                                asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier" ::: "memory");
                            else
                                asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                            if (pair_it + 2 < my_iters)
                            {
                                load_pair_a(pair_it + 2, next);
                                issue_global(pair_it + 2, next, false);
                                issue_global(pair_it + 3, next + 1, false);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                            compute_stage(current, current);
                            if constexpr (PhasedWait)
                            {
                                __builtin_amdgcn_sched_barrier(0);
                                if (pair_it + 2 < my_iters)
                                    asm volatile("s_waitcnt vmcnt(5)" ::: "memory");
                                else
                                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                                __builtin_amdgcn_sched_barrier(0);
                            }
                            compute_stage(current + 1, current + 1);
                        }
                    });
                }
            }
            else if constexpr (PrefetchMode == 1)
            {
                for (int it = 0; it < my_iters; it += 2)
                {
                    const int current = it & 2;
                    const bool has_next = it + 2 < my_iters;
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    if (has_next)
                        load_pair_a(it + 2, current ^ 2);
                    compute_stage(current, 0, has_next ? it + 2 : -1);
                    compute_stage(current + 1, 1, has_next ? it + 3 : -1);
                }
            }
            else
            {
                for (int it = 0; it < my_iters; it += 2)
                {
                    const int current = it & 2;
                    const bool has_next = it + 2 < my_iters;
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                    if (has_next)
                        load_pair_a(it + 2, current ^ 2);
                    compute_stage(current, 0);
                    if (has_next)
                        issue_global(it + 2, 0, false);
                    compute_stage(current + 1, 1);
                    if (has_next)
                        issue_global(it + 3, 1, false);
                }
            }
        }
        else if constexpr (SwapOperands)
        {
            auto step = [&](auto phase, int it) {
                constexpr int slot = decltype(phase)::value;
                asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                V2 av[RM], bv[RN];
                read_shared_a(slot, av);
                read_reg_b(slot, bv);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if (it + 1 < my_iters)
                    issue_global(it + 1, 1 - slot, false);
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int r = 0; r < RM; ++r)
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(
                            acc[r][c], av[r], bv[c]);
                __builtin_amdgcn_sched_barrier(0);
            };

            issue_global(0, 0, false);
            __builtin_amdgcn_sched_barrier(0);
            int it = 0;
            for (; it + 1 < my_iters; it += 2)
            {
                step(number<0>{}, it);
                step(number<1>{}, it + 1);
            }
            if (it < my_iters)
                step(number<0>{}, it);
        }
        else if (my_iters >= 4)
        {
            issue_global(0, 0, false);
            issue_global(1, 1, false);
            issue_global(2, 2, false);
            __builtin_amdgcn_sched_barrier(0);
            int iter = 0;
            for (; iter + 8 <= my_iters; iter += 4)
            {
                static_for<0, 4, 1>{}([&](auto p_idx) {
                    constexpr int p = decltype(p_idx)::value;
                    issue_global(iter + p + 3, (p + 3) % 4, false);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(3 * ProbeLoads) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    consume_slot(number<p>{});
                    __builtin_amdgcn_sched_barrier(0);
                });
            }
            static_for<0, 7, 1>{}([&](auto p_idx) {
                constexpr int p = decltype(p_idx)::value;
                const int it    = iter + p;
                if (it < my_iters)
                {
                    if (it + 3 < my_iters)
                    {
                        issue_global(it + 3, (p + 3) % 4, it + 3 == my_iters - 1);
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(3 * ProbeLoads) : "memory");
                    }
                    else
                    {
                        __builtin_amdgcn_sched_barrier(0);
                        const int rem_flight = (my_iters - 1) - it;
                        if (rem_flight == 2)
                            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(2 * ProbeLoads) : "memory");
                        else if (rem_flight == 1)
                            asm volatile("s_waitcnt vmcnt(%0)" ::"n"(1 * ProbeLoads) : "memory");
                        else
                            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    consume_slot(number<p % 4>{});
                    __builtin_amdgcn_sched_barrier(0);
                }
            });
        }
        else
        {
            for (int it = 0; it < my_iters; ++it)
            {
                issue_global(it, 0, it == my_iters - 1);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                consume_slot(number<0>{});
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (LSU == 1)
        {
            {
                const unsigned sc_bytes =
                    __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 2u);
                const long long rem_rows = static_cast<long long>(d.m) - mb;
                if (rem_rows <= 0)
                    return;
                const unsigned long long rem_bytes =
                    static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
                const unsigned cr_bytes =
                    rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
                const auto cr        = resource(static_cast<OutDataType*>(d.c) + static_cast<long long>(mb) * d.sc, cr_bytes);
                const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                       static_cast<unsigned>(nb_wave + (lane % 16)) * 2u;
                float sb[RN];
                static_for<0, RN, 1>{}([&](auto c_idx) {
                    constexpr int c = decltype(c_idx)::value;
                    const int col = nb_wave + c * 16 + (lane % 16);
                    sb[c] = (col < d.n) ? d.scale_b[col] : 0.0f;
                });
                static_for<0, RM, 1>{}([&](auto r_idx) {
                    constexpr int r = decltype(r_idx)::value;
                    static_for<0, 4, 1>{}([&](auto j_idx) {
                        constexpr int j = decltype(j_idx)::value;
                        const int cur_row = r * 16 + j * 4 + (lane / 16);
                        if (cur_row < rem_rows)
                        {
                            const float sa = d.scale_a[mb + cur_row];
                            const unsigned soff = __builtin_amdgcn_readfirstlane(
                                static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                            static_for<0, RN, 1>{}([&](auto c_idx) {
                                constexpr int c = decltype(c_idx)::value;
                                const int col = nb_wave + c * 16 + (lane % 16);
                                uint16_t val = 0;
                                if (col < d.n)
                                {
                                    const float f = static_cast<float>(acc[r][c][j]) * (sa * sb[c]);
                                    val = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
                                }
                                    // Each lane already owns one adjacent BF16 column.
                                // Avoid a cross-lane exchange and half-wave store mask.
                                if (col < d.n)
                                    buffer_store_short<static_cast<unsigned>(c * 32)>(
                                        val, vaddr, cr, soff);
                            });
                        }
                    });
                });
            }
        }
        else
        {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            constexpr int PreloadColsPerThread = 4;
            constexpr int PreloadThreadsPerRow = BN / PreloadColsPerThread;
            constexpr int PreloadRowsPerPass   = Threads / PreloadThreadsPerRow;
            constexpr int PreloadTotalPasses   = (BM + PreloadRowsPerPass - 1) / PreloadRowsPerPass;
            const int preload_col_local = (tid % PreloadThreadsPerRow) * PreloadColsPerThread;
            const int preload_row_base  = (tid / PreloadThreadsPerRow);
            using PreloadScaleVec = ext_vector_t<float, 4>;
            PreloadScaleVec preloaded_scale_b{};
            float preloaded_scale_a[PreloadTotalPasses]{};
            if constexpr (PreloadScale && !HalfReduction)
            {
                if (nb + preload_col_local + 3 < d.n)
                    __builtin_memcpy(&preloaded_scale_b, d.scale_b + nb + preload_col_local, sizeof(preloaded_scale_b));
#pragma unroll
                for (int p = 0; p < PreloadTotalPasses; ++p)
                {
                    const int m = mb + p * PreloadRowsPerPass + preload_row_base;
                    if (m < d.m)
                        preloaded_scale_a[p] = d.scale_a[m];
                }
            }
            auto* red_lds          = reinterpret_cast<int*>(storage);
            if constexpr (HalfReduction)
            {
                static_assert(BM == 32 && RM == 2 && LSU == 2);
                const int n_local_base = wn * (RN * 16) + (lane % 16);
                auto visit_rows = [&](auto row_index, auto visit) {
                    constexpr int r = decltype(row_index)::value;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        const int row = r * 16 + (lane / 16) + j * 4;
#pragma unroll
                        for (int c = 0; c < RN; ++c)
                        {
                            const int col = n_local_base + c * 16;
                            const int physical_col = LayoutMode == 3 ? (col ^ ((row & 7) * 4)) : col;
                            const int index = row * BN + physical_col;
                            visit(index, r, c, j);
                        }
                    }
                };
                if (lk == 0)
                    visit_rows(number<1>{}, [&](int index, int r, int c, int j) { red_lds[index] = acc[r][c][j]; });
                else
                    visit_rows(number<0>{}, [&](int index, int r, int c, int j) { red_lds[index] = acc[r][c][j]; });
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lk == 0)
                    visit_rows(number<0>{}, [&](int index, int r, int c, int j) { acc[r][c][j] += red_lds[index]; });
                else
                    visit_rows(number<1>{}, [&](int index, int r, int c, int j) { acc[r][c][j] += red_lds[index]; });
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                const long long rem_rows = static_cast<long long>(d.m) - mb;
                if (rem_rows <= 0)
                    return;
                const int nb_wave_s = __builtin_amdgcn_readfirstlane(nb_wave);
                {
                    const unsigned sc_bytes =
                        __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 2u);
                    const unsigned long long rem_bytes =
                        static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
                    const unsigned cr_bytes =
                        rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
                    const auto cr        = resource(static_cast<OutDataType*>(d.c) + static_cast<long long>(mb) * d.sc, cr_bytes);
                    const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                           static_cast<unsigned>(nb_wave_s + (lane % 16)) * 2u;
                    float sb[RN];
                    static_for<0, RN, 1>{}([&](auto c_idx) {
                        constexpr int c = decltype(c_idx)::value;
                        const int col   = nb_wave_s + c * 16 + (lane % 16);
                        sb[c]           = (col < d.n) ? d.scale_b[col] : 0.0f;
                    });
                    auto store_s1 = [&](auto r_idx) {
                        constexpr int r = decltype(r_idx)::value;
                        static_for<0, 4, 1>{}([&](auto j_idx) {
                            constexpr int j   = decltype(j_idx)::value;
                            const int cur_row = r * 16 + j * 4 + (lane / 16);
                            if (cur_row < rem_rows)
                            {
                                const float sa      = d.scale_a[mb + cur_row];
                                const unsigned soff = __builtin_amdgcn_readfirstlane(
                                    static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                                static_for<0, RN, 1>{}([&](auto c_idx) {
                                    constexpr int c   = decltype(c_idx)::value;
                                    const int col     = nb_wave_s + c * 16 + (lane % 16);
                                    uint16_t val      = 0;
                                    if (col < d.n)
                                    {
                                        const float f = static_cast<float>(acc[r][c][j]) * (sa * sb[c]);
                                        val = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
                                    }
                                    const uint16_t other = __shfl_down(val, 1, 64);
                                    if ((lane & 1) == 0 && col < d.n)
                                    {
                                        if (col + 1 < d.n)
                                        {
                                            const uint32_t packed =
                                                (static_cast<uint32_t>(other) << 16) |
                                                static_cast<uint32_t>(val);
                                            buffer_store_int32<static_cast<unsigned>(c * 32)>(
                                                static_cast<int>(packed), vaddr, cr, soff);
                                        }
                                        else
                                        {
                                            buffer_store_short<static_cast<unsigned>(c * 32)>(
                                                val, vaddr, cr, soff);
                                        }
                                    }
                                });
                            }
                        });
                    };
                    if (lk == 0)
                        store_s1(number<0>{});
                    else
                        store_s1(number<1>{});
                }
                return;
            }
            else
            {
                const int slice_base   = lk * (BM * ReductionStride);
                const int n_local_base = wn * 64 + (lane % 16);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        if (mb + r * 16 + j * 4 < d.m)
                        {
                            const int m_local = r * 16 + (lane / 16) + j * 4;
#pragma unroll
                            for (int c = 0; c < RN; ++c)
                            {
                                const int raw_col = n_local_base + c * 16;
                                const int lds_col = raw_col ^ ((m_local & 7) * 4);
                                red_lds[slice_base + m_local * ReductionStride + lds_col] =
                                    acc[r][c][j];
                            }
                        }
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }
            const long long rem_rows = static_cast<long long>(d.m) - mb;
            if (rem_rows <= 0)
                return;
            const int valid_rows  = rem_rows < BM ? static_cast<int>(rem_rows) : BM;
            constexpr int ColsPerThread = 4;
            constexpr int ThreadsPerRow = BN / ColsPerThread;
            constexpr int RowsPerPass   = Threads / ThreadsPerRow;
            constexpr int TotalPasses   = (BM + RowsPerPass - 1) / RowsPerPass;

            const int col_local = (tid % ThreadsPerRow) * ColsPerThread;
            const int row_base  = (tid / ThreadsPerRow);

            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
                __builtin_amdgcn_sched_barrier(0);
                using ScaleVector = ext_vector_t<float, 4>;
                ScaleVector cached_scale_b{};
                if constexpr (CacheScaleB)
                    __builtin_memcpy(&cached_scale_b, d.scale_b + nb + col_local,
                                     sizeof(cached_scale_b));
                V4 output_resource{};
                if constexpr (ScaledPairLoad)
                    output_resource = resource(
                        static_cast<OutDataType*>(d.c) + static_cast<long long>(mb) * d.sc,
                        static_cast<unsigned>(valid_rows * d.sc * sizeof(OutDataType)));
#pragma unroll
                for (int p = 0; p < TotalPasses; ++p)
                {
                    const int row_local = p * RowsPerPass + row_base;
                    if (FixedScaleTile || row_local < valid_rows)
                    {
                        if (!FixedScaleTile && nb + col_local >= d.n)
                            continue;
                        const int lds_col = col_local ^ ((row_local & 7) * 4);
                        const int idx = row_local * ReductionStride + lds_col;
                        V4 sum        = *reinterpret_cast<const V4*>(&red_lds[idx]);
                        if constexpr (!HalfReduction)
                        {
#pragma unroll
                            for (int s = 1; s < LSU; ++s)
                            {
                                const V4 term = *reinterpret_cast<const V4*>(&red_lds[s * (BM * ReductionStride) + idx]);
                                sum[0] += term[0];
                                sum[1] += term[1];
                                sum[2] += term[2];
                                sum[3] += term[3];
                            }
                        }
                        const float sa = (PreloadScale && LSU > 1 && !HalfReduction)
                                             ? preloaded_scale_a[p]
                                             : d.scale_a[mb + row_local];
                        auto* out_row = static_cast<OutDataType*>(d.c) +
                                        static_cast<long long>(mb + row_local) * d.sc;
                        const int n = nb + col_local;
                        if (FixedScaleTile || n + 3 < d.n)
                        {
                            using F4 = ext_vector_t<float, 4>;
                            F4 sb;
                            if constexpr (PreloadScale && LSU > 1 && !HalfReduction)
                                sb = preloaded_scale_b;
                            else if constexpr (CacheScaleB)
                                sb = cached_scale_b;
                            else
                                __builtin_memcpy(&sb, d.scale_b + n, sizeof(sb));
                            uint64_t packed = 0;
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                const float f = static_cast<float>(sum[c]) * (sa * sb[c]);
                                const uint16_t value = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
                                packed |= static_cast<uint64_t>(value) << (c * 16);
                            }
                            if constexpr (ScaledPairLoad)
                            {
                                const unsigned offset = static_cast<unsigned>(
                                    (row_local * d.sc + n) * sizeof(OutDataType));
                                asm volatile("buffer_store_dwordx2 %0, %1, %2, 0 offen"
                                             :
                                             : "v"(packed), "v"(offset), "s"(output_resource)
                                             : "memory");
                            }
                            else
                            __builtin_memcpy(out_row + n, &packed, sizeof(packed));
                        }
                        else
                        {
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                if (n + c < d.n)
                                {
                                    const float f = static_cast<float>(sum[c]) *
                                                    (sa * d.scale_b[n + c]);
                                    out_row[n + c] = int8_nn_scale_out<OutDataType>(f);
                                }
                            }
                        }
                    }
                }
#pragma clang diagnostic pop
            }
        }
    }
};

} // namespace ck_tile
