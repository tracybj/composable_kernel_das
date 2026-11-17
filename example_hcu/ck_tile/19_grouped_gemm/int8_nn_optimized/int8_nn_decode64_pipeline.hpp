// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_problem.hpp"
#include "int8_nn_tile_partitioner.hpp"
#include "int8_nn_block_policy.hpp"
#include "int8_nn_epilogue.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// BK=64 4-Slot Direct-to-LDS Matrix Pipeline for Decode M=1..256 (64x128x64 & 128x128x64)
template <int BM, int BN, int WM, int WN, int Band = 1, int StoreColumns = 0, typename OutDataType = bf16_t>
struct Int8NNDecodeMatrix64Pipeline
{
    static constexpr int Threads    = WM * WN * 64;
    static constexpr int BK         = 64;
    static constexpr int Slots      = 4;
    static constexpr int RM         = BM / (WM * 16);
    static constexpr int RN         = BN / (WN * 16);
    static constexpr int ABytes     = BM * BK;
    static constexpr int BBytes     = BK * BN;
    static constexpr int StageBytes = ABytes + BBytes;
    static constexpr int LdsBytes   = Slots * StageBytes;
    static constexpr int ALoads     = ABytes / (Threads * 16);
    static constexpr int BLoads     = BBytes / (Threads * 16);
    static constexpr int Loads      = ALoads + BLoads;
    static constexpr int TwoLoads   = 2 * Loads;
    static constexpr int Reads      = 2 * (RM + RN / 2);
    static_assert(Threads == 256 && BN == 128 && (BM == 64 || BM == 128));
    static_assert(ALoads >= 1 && BLoads == 2);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    CK_TILE_DEVICE static int b_xor(int k)
    {
        const int p = k & 7;
        return (((p & 3) << 1) | ((p >> 2) & 1)) * 16;
    }
    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes) { return Int8NNBlockPolicy::resource(p, bytes); }
    CK_TILE_DEVICE static void direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        Int8NNBlockPolicy::direct_load_scalar<false>(r, vaddr, soffset, base);
    }

    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) unsigned char storage[LdsBytes];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, wm = wave / WN,
                  wn = wave % WN;
        int mi = blockIdx.y, ni = blockIdx.x;
        Int8NNTilePartitioner<BM, BN, Band>::GetOutputTileIndex(mi, ni, d.m, d.n);
        const int mb = mi * BM, nb = ni * BN;
        const auto ar = resource(d.a, static_cast<unsigned>(static_cast<long long>(d.m) * d.sa));
        const auto br = resource(d.b, static_cast<unsigned>(static_cast<long long>(d.k) * d.sb));
        V4 acc[RM][RN]{};

        unsigned a_vaddr[ALoads];
#pragma unroll
        for (int q = 0; q < ALoads; ++q)
        {
            const unsigned linear = static_cast<unsigned>(q * 4096 + tid * 16);
            const int row         = static_cast<int>(linear / 64u);
            const unsigned ak     = (linear % 64u) ^ (static_cast<unsigned>((row >> 1) & 3) * 16u);
            a_vaddr[q]            = (mb + row < d.m)
                                        ? (static_cast<unsigned>(mb + row) * static_cast<unsigned>(d.sa) + ak)
                                        : 0x80000000u;
        }
        const unsigned bk0 = static_cast<unsigned>(tid * 16) / 128u;
        const unsigned bn0 =
            (static_cast<unsigned>(tid * 16) % 128u) ^ static_cast<unsigned>(b_xor(bk0));
        const unsigned b_vaddr =
            bk0 * static_cast<unsigned>(d.sb) + static_cast<unsigned>(nb) + bn0;
        const unsigned base_lds = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
        const unsigned a_lds    = __builtin_amdgcn_readfirstlane(base_lds + wave * 1024);
        const unsigned b_lds    = __builtin_amdgcn_readfirstlane(base_lds + ABytes + wave * 1024);
        const unsigned b_step   = static_cast<unsigned>(d.sb) * 64u;
        const unsigned b_half   = static_cast<unsigned>(d.sb) * 32u;

        auto load = [&](int stage, int slot) {
            const unsigned slot_off = static_cast<unsigned>(slot * StageBytes);
            const unsigned a_soff   = static_cast<unsigned>(stage * 64);
            const unsigned b_soff   = static_cast<unsigned>(stage) * b_step;
#pragma unroll
            for (int q = 0; q < ALoads; ++q)
            {
                direct_load_scalar(ar, a_vaddr[q], a_soff, a_lds + slot_off + q * 4096u);
            }
            direct_load_scalar(br, b_vaddr, b_soff, b_lds + slot_off);
            direct_load_scalar(br, b_vaddr, b_soff + b_half, b_lds + slot_off + 4096u);
        };

        auto read_fixed = [&](auto slot, V2(&av0)[RM], V2(&av1)[RM], V2(&bv0)[RN], V2(&bv1)[RN]) {
            constexpr unsigned Offset = decltype(slot)::value * StageBytes;
#pragma unroll
            for (int c = 0; c < RN; c += 2)
            {
                const int n = (wn * RN * 16 + c * 16 + (lane % 2) * 16) ^ b_xor(lane / 2);
                const unsigned address = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(storage + (lane / 2) * BN + n));
                V4 v0, v1;
                asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                             : "=v"(v0)
                             : "v"(address), "n"(Offset + ABytes)
                             : "memory");
                asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                             : "=v"(v1)
                             : "v"(address), "n"(Offset + ABytes + 4096)
                             : "memory");
                bv0[c]     = V2{v0[0], v0[1]};
                bv0[c + 1] = V2{v0[2], v0[3]};
                bv1[c]     = V2{v1[0], v1[1]};
                bv1[c + 1] = V2{v1[2], v1[3]};
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int row  = wm * RM * 16 + r * 16 + (lane % 16);
                const int swiz = ((row >> 1) & 3) * 16;
                const int k0   = ((lane / 16) * 8) ^ swiz;
                const int k1   = (32 + (lane / 16) * 8) ^ swiz;
                const unsigned ad0 =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * 64 + k0));
                const unsigned ad1 =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * 64 + k1));
                asm volatile("ds_read_b64 %0, %1 offset:%2"
                             : "=v"(av0[r])
                             : "v"(ad0), "n"(Offset)
                             : "memory");
                asm volatile("ds_read_b64 %0, %1 offset:%2"
                             : "=v"(av1[r])
                             : "v"(ad1), "n"(Offset)
                             : "memory");
            }
        };

        auto compute = [&](V2(&av0)[RM], V2(&av1)[RM], V2(&bv0)[RN], V2(&bv1)[RN]) {
            asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][c], av0[r], bv0[c]);
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][c], av1[r], bv1[c]);
            }
            asm volatile("s_setprio 0" ::: "memory");
        };

        const int stages = d.k / BK;
        V2 av0[2][RM], av1[2][RM], bv0[2][RN], bv1[2][RN];
        load(0, 0);
        load(1, 1);
        load(2, 2);
        load(3, 3);
        asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"n"(TwoLoads) : "memory");
        read_fixed(number<0>{}, av0[0], av1[0], bv0[0], bv1[0]);
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

        auto run_group4 = [&](auto group) {
            constexpr bool ComputeAfterBarrier = decltype(group)::value == 0;
            auto step4                         = [&](auto phase, auto tail, int stage) {
                constexpr int p       = decltype(phase)::value;
                constexpr int cur     = p & 1;
                constexpr int next    = (p + 1) & 1;
                constexpr bool IsTail = decltype(tail)::value != 0;
                if (!IsTail || stage + 1 < stages)
                    read_fixed(number<(p + 1) % 4>{}, av0[next], av1[next], bv0[next], bv1[next]);
                if (!IsTail || stage + 4 < stages)
                    load(stage + 4, p % 4);
                __builtin_amdgcn_sched_barrier(0);
                if (!IsTail || stage + 1 < stages)
                    asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(Reads) : "memory");
                else
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if constexpr (!ComputeAfterBarrier)
                {
                    compute(av0[cur], av1[cur], bv0[cur], bv1[cur]);
                    __builtin_amdgcn_sched_barrier(0);
                }
                if (!IsTail || stage + 4 < stages)
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(TwoLoads) : "memory");
                else if (stage + 3 < stages)
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(Loads) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                asm volatile("s_barrier" ::: "memory");
                if constexpr (ComputeAfterBarrier)
                {
                    compute(av0[cur], av1[cur], bv0[cur], bv1[cur]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            };
            int stage = 0;
            for (; stage + 8 <= stages; stage += 4)
            {
                static_for<0, 4, 1>{}([&](auto p) {
                    step4(p, number<0>{}, stage + p);
                });
            }
            static_for<0, 4, 1>{}([&](auto p) {
                step4(p, number<1>{}, stage + p);
            });
            stage += 4;
            if (stage < stages)
            {
                static_for<0, 3, 1>{}([&](auto p) {
                    if (stage + p < stages)
                        step4(p, number<1>{}, stage + p);
                });
            }
        };
        if (wave < 2)
            run_group4(number<0>{});
        else
            run_group4(number<1>{});
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        Int8NNDecode64Epilogue<RM, RN, WM, WN, StoreColumns, OutDataType>::run(
            d, storage, acc, mb, nb, wave, lane);
    }
};

template <int BM, int BN, int WM, int WN, int Band = 1, int StoreColumns = 0>
using Int8NNDecodeRowColTilePipeline = Int8NNDecodeMatrix64Pipeline<BM, BN, WM, WN, Band, StoreColumns>;

} // namespace ck_tile
