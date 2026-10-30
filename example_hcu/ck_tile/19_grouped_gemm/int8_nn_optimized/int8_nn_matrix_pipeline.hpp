// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_types.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// Dedicated INT8 NN experiment. B stays [K,N] in LDS: the matrix read
// redistributes a 32x32 byte tile into two native 16x16x32 operand fragments.
// No prepacked B, host Matmul loop, or shared BF16 pipeline modifications.
template <int BM,
          int BN,
          int WM,
          int WN,
          bool Direct,
          int Slots         = 2,
          bool Swizzle      = false,
          bool OperandAhead = false,
          bool V7Schedule   = false,
          int Band          = 1,
          bool Pad          = false,
          int EpiTiles      = 2,
          int EpiSwizzle    = 0,
          int LongKPolicy   = 0>
struct Int8NNMatrixPipeline
{
    static constexpr int Threads = WM * WN * 64, BK = 32;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
    static constexpr int ABytes = BM * BK, BBytes = BK * BN, StageBytes = ABytes + BBytes;
    static constexpr int BSwizzleMask = (BN / 16 - 1) < 7 ? (BN / 16 - 1) : 7;
    static constexpr int EpiPitch = EpiSwizzle ? EpiTiles * 16 : 36, EpiWaveInts = 16 * EpiPitch;
    static constexpr int EpiBytes = WM * WN * EpiWaveInts * 4;
    static constexpr int LdsBytes = StageBytes * Slots > EpiBytes ? StageBytes* Slots : EpiBytes;
    static_assert((EpiTiles == 2 && EpiSwizzle == 0) || (EpiTiles == 4 && EpiSwizzle == 1));
    static_assert(RN % EpiTiles == 0);
    static_assert(EpiSwizzle || EpiTiles == 2);
    static_assert(RN % 2 == 0 && BM % (WM * 16) == 0 && BN % (WN * 16) == 0);
    static_assert(Direct && Swizzle && !OperandAhead && !Pad);
    static_assert((V7Schedule && Slots == 4) || (!V7Schedule && Slots == 2));
    static_assert(!V7Schedule || (Direct && Slots == 4 && !OperandAhead && !Pad));
    static_assert(!V7Schedule || (ABytes % (Threads * 16) == 0 || 2 * ABytes == Threads * 16));
    static_assert(!V7Schedule || (BBytes % (Threads * 16) == 0 || 2 * BBytes == Threads * 16));
    static_assert((BN & (BN - 1)) == 0);
    static_assert(Band >= 1);
    static_assert(LongKPolicy == 0 || LongKPolicy == 3 || LongKPolicy == 4 || LongKPolicy == 5 ||
                  LongKPolicy == 6);
    static constexpr int ReadPolicy =
        (LongKPolicy == 3 || LongKPolicy == 4 || LongKPolicy == 5) ? 1 : 0;
    static constexpr int LoadPolicy =
        (LongKPolicy == 3) ? 1
                           : ((LongKPolicy == 4 || LongKPolicy == 5 || LongKPolicy == 6) ? 2 : 0);
    static constexpr bool StickyPriority = LongKPolicy == 5;
    using U4                             = ext_vector_t<unsigned, 4>;
    using V2                             = ext_vector_t<int, 2>;
    using V4                             = ext_vector_t<int, 4>;
    CK_TILE_DEVICE static int b_xor(int k)
    {
        const int p = k & BSwizzleMask;
        if constexpr (V7Schedule)
            return (((p & 3) << 1) | ((p >> 2) & 1)) * 16;
        else
            return p * 16;
    }

    CK_TILE_DEVICE static V4 matrix_read(const unsigned char* p)
    {
        V4 v;
        const unsigned address = static_cast<unsigned>(reinterpret_cast<uintptr_t>(p));
        asm volatile("ds_read_m32x32_b8 %0, %1" : "=v"(v) : "v"(address) : "memory");
        return v;
    }
    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes)
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return V4{static_cast<int>(address),
                  static_cast<int>(address >> 32),
                  static_cast<int>(bytes),
                  0x00020000};
    }
    CK_TILE_DEVICE static void direct_load(V4 r, unsigned vaddr, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %2\n\tbuffer_load_dwordx4 %0, %1, 0 offen lds" ::"v"(vaddr),
                     "s"(r),
                     "s"(base)
                     : "memory");
    }
    CK_TILE_DEVICE static void
    direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds" ::"v"(vaddr),
                     "s"(r),
                     "s"(soffset),
                     "s"(base)
                     : "memory");
    }
    CK_TILE_DEVICE static void
    direct_load_indexed(V4 r, uint64_t pair, unsigned soffset, unsigned base)
    {
        asm volatile(
            "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 idxen offen slc lds" ::"v"(pair),
            "s"(r),
            "s"(soffset),
            "s"(base)
            : "memory");
    }
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) unsigned char storage[LdsBytes];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, wm = wave / WN,
                  wn = wave % WN;
        int mi = blockIdx.y, ni = blockIdx.x;
        if constexpr (Band > 1)
        {
            const int mt = (d.m + BM - 1) / BM, nt = d.n / BN;
            const int linear = mi * nt + ni, band = linear / (nt * Band);
            const int rem = mt - band * Band, h = rem < Band ? rem : Band,
                      in = linear - band * nt * Band;
            mi           = band * Band + in % h;
            ni           = in / h;
        }
        const int mb = mi * BM, nb = ni * BN;
        const auto ar = resource(d.a, static_cast<unsigned>(static_cast<long long>(d.m) * d.sa));
        const auto br = resource(d.b, static_cast<unsigned>(static_cast<long long>(d.k) * d.sb));
        unsigned a_stride_desc = 64;
        if constexpr (V7Schedule)
        {
            while (a_stride_desc * 2 <= static_cast<unsigned>(d.sa) && a_stride_desc * 2 <= 0x3fffu)
                a_stride_desc *= 2;
        }
        auto ar_indexed = ar;
        if constexpr (V7Schedule)
            ar_indexed[1] |= static_cast<int>((a_stride_desc << 16) | (1u << 30));
        V4 acc[RM][RN]{};
        struct FixedLoadAddresses
        {
            uint64_t a_pair;
            unsigned b_offset;
            unsigned a_lds;
            unsigned b_lds;
            unsigned b_step;
        };
        [[maybe_unused]] const auto fixed_load = [&]() {
            FixedLoadAddresses fixed{};
            if constexpr (V7Schedule && LoadPolicy == 2)
            {
                static_assert(BM == 256 && BN == 256 && Threads == 512);
                const unsigned row    = tid / 2;
                const unsigned ak     = ((tid * 16) % 32) ^ (((row >> 2) & 1) * 16);
                const unsigned index  = mb + row;
                const unsigned offset = index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
                fixed.a_pair = static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
                const unsigned bk   = (tid * 16) / BN;
                const unsigned bn   = ((tid * 16) % BN) ^ b_xor(bk);
                fixed.b_offset      = bk * d.sb + nb + bn;
                const unsigned base = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
                fixed.a_lds         = __builtin_amdgcn_readfirstlane(base + wave * 1024);
                fixed.b_lds         = __builtin_amdgcn_readfirstlane(base + ABytes + wave * 1024);
                fixed.b_step        = static_cast<unsigned>(d.sb) * BK;
            }
            return fixed;
        }();
        auto load = [&](int stage, int slot) {
            if constexpr (V7Schedule && LoadPolicy > 0)
            {
                static_assert(BM == 256 && BN == 256 && Threads == 512);
                static_assert(ABytes == Threads * 16 && BBytes == Threads * 16);
                if constexpr (LoadPolicy == 2)
                {
                    direct_load_indexed(ar_indexed,
                                        fixed_load.a_pair,
                                        stage * BK,
                                        fixed_load.a_lds + slot * StageBytes);
                    direct_load_scalar(br,
                                       fixed_load.b_offset,
                                       stage * fixed_load.b_step,
                                       fixed_load.b_lds + slot * StageBytes);
                }
                else
                {
                    const unsigned row   = tid / 2;
                    const unsigned ak    = ((tid * 16) % 32) ^ (((row >> 2) & 1) * 16);
                    const unsigned index = mb + row;
                    const unsigned offset =
                        index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
                    const uint64_t pair =
                        static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
                    const unsigned base =
                        static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
                    const unsigned a_base =
                        __builtin_amdgcn_readfirstlane(base + slot * StageBytes + wave * 1024);
                    direct_load_indexed(ar_indexed, pair, stage * BK, a_base);
                    const unsigned bk     = (tid * 16) / BN;
                    const unsigned bn     = ((tid * 16) % BN) ^ b_xor(bk);
                    const unsigned b_base = __builtin_amdgcn_readfirstlane(
                        base + slot * StageBytes + ABytes + wave * 1024);
                    direct_load_scalar(br, bk * d.sb + nb + bn, stage * BK * d.sb, b_base);
                }
            }
            else
            {

                auto* as = storage + slot * StageBytes;
                auto* bs = as + ABytes;
#pragma unroll
                for (int q = 0; q < (ABytes + Threads * 16 - 1) / (Threads * 16); ++q)
                {
                    const int linear = tid * 16 + q * Threads * 16, row = linear / 32;
                    const int k = (linear % 32) ^ (Swizzle ? ((row >> 2) & 1) * 16 : 0);
                    if (linear < ABytes)
                    {
                        if constexpr (Direct)
                        {
                            const unsigned base = __builtin_amdgcn_readfirstlane(
                                static_cast<unsigned>(reinterpret_cast<uintptr_t>(as)) +
                                wave * 1024 + q * Threads * 16);
                            if constexpr (V7Schedule)
                            {
                                // The host sends M tails and tiny K to the two-slot
                                // path, so this hot loop has no layout branch.
                                const unsigned index = mb + row;
                                const unsigned offset =
                                    index * (static_cast<unsigned>(d.sa) - a_stride_desc) + k;
                                const uint64_t pair = static_cast<uint64_t>(index) |
                                                      (static_cast<uint64_t>(offset) << 32);
                                direct_load_indexed(ar_indexed, pair, stage * BK, base);
                            }
                            else
                            {
                                unsigned address = (mb + row) * d.sa + stage * BK + k;
                                if constexpr (Pad)
                                    if (mb + row >= d.m || stage * BK + k + 15 >= d.k)
                                        address = 0x80000000u;
                                direct_load(ar, address, base);
                            }
                        }
                        else
                        {
                            U4 v{};
                            if (mb + row < d.m)
                                v = *reinterpret_cast<const U4*>(
                                    d.a + static_cast<long long>(mb + row) * d.sa + stage * BK + k);
                            *reinterpret_cast<U4*>(as + linear) = v;
                        }
                    }
                }
#pragma unroll
                for (int q = 0; q < (BBytes + Threads * 16 - 1) / (Threads * 16); ++q)
                {
                    const int linear = tid * 16 + q * Threads * 16, k = linear / BN;
                    const int n = (linear % BN) ^
                                  (Swizzle ? (V7Schedule ? b_xor(k) : (k & BSwizzleMask) * 16) : 0);
                    if (linear < BBytes)
                    {
                        if constexpr (Direct)
                        {
                            const unsigned base = __builtin_amdgcn_readfirstlane(
                                static_cast<unsigned>(reinterpret_cast<uintptr_t>(bs)) +
                                wave * 1024 + q * Threads * 16);
                            if constexpr (V7Schedule)
                                direct_load_scalar(br, k * d.sb + nb + n, stage * BK * d.sb, base);
                            else
                            {
                                unsigned address = (stage * BK + k) * d.sb + nb + n;
                                if constexpr (Pad)
                                    if (stage * BK + k >= d.k || nb + n + 15 >= d.n)
                                        address = 0x80000000u;
                                direct_load(br, address, base);
                            }
                        }
                        else
                        {
                            U4 v = *reinterpret_cast<const U4*>(
                                d.b + static_cast<long long>(stage * BK + k) * d.sb + nb + n);
                            *reinterpret_cast<U4*>(bs + linear) = v;
                        }
                    }
                }
            }
        };
        auto arrive = []() {
            // Direct-to-LDS is tracked by VM; ordinary stores by LGKM.
            if constexpr (Direct)
            {
                asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
            }
            else
            {
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
            }
        };
        auto read = [&](int slot, V2(&av)[RM], V2(&bv)[RN]) {
            const auto* as = storage + slot * StageBytes;
            const auto* bs = as + ABytes;
#pragma unroll
            for (int c = 0; c < RN; c += 2)
            {
                const int n =
                    (wn * RN * 16 + c * 16 + (lane % 2) * 16) ^
                    (Swizzle ? (V7Schedule ? b_xor(lane / 2) : ((lane / 2) & BSwizzleMask) * 16)
                             : 0);
                const V4 v = matrix_read(bs + (lane / 2) * BN + n);
                bv[c]      = V2{v[0], v[1]};
                bv[c + 1]  = V2{v[2], v[3]};
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int row = wm * RM * 16 + r * 16 + lane % 16;
                const int k   = (lane / 16) * 8 ^ (Swizzle ? ((row >> 2) & 1) * 16 : 0);
                if constexpr (V7Schedule)
                {
                    // Exactly one LGKM event per A fragment for partial waits.
                    const unsigned address =
                        static_cast<unsigned>(reinterpret_cast<uintptr_t>(as + row * BK + k));
                    asm volatile("ds_read_b64 %0, %1" : "=v"(av[r]) : "v"(address) : "memory");
                }
                else
                    av[r] = *reinterpret_cast<const V2*>(as + row * BK + k);
            }
        };
        auto compute = [&](V2(&av)[RM], V2(&bv)[RN]) {
            asm volatile("s_setprio 3" ::: "memory");
            if constexpr (V7Schedule && BM == 256 && BN == 256)
            {
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            else
            {
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            if constexpr (V7Schedule)
                asm volatile("s_setprio 1" ::: "memory");
            else
                asm volatile("s_setprio 0" ::: "memory");
        };
        auto read_fixed = [&](auto slot, V2(&av)[RM], V2(&bv)[RN]) {
            constexpr unsigned Offset = decltype(slot)::value * StageBytes;
#pragma unroll
            for (int c = 0; c < RN; c += 2)
            {
                const int n =
                    (wn * RN * 16 + c * 16 + (lane % 2) * 16) ^
                    (Swizzle ? (V7Schedule ? b_xor(lane / 2) : ((lane / 2) & BSwizzleMask) * 16)
                             : 0);
                const unsigned address = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(storage + (lane / 2) * BN + n));
                V4 v;
                asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                             : "=v"(v)
                             : "v"(address), "n"(Offset + ABytes)
                             : "memory");
                bv[c]     = V2{v[0], v[1]};
                bv[c + 1] = V2{v[2], v[3]};
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int row = wm * RM * 16 + r * 16 + lane % 16;
                const int k   = (lane / 16) * 8 ^ (Swizzle ? ((row >> 2) & 1) * 16 : 0);
                const unsigned address =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * BK + k));
                asm volatile("ds_read_b64 %0, %1 offset:%2"
                             : "=v"(av[r])
                             : "v"(address), "n"(Offset)
                             : "memory");
            }
        };
        auto read_half = [&](auto slot, auto half, V2(&av)[RM], V2(&bv)[RN]) {
            constexpr unsigned Offset = decltype(slot)::value * StageBytes;
            constexpr int Half        = decltype(half)::value;
#pragma unroll
            for (int c = Half * (RN / 2); c < (Half + 1) * (RN / 2); c += 2)
            {
                const int n = (wn * RN * 16 + c * 16 + (lane % 2) * 16) ^ b_xor(lane / 2);
                const unsigned address = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(storage + (lane / 2) * BN + n));
                V4 v;
                asm volatile("ds_read_m32x32_b8 %0, %1 offset:%2"
                             : "=v"(v)
                             : "v"(address), "n"(Offset + ABytes)
                             : "memory");
                bv[c]     = V2{v[0], v[1]};
                bv[c + 1] = V2{v[2], v[3]};
            }
#pragma unroll
            for (int r = Half * (RM / 2); r < (Half + 1) * (RM / 2); ++r)
            {
                const int row = wm * RM * 16 + r * 16 + lane % 16;
                const int k   = (lane / 16) * 8 ^ (((row >> 2) & 1) * 16);
                const unsigned address =
                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage + row * BK + k));
                asm volatile("ds_read_b64 %0, %1 offset:%2"
                             : "=v"(av[r])
                             : "v"(address), "n"(Offset)
                             : "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
        };
        auto compute_half = [&](auto half, V2(&av)[RM], V2(&bv)[RN]) {
            constexpr int Half = decltype(half)::value;
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (!StickyPriority || Half == 0)
                asm volatile("s_setprio 3" ::: "memory");
#pragma unroll
            for (int c = Half * (RN / 2); c < (Half + 1) * (RN / 2); ++c)
            {
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
            }
            if constexpr (!StickyPriority || Half == 1)
                asm volatile("s_setprio 1" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        };
        const int stages = Pad ? (d.k + BK - 1) / BK : d.k / BK;
        if constexpr (V7Schedule)
        {
            // V7 phase discipline: four LDS slots, three operand banks,
            // read k+2, prefetch k+5, and retain two future VM stages.
            constexpr int Reads = RM + RN / 2, Step = Threads * 16;
            V2 av[3][RM], bv[3][RN];
            for (int st = 0; st < 4; ++st)
                load(st, st);
            arrive();
            read_fixed(number<0>{}, av[0], bv[0]);
            read_fixed(number<1>{}, av[1], bv[1]);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            load(4, 0);
            auto run_group = [&](auto group) {
                constexpr bool ComputeFirst = decltype(group)::value == 0;
                constexpr int Loads =
                    ABytes / Step + BBytes / Step +
                    (ComputeFirst ? int(ABytes % Step != 0) + int(BBytes % Step != 0) : 0);
                auto step = [&](auto phase, auto tail, int stage) {
                    constexpr int p = decltype(phase)::value, cur = p % 3, next = (p + 2) % 3;
                    constexpr bool IsTail    = decltype(tail)::value != 0;
                    constexpr bool GuardTail = IsTail && BM == 128 && BN == 128;
                    if constexpr (ComputeFirst && ReadPolicy == 0)
                        compute(av[cur], bv[cur]);
                    else if constexpr (ComputeFirst && ReadPolicy == 1)
                        compute_half(number<0>{}, av[cur], bv[cur]);
                    // Unused tail operands stay inside the allocated ring.
                    // Dummy loads wrap to stage 0, keeping request counts fixed.
                    if constexpr (ReadPolicy == 0)
                    {
                        if constexpr (GuardTail)
                        {
                            if (stage + 2 < stages)
                                read_fixed(number<(p + 2) % 4>{}, av[next], bv[next]);
                        }
                        else
                        {
                            read_fixed(number<(p + 2) % 4>{}, av[next], bv[next]);
                        }
                    }
                    else
                    {
                        static_assert(BM == 256 && BN == 256 && RM == 4 && RN == 8);
                        read_half(number<(p + 2) % 4>{}, number<0>{}, av[next], bv[next]);
                        if constexpr (ComputeFirst)
                            compute_half(number<1>{}, av[cur], bv[cur]);
                        read_half(number<(p + 2) % 4>{}, number<1>{}, av[next], bv[next]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if (!GuardTail || stage + 2 < stages)
                        asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(Reads) : "memory");
                    else
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    // At this boundary every wave releases reads through k+1
                    // and completes DMA through k+3. Only DMA k+4 may remain.
                    // Thus DMA k+5 can safely overwrite slot k+1 below, while
                    // the next iteration can read k+3 after this same barrier.
                    if (!GuardTail || stage + 4 < stages)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(Loads) : "memory");
                    else
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    asm volatile("s_barrier" ::: "memory");
                    if constexpr (GuardTail)
                    {
                        if (stage + 5 < stages)
                            load(stage + 5, (p + 5) % 4);
                    }
                    else
                    {
                        const int future =
                            (!IsTail && p < 7) ? stage + 5 : (stage + 5 < stages ? stage + 5 : 0);
                        load(future, (p + 5) % 4);
                    }
                    if constexpr (!ComputeFirst)
                        compute(av[cur], bv[cur]);
                    __builtin_amdgcn_sched_barrier(0);
                };
                int stage = 0;
                for (; stage + 12 <= stages; stage += 12)
                {
                    static_for<0, 12, 1>{}([&](auto p) {
                        step(p, number<0>{}, stage + p);
                    });
                }
                static_for<0, 11, 1>{}([&](auto p) {
                    if (stage + p < stages)
                        step(p, number<1>{}, stage + p);
                });
            };
            if (wave < WM * WN / 2)
                run_group(number<0>{});
            else
                run_group(number<1>{});
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        }
        else
        {
            load(0, 0);
            arrive();
            for (int stage = 0; stage < stages; ++stage)
            {
                const int slot = stage % Slots;
                if (stage + 1 < stages)
                    load(stage + 1, (stage + 1) % Slots);
                V2 av[RM], bv[RN];
                read(slot, av, bv);
                compute(av, bv);
                arrive(); // All readers release the slot before recycling.
            }
        }
        if constexpr (EpiTiles == 2 && EpiSwizzle == 0)
        {
            // Retain the validated wave-local C shuffle and 16B global stores.
            auto* epi = reinterpret_cast<int*>(storage) + wave * EpiWaveInts;
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c0 = 0; c0 < RN; c0 += 2)
                {
#pragma unroll
                    for (int c = 0; c < 2; ++c)
                    {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            epi[(lane % 16) * EpiPitch + c * 16 + lane / 16 + j * 4] =
                                acc[r][c0 + c][j];
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                    for (int q = 0; q < 2; ++q)
                    {
                        const int linear = lane * 4 + q * 256, row = linear / 32, col = linear % 32;
                        V4 v;
                        __builtin_memcpy(&v, epi + row * EpiPitch + col, sizeof(v));
                        const int m = mb + wm * RM * 16 + r * 16 + row,
                                  n = nb + wn * RN * 16 + c0 * 16 + col;
                        if (m < d.m && (!Pad || n + 3 < d.n))
                            __builtin_memcpy(
                                d.c + static_cast<long long>(m) * d.sc + n, &v, sizeof(v));
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
        }
        else
        {
            // Retain the validated wave-local C shuffle and 16B global stores.
            auto* epi = reinterpret_cast<int*>(storage) + wave * EpiWaveInts;
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c0 = 0; c0 < RN; c0 += EpiTiles)
                {
#pragma unroll
                    for (int c = 0; c < EpiTiles; ++c)
                    {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            epi[(lane % 16) * EpiPitch +
                                ((c * 16 + lane / 16 + j * 4) ^
                                 (EpiSwizzle ? ((lane % 16) & 7) * 4 : 0))] = acc[r][c0 + c][j];
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                    for (int q = 0; q < EpiTiles; ++q)
                    {
                        const int linear = lane * 4 + q * 256, row = linear / (16 * EpiTiles),
                                  col = linear % (16 * EpiTiles);
                        V4 v;
                        __builtin_memcpy(&v,
                                         epi + row * EpiPitch +
                                             (col ^ (EpiSwizzle ? (row & 7) * 4 : 0)),
                                         sizeof(v));
                        const int m = mb + wm * RM * 16 + r * 16 + row,
                                  n = nb + wn * RN * 16 + c0 * 16 + col;
                        if (m < d.m && (!Pad || n + 3 < d.n))
                            __builtin_memcpy(
                                d.c + static_cast<long long>(m) * d.sc + n, &v, sizeof(v));
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
        }
    }
};

template <int BM            = 256,
          int BN            = 128,
          int WM            = 4,
          int WN            = 2,
          bool Direct       = false,
          int Slots         = 2,
          bool Swizzle      = false,
          bool OperandAhead = false,
          bool V7Schedule   = false,
          int Band          = 1,
          bool Pad          = false,
          int EpiTiles      = 2,
          int EpiSwizzle    = 0,
          int LongKPolicy   = 0>
inline float launch_int8_nn_matrix(const std::vector<Int8NNDecodeArgs>& args,
                                   const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < (Pad ? 16 : 32) || d.k % (Pad ? 16 : 32) || d.n % (Pad ? 16 : BN) ||
            d.sa != d.k || d.sb != d.n || reinterpret_cast<uintptr_t>(d.a) % 16 ||
            reinterpret_cast<uintptr_t>(d.b) % 16)
            return -1;
    if constexpr (V7Schedule)
    {
        if (args[0].m % BM || args[0].k < 256)
            return launch_int8_nn_matrix<BM,
                                         BN,
                                         WM,
                                         WN,
                                         Direct,
                                         2,
                                         Swizzle,
                                         false,
                                         false,
                                         Band,
                                         Pad,
                                         EpiTiles,
                                         EpiSwizzle,
                                         LongKPolicy>(args, s);
    }
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNMatrixPipeline<BM,
                                                    BN,
                                                    WM,
                                                    WN,
                                                    Direct,
                                                    Slots,
                                                    Swizzle,
                                                    OperandAhead,
                                                    V7Schedule,
                                                    Band,
                                                    Pad,
                                                    EpiTiles,
                                                    EpiSwizzle,
                                                    LongKPolicy>>(args, s);
}
} // namespace ck_tile
