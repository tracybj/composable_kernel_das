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
          int LongKPolicy   = 0,
          int ScaleOutput   = -1>
struct Int8NNMatrixPipeline
{
    static constexpr int Threads = WM * WN * 64, BK = 32;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
    static constexpr int ABytes = BM * BK, BBytes = BK * BN, StageBytes = ABytes + BBytes;
    static constexpr int BSwizzleMask = (BN / 16 - 1) < 7 ? (BN / 16 - 1) : 7;
    static constexpr bool DirectEpi   = (EpiTiles == 0 && EpiSwizzle == 2);
    static constexpr int EpiPitch     = DirectEpi ? 0 : (EpiSwizzle ? EpiTiles * 16 : 36);
    static constexpr int EpiWaveInts  = 16 * EpiPitch;
    static constexpr int EpiBytes     = WM * WN * EpiWaveInts * 4;
    static constexpr int LdsBytes = StageBytes * Slots > EpiBytes ? StageBytes* Slots : EpiBytes;
    static_assert((EpiTiles == 2 && EpiSwizzle == 0) || (EpiTiles == 4 && EpiSwizzle == 1) ||
                  DirectEpi);
    static_assert(DirectEpi || RN % EpiTiles == 0);
    static_assert(DirectEpi || EpiSwizzle || EpiTiles == 2);
    static_assert(RN % 2 == 0 && BM % (WM * 16) == 0 && BN % (WN * 16) == 0);
    static_assert(Direct && Swizzle && !OperandAhead);
    static_assert((V7Schedule && Slots == 4) || (!V7Schedule && Slots == 2));
    static_assert(!V7Schedule || (Direct && Slots == 4 && !OperandAhead && !Pad));
    static_assert(!V7Schedule || (ABytes % (Threads * 16) == 0 || 2 * ABytes == Threads * 16));
    static_assert(!V7Schedule || (BBytes % (Threads * 16) == 0 || 2 * BBytes == Threads * 16));
    static_assert((BN & (BN - 1)) == 0);
    static_assert(Band != 0);
    static_assert(LongKPolicy == 0 || LongKPolicy == 3 || LongKPolicy == 4 || LongKPolicy == 5 ||
                  LongKPolicy == 6 || LongKPolicy == 10 || LongKPolicy == 11 || LongKPolicy == 12 ||
                  LongKPolicy == 13 || LongKPolicy == 15 || LongKPolicy == 16);
    static constexpr int ReadPolicy =
        (LongKPolicy == 3 || LongKPolicy == 4 || LongKPolicy == 5) ? 1 : 0;
    static constexpr int LoadPolicy =
        (LongKPolicy == 3) ? 1
                           : ((LongKPolicy == 4 || LongKPolicy == 5 || LongKPolicy == 6) ? 2 : 0);
    static constexpr bool StickyPriority = LongKPolicy == 5;
    static constexpr bool Ring4Deep      = LongKPolicy >= 10;
    static_assert(Band >= 1 || Ring4Deep);
    using U4 = ext_vector_t<unsigned, 4>;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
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
    template <bool Slc = false>
    CK_TILE_DEVICE static void
    direct_load_scalar_ring4(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds" ::"v"(vaddr),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
        else
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds" ::"v"(vaddr),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
    }
    template <bool Slc = true>
    CK_TILE_DEVICE static void
    direct_load_indexed_ring4(V4 r, uint64_t pair, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 idxen offen slc lds" ::"v"(
                    pair),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
        else
        {
            asm volatile(
                "s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 idxen offen lds" ::"v"(pair),
                "s"(r),
                "s"(soffset),
                "s"(base)
                : "memory");
        }
    }
    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
        else
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
    }
    template <unsigned ImmOffset, bool Slc = false>
    CK_TILE_DEVICE static void buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (Slc)
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4 slc"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
        else
        {
            if constexpr (ImmOffset == 0)
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                             : "memory");
            }
            else
            {
                asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
                             :
                             : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                             : "memory");
            }
        }
    }
    // Scale in FP32 and round to BF16 before redistribution. The register
    // ownership is HCU MMAC's layout; AMD MFMA distributions are not reused.
    CK_TILE_DEVICE static void scale_before_lds_shuffle(const Int8NNDecodeArgs& d,
                                                       V4 (&acc)[RM][RN],
                                                       unsigned char* storage,
                                                       int mb,
                                                       int nb,
                                                       int lane,
                                                       int wave,
                                                       int wm,
                                                       int wn)
    {
        auto* epi = reinterpret_cast<uint16_t*>(storage) + wave * EpiWaveInts;
        float scale_a[RM];
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
            scale_a[r] = m < d.m ? d.scale_a[m] : 0.0f;
        }
#pragma unroll
        for (int c0 = 0; c0 < RN; c0 += 2)
        {
            float scale_b[2][4];
#pragma unroll
            for (int c = 0; c < 2; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + (c0 + c) * 16 + lane / 16 + j * 4;
                    scale_b[c][j] = n < d.n ? d.scale_b[n] : 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        const float f = static_cast<float>(acc[r][c0 + c][j]) *
                                        (scale_a[r] * scale_b[c][j]);
                        epi[(lane % 16) * EpiPitch + c * 16 + lane / 16 + j * 4] =
                            bit_cast<uint16_t>(int8_nn_scale_bf16(f));
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
                for (int q = 0; q < 2; ++q)
                {
                    const int linear = lane * 4 + q * 256;
                    const int row = linear / 32;
                    const int col = linear % 32;
                    uint64_t packed;
                    __builtin_memcpy(&packed, epi + row * EpiPitch + col, sizeof(packed));
                    const int m = mb + wm * RM * 16 + r * 16 + row;
                    const int n = nb + wn * RN * 16 + c0 * 16 + col;
                    if (m < d.m && n + 3 < d.n)
                    {
                        auto* out = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc + n;
                        __builtin_memcpy(out, &packed, sizeof(packed));
                    }
                    else if (m < d.m)
                    {
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            if (n + k < d.n)
                                static_cast<bf16_t*>(d.c)[static_cast<long long>(m) * d.sc + n + k] =
                                    bit_cast<bf16_t>(static_cast<uint16_t>(packed >> (k * 16)));
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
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
        else if constexpr (Band < 0)
        {
            constexpr int NBand = -Band;
            const int mt = (d.m + BM - 1) / BM, nt = d.n / BN;
            const int linear = mi * nt + ni, nband = linear / (mt * NBand);
            const int rem_n = nt - nband * NBand, w = rem_n < NBand ? rem_n : NBand,
                      in = linear - nband * mt * NBand;
            ni           = nband * NBand + in % w;
            mi           = in / w;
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
        if constexpr (Ring4Deep)
        {
            static constexpr int BLoads   = BBytes / (Threads * 16);
            static constexpr int Reads    = RM + RN / 2;
            static constexpr int Loads    = 1 + BLoads;
            static constexpr int TwoLoads = 2 * Loads;
            static_assert(V7Schedule && Slots == 4 && DirectEpi);
            static_assert(ABytes == Threads * 16 && (BLoads == 1 || BLoads == 2));
            constexpr bool UseSlcA = (LongKPolicy == 11 || LongKPolicy == 13);
            constexpr bool UseSlcC = (LongKPolicy == 12 || LongKPolicy == 13 || LongKPolicy == 16);
            constexpr int PrioMode =
                (LongKPolicy == 10 || LongKPolicy == 12 || LongKPolicy == 13) ? 1 : 0;

            const unsigned row    = (tid * 16) / BK;
            const unsigned ak     = ((tid * 16) % 32) ^ (((row >> 2) & 1) * 16);
            const unsigned index  = static_cast<unsigned>(mb) + row;
            const unsigned offset = index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
            const uint64_t a_pair =
                static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
            const unsigned bk       = (tid * 16) / BN;
            const unsigned bn       = ((tid * 16) % BN) ^ b_xor(bk);
            const unsigned b_offset = bk * d.sb + nb + bn;
            const unsigned base_lds = static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
            const unsigned a_lds    = __builtin_amdgcn_readfirstlane(base_lds + wave * 1024);
            const unsigned b_lds  = __builtin_amdgcn_readfirstlane(base_lds + ABytes + wave * 1024);
            const unsigned b_step = static_cast<unsigned>(d.sb) * BK;
            const unsigned b_half_step = static_cast<unsigned>(d.sb) * 16u;

            auto load4 = [&](int stage, int slot) {
                const unsigned slot_bytes = static_cast<unsigned>(slot * StageBytes);
                direct_load_indexed_ring4<UseSlcA>(
                    ar_indexed, a_pair, static_cast<unsigned>(stage * BK), a_lds + slot_bytes);
                direct_load_scalar_ring4<false>(
                    br, b_offset, static_cast<unsigned>(stage) * b_step, b_lds + slot_bytes);
                if constexpr (BLoads == 2)
                {
                    direct_load_scalar_ring4<false>(br,
                                                    b_offset,
                                                    static_cast<unsigned>(stage) * b_step +
                                                        b_half_step,
                                                    b_lds + slot_bytes + 4096u);
                }
            };
            auto read_fixed4 = [&](auto slot, V2(&av)[RM], V2(&bv)[RN]) {
                constexpr unsigned Offset = decltype(slot)::value * StageBytes;
#pragma unroll
                for (int c = 0; c < RN; c += 2)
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
                for (int r = 0; r < RM; ++r)
                {
                    const int r_row        = wm * RM * 16 + r * 16 + lane % 16;
                    const int k            = (lane / 16) * 8 ^ (((r_row >> 2) & 1) * 16);
                    const unsigned address = static_cast<unsigned>(
                        reinterpret_cast<uintptr_t>(storage + r_row * BK + k));
                    asm volatile("ds_read_b64 %0, %1 offset:%2"
                                 : "=v"(av[r])
                                 : "v"(address), "n"(Offset)
                                 : "memory");
                }
            };
            auto compute4 = [&](V2(&av)[RM], V2(&bv)[RN]) {
                if constexpr (PrioMode == 1)
                    asm volatile("s_setprio 1" ::: "memory");
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32TransC{}(acc[r][c], av[r], bv[c]);
                }
                if constexpr (PrioMode == 1)
                    asm volatile("s_setprio 0" ::: "memory");
            };

            const int stages = d.k / BK;
            V2 av[2][RM], bv[2][RN];
            load4(0, 0);
            load4(1, 1);
            load4(2, 2);
            load4(3, 3);
            asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"n"(TwoLoads) : "memory");
            read_fixed4(number<0>{}, av[0], bv[0]);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            auto run_group4_deep = [&](auto group) {
                constexpr bool ComputeAfterBarrier = decltype(group)::value == 0;
                auto step4                         = [&](auto phase, auto tail, int stage) {
                    constexpr int p       = decltype(phase)::value;
                    constexpr int cur     = p & 1;
                    constexpr int next    = (p + 1) & 1;
                    constexpr bool IsTail = decltype(tail)::value != 0;
                    if (!IsTail || stage + 1 < stages)
                        read_fixed4(number<(p + 1) % 4>{}, av[next], bv[next]);
                    if (!IsTail || stage + 4 < stages)
                        load4(stage + 4, p % 4);
                    __builtin_amdgcn_sched_barrier(0);
                    if (!IsTail || stage + 1 < stages)
                        asm volatile("s_waitcnt lgkmcnt(%0)" ::"n"(Reads) : "memory");
                    else
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    if constexpr (!ComputeAfterBarrier)
                    {
                        compute4(av[cur], bv[cur]);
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
                        compute4(av[cur], bv[cur]);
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
            if (wave < WM * WN / 2)
                run_group4_deep(number<0>{});
            else
                run_group4_deep(number<1>{});
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");

        if (ScaleOutput == 0 || (ScaleOutput < 0 && d.scale_mode == 0))
        {
            const int wave_s = __builtin_amdgcn_readfirstlane(wave);
            const int wm_s   = wave_s / WN;
            const int wn_s   = wave_s % WN;
            const int mb_s   = __builtin_amdgcn_readfirstlane(mb);
            const int nb_s   = __builtin_amdgcn_readfirstlane(nb);
            const unsigned sc_bytes =
                __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 4u);
            const int m_wave_base    = mb_s + wm_s * RM * 16;
            const long long rem_rows = static_cast<long long>(d.m) - m_wave_base;
            if (rem_rows <= 0)
                return;
            const unsigned long long rem_bytes =
                static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
            const unsigned cr_bytes =
                rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
            const auto cr = resource(static_cast<int*>(d.c) + static_cast<long long>(m_wave_base) * d.sc, cr_bytes);
            const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                   static_cast<unsigned>(nb_s + wn_s * RN * 16 + (lane % 16)) * 4u;
            static_for<0, RM, 1>{}([&](auto r_idx) {
                constexpr int r = decltype(r_idx)::value;
                static_for<0, 4, 1>{}([&](auto j_idx) {
                    constexpr int j = decltype(j_idx)::value;
                    if (r * 16 + j * 4 < rem_rows)
                    {
                        const unsigned soff = __builtin_amdgcn_readfirstlane(
                            static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                        static_for<0, RN, 1>{}([&](auto c_idx) {
                            constexpr int c = decltype(c_idx)::value;
                            buffer_store_int32<static_cast<unsigned>(c * 64), UseSlcC>(
                                acc[r][c][j], vaddr, cr, soff);
                        });
                    }
                });
            });
        }
        else
        {
            const int wave_s = __builtin_amdgcn_readfirstlane(wave);
            const int wm_s   = wave_s / WN;
            const int wn_s   = wave_s % WN;
            const int mb_s   = __builtin_amdgcn_readfirstlane(mb);
            const int nb_s   = __builtin_amdgcn_readfirstlane(nb);
            const unsigned sc_bytes =
                __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 2u);
            const int m_wave_base    = mb_s + wm_s * RM * 16;
            const long long rem_rows = static_cast<long long>(d.m) - m_wave_base;
            if (rem_rows <= 0)
                return;
            const unsigned long long rem_bytes =
                static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
            const unsigned cr_bytes =
                rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
            const auto cr = resource(static_cast<bf16_t*>(d.c) + static_cast<long long>(m_wave_base) * d.sc, cr_bytes);
            const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                   static_cast<unsigned>(nb_s + wn_s * RN * 16 + (lane % 16)) * 2u;
            float sb[RN];
            static_for<0, RN, 1>{}([&](auto c_idx) {
                constexpr int c = decltype(c_idx)::value;
                const int col = nb_s + wn_s * RN * 16 + c * 16 + (lane % 16);
                sb[c] = (col < d.n) ? d.scale_b[col] : 0.0f;
            });
            static_for<0, RM, 1>{}([&](auto r_idx) {
                constexpr int r = decltype(r_idx)::value;
                static_for<0, 4, 1>{}([&](auto j_idx) {
                    constexpr int j = decltype(j_idx)::value;
                    const int cur_row = r * 16 + j * 4 + (lane / 16);
                    if (cur_row < rem_rows)
                    {
                        const float sa = d.scale_a[m_wave_base + cur_row];
                        const unsigned soff = __builtin_amdgcn_readfirstlane(
                            static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                        static_for<0, RN, 1>{}([&](auto c_idx) {
                            constexpr int c = decltype(c_idx)::value;
                            const int col = nb_s + wn_s * RN * 16 + c * 16 + (lane % 16);
                            if (col < d.n)
                            {
                                const uint16_t val = scale_elem_to_bf16(acc[r][c][j], sa, sb[c]);
                                buffer_store_short<static_cast<unsigned>(c * 32), UseSlcC>(
                                    val, vaddr, cr, soff);
                            }
                        });
                    }
                });
            });
        }
        }
        else
        {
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
                    const unsigned row   = tid / 2;
                    const unsigned ak    = ((tid * 16) % 32) ^ (((row >> 2) & 1) * 16);
                    const unsigned index = mb + row;
                    const unsigned offset =
                        index * (static_cast<unsigned>(d.sa) - a_stride_desc) + ak;
                    fixed.a_pair =
                        static_cast<uint64_t>(index) | (static_cast<uint64_t>(offset) << 32);
                    const unsigned bk = (tid * 16) / BN;
                    const unsigned bn = ((tid * 16) % BN) ^ b_xor(bk);
                    fixed.b_offset    = bk * d.sb + nb + bn;
                    const unsigned base =
                        static_cast<unsigned>(reinterpret_cast<uintptr_t>(storage));
                    fixed.a_lds  = __builtin_amdgcn_readfirstlane(base + wave * 1024);
                    fixed.b_lds  = __builtin_amdgcn_readfirstlane(base + ABytes + wave * 1024);
                    fixed.b_step = static_cast<unsigned>(d.sb) * BK;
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
                                        d.a + static_cast<long long>(mb + row) * d.sa + stage * BK +
                                        k);
                                *reinterpret_cast<U4*>(as + linear) = v;
                            }
                        }
                    }
#pragma unroll
                    for (int q = 0; q < (BBytes + Threads * 16 - 1) / (Threads * 16); ++q)
                    {
                        const int linear = tid * 16 + q * Threads * 16, k = linear / BN;
                        const int n =
                            (linear % BN) ^
                            (Swizzle ? (V7Schedule ? b_xor(k) : (k & BSwizzleMask) * 16) : 0);
                        if (linear < BBytes)
                        {
                            if constexpr (Direct)
                            {
                                const unsigned base = __builtin_amdgcn_readfirstlane(
                                    static_cast<unsigned>(reinterpret_cast<uintptr_t>(bs)) +
                                    wave * 1024 + q * Threads * 16);
                                if constexpr (V7Schedule)
                                    direct_load_scalar(
                                        br, k * d.sb + nb + n, stage * BK * d.sb, base);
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
                            const int future = (!IsTail && p < 7)
                                                   ? stage + 5
                                                   : (stage + 5 < stages ? stage + 5 : 0);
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
                if constexpr (ScaleOutput == 2)
                {
                    scale_before_lds_shuffle(d, acc, storage, mb, nb, lane, wave, wm, wn);
                }
                else
                {
    
                    // Retain the validated wave-local C shuffle and 16B global stores.
                    auto* epi = reinterpret_cast<int*>(storage) + wave * EpiWaveInts;
                    using F4 = ext_vector_t<float, 4>;
                    F4 scale_b4[RN / 2];
                    if (ScaleOutput == 1 || (ScaleOutput < 0 && d.scale_mode == 1))
                    {
#pragma unroll
                        for (int c0 = 0; c0 < RN; c0 += 2)
                        {
                            const int col = (lane * 4) % 32;
                            const int n = nb + wn * RN * 16 + c0 * 16 + col;
                            scale_b4[c0 / 2] = SlicedScaleTilePolicy<4>::load_scale_b_vector(d.scale_b, n, d.n);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < RM; ++r)
                    {
                        float scale_a2[2];
                        if (ScaleOutput == 1 || (ScaleOutput < 0 && d.scale_mode == 1))
                        {
#pragma unroll
                            for (int q = 0; q < 2; ++q)
                            {
                                const int row = (lane * 4 + q * 256) / 32;
                                const int m = mb + wm * RM * 16 + r * 16 + row;
                                scale_a2[q] = m < d.m ? d.scale_a[m] : 0.0f;
                            }
                        }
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
                                const int linear = lane * 4 + q * 256, row = linear / 32,
                                          col = linear % 32;
                                V4 v;
                                __builtin_memcpy(&v, epi + row * EpiPitch + col, sizeof(v));
                                const int m = mb + wm * RM * 16 + r * 16 + row,
                                          n = nb + wn * RN * 16 + c0 * 16 + col;
                                if (ScaleOutput == 0 || (ScaleOutput < 0 && d.scale_mode == 0))
                                {
                                    if (m < d.m && (!Pad || n + 3 < d.n))
                                        __builtin_memcpy(
                                            static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc + n, &v, sizeof(v));
                                }
                                else
                                {
                                    if (m < d.m)
                                    {
                                        const float sa = scale_a2[q];
                                        auto* out_row = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
                                        if (!Pad || n + 3 < d.n)
                                        {
                                            const uint64_t p64 = scale_vec4_to_bf16x4_packed(v, sa, scale_b4[c0 / 2]);
                                            __builtin_memcpy(out_row + n, &p64, sizeof(p64));
                                        }
                                        else
                                        {
#pragma unroll
                                            for (int k = 0; k < 4; ++k)
                                            {
                                                if (n + k < d.n)
                                                {
                                                    out_row[n + k] = bit_cast<bf16_t>(
                                                        scale_elem_to_bf16(v[k], sa, scale_b4[c0 / 2][k]));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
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
                            if (ScaleOutput == 0 || (ScaleOutput < 0 && d.scale_mode == 0))
                            {
                                if (m < d.m && (!Pad || n + 3 < d.n))
                                    __builtin_memcpy(
                                        static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc + n, &v, sizeof(v));
                            }
                            else
                            {
                                if (m < d.m)
                                {
                                    const float sa = d.scale_a[m];
                                    auto* out_row = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
                                    if (!Pad || n + 3 < d.n)
                                    {
                                        using F4 = ext_vector_t<float, 4>;
                                        const F4 sb4 = SlicedScaleTilePolicy<4>::load_scale_b_vector(d.scale_b, n, d.n);
                                        const uint64_t p64 = scale_vec4_to_bf16x4_packed(v, sa, sb4);
                                        __builtin_memcpy(out_row + n, &p64, sizeof(p64));
                                    }
                                    else
                                    {
#pragma unroll
                                        for (int k = 0; k < 4; ++k)
                                        {
                                            if (n + k < d.n)
                                            {
                                                const float sb = d.scale_b[n + k];
                                                out_row[n + k] = bit_cast<bf16_t>(scale_elem_to_bf16(v[k], sa, sb));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
                }
            }
        }
    }
};

// BK=64 4-Slot Direct-to-LDS Matrix Pipeline for Decode M=1..256 (64x128x64 & 128x128x64)
template <int BM, int BN, int WM, int WN, int Band = 1>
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
    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes)
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return V4{static_cast<int>(address),
                  static_cast<int>(address >> 32),
                  static_cast<int>(bytes),
                  0x00020000};
    }
    CK_TILE_DEVICE static void
    direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                     :
                     : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                     : "memory");
    }
    template <unsigned ImmOffset>
    CK_TILE_DEVICE static void buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (ImmOffset == 0)
        {
            asm volatile("buffer_store_dword %0, %1, %2, %3 offen"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                         : "memory");
        }
        else
        {
            asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                         : "memory");
        }
    }
    template <unsigned ImmOffset>
    CK_TILE_DEVICE static void buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (ImmOffset == 0)
        {
            asm volatile("buffer_store_short %0, %1, %2, %3 offen"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                         : "memory");
        }
        else
        {
            asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                         : "memory");
        }
    }

    template <int StoreColumns = 0>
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

        if constexpr (StoreColumns == 4)
            if (d.scale_mode == 1)
                asm volatile("s_barrier" ::: "memory");

        if (d.scale_mode == 0)
        {
            const int wave_s         = __builtin_amdgcn_readfirstlane(wave);
            const int wm_s           = wave_s / WN;
            const int wn_s           = wave_s % WN;
            const int mb_s           = __builtin_amdgcn_readfirstlane(mb);
            const int nb_s           = __builtin_amdgcn_readfirstlane(nb);
            const unsigned sc_bytes  = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 4u);
            const int m_wave_base    = mb_s + wm_s * RM * 16;
            const long long rem_rows = static_cast<long long>(d.m) - m_wave_base;
            if (rem_rows <= 0)
                return;
            const unsigned long long rem_bytes =
                static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
            const unsigned cr_bytes =
                rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
            const auto cr        = resource(static_cast<int*>(d.c) + static_cast<long long>(m_wave_base) * d.sc, cr_bytes);
            const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                   static_cast<unsigned>(nb_s + wn_s * RN * 16 + (lane % 16)) * 4u;
            static_for<0, RM, 1>{}([&](auto r_idx) {
                constexpr int r = decltype(r_idx)::value;
                static_for<0, 4, 1>{}([&](auto j_idx) {
                    constexpr int j = decltype(j_idx)::value;
                    if (r * 16 + j * 4 < rem_rows)
                    {
                        const unsigned soff = __builtin_amdgcn_readfirstlane(
                            static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                        static_for<0, RN, 1>{}([&](auto c_idx) {
                            constexpr int c = decltype(c_idx)::value;
                            buffer_store_int32<static_cast<unsigned>(c * 64)>(
                                acc[r][c][j], vaddr, cr, soff);
                        });
                    }
                });
            });
        }
        else
        {
            const int wave_s         = __builtin_amdgcn_readfirstlane(wave);
            const int wm_s           = wave_s / WN;
            const int wn_s           = wave_s % WN;
            const int mb_s           = __builtin_amdgcn_readfirstlane(mb);
            const int nb_s           = __builtin_amdgcn_readfirstlane(nb);
            const unsigned sc_bytes  = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 2u);
            const int m_wave_base    = mb_s + wm_s * RM * 16;
            const long long rem_rows = static_cast<long long>(d.m) - m_wave_base;
            if (rem_rows <= 0)
                return;
            const unsigned long long rem_bytes =
                static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
            const unsigned cr_bytes =
                rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
            const auto cr        = resource(static_cast<bf16_t*>(d.c) + static_cast<long long>(m_wave_base) * d.sc, cr_bytes);
            const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                   static_cast<unsigned>(nb_s + wn_s * RN * 16 + (lane % 16)) * 2u;
            if constexpr (StoreColumns == 1)
            {
                // In this pipeline N is a multiple of BN. Only the row tail is predicated.
                float column_scale[RN];
                static_for<0, RN, 1>{}([&](auto c) {
                    column_scale[c] = d.scale_b[nb_s + wn_s * RN * 16 + c * 16 + lane % 16];
                });

                static_for<0, RM * 4, 1>{}([&](auto row_fragment) {
                    constexpr int r = decltype(row_fragment)::value / 4;
                    constexpr int j = decltype(row_fragment)::value % 4;
                    constexpr int RowOffset = r * 16 + j * 4;
                    const int row = RowOffset + lane / 16;
                    if (row < rem_rows)
                    {
                        const float row_scale = d.scale_a[m_wave_base + row];
                        const unsigned soff = RowOffset * sc_bytes;
                        static_for<0, RN, 1>{}([&](auto c) {
                            const float value = static_cast<float>(acc[r][c][j]) *
                                                (row_scale * column_scale[c]);
                            buffer_store_short<decltype(c)::value * 32>(
                                bit_cast<uint16_t>(int8_nn_scale_bf16(value)), vaddr, cr, soff);
                        });
                    }
                });
            }
            else if constexpr (StoreColumns == 4)
            {
                // All operand reads finish before the first wave reuses the LDS allocation.
                auto* tile = reinterpret_cast<uint16_t*>(storage) + wave * 256;
                const int output_row = lane / 4;
                const int output_col = (lane % 4) * 4;
                float column_scale[RN];
                static_for<0, RN, 1>{}([&](auto c) {
                    column_scale[c] = d.scale_b[nb_s + wn_s * RN * 16 + c * 16 + lane % 16];
                });
                float row_scale[RM * 4];
                static_for<0, RM * 4, 1>{}([&](auto q) {
                    constexpr int FragmentRow = (decltype(q)::value / 4) * 16 +
                                                (decltype(q)::value % 4) * 4;
                    const int row = FragmentRow + lane / 16;
                    row_scale[q] = row < rem_rows ? d.scale_a[m_wave_base + row] : 0.0f;
                });

                static_for<0, RM * RN, 1>{}([&](auto tile_index) {
                    constexpr int r = decltype(tile_index)::value / RN;
                    constexpr int c = decltype(tile_index)::value % RN;
                    static_for<0, 4, 1>{}([&](auto j) {
                        const int row = lane / 16 + j * 4;
                        const float value = static_cast<float>(acc[r][c][decltype(j)::value]) *
                                            (row_scale[r * 4 + j] * column_scale[c]);
                        tile[row * 16 + lane % 16] =
                            bit_cast<uint16_t>(int8_nn_scale_bf16(value));
                    });
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    uint64_t packed;
                    __builtin_memcpy(&packed, tile + lane * 4, sizeof(packed));
                    const int row = r * 16 + output_row;
                    if (row < rem_rows)
                    {
                        const int n = nb_s + wn_s * RN * 16 + c * 16 + output_col;
                        const unsigned offset = static_cast<unsigned>(row) * sc_bytes +
                                                static_cast<unsigned>(n) * 2;
                        const V4 store_resource = cr;
                        asm volatile("buffer_store_dwordx2 %0, %1, %2, 0 offen"
                                     :
                                     : "v"(packed), "v"(offset), "s"(store_resource)
                                     : "memory");
                    }
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                });
            }
            else
            {
                float sb[RN];
                static_for<0, RN, 1>{}([&](auto c_idx) {
                    constexpr int c = decltype(c_idx)::value;
                    const int col = nb_s + wn_s * RN * 16 + c * 16 + (lane % 16);
                    sb[c] = (col < d.n) ? d.scale_b[col] : 0.0f;
                });
                static_for<0, RM, 1>{}([&](auto r_idx) {
                    constexpr int r = decltype(r_idx)::value;
                    static_for<0, 4, 1>{}([&](auto j_idx) {
                        constexpr int j = decltype(j_idx)::value;
                        const int cur_row = r * 16 + j * 4 + (lane / 16);
                        if (cur_row < rem_rows)
                        {
                            const float sa = d.scale_a[m_wave_base + cur_row];
                            const unsigned soff = __builtin_amdgcn_readfirstlane(
                                static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                            static_for<0, RN, 1>{}([&](auto c_idx) {
                                constexpr int c = decltype(c_idx)::value;
                                const int col = nb_s + wn_s * RN * 16 + c * 16 + (lane % 16);
                                uint16_t val = 0;
                                if (col < d.n)
                                {
                                    const float f = static_cast<float>(acc[r][c][j]) * (sa * sb[c]);
                                    val = bit_cast<uint16_t>(int8_nn_scale_bf16(f));
                                }
                                const uint16_t other = __shfl_down(val, 1, 64);
                                if ((lane & 1) == 0 && col < d.n)
                                {
                                    if (col + 1 < d.n)
                                    {
                                        const uint32_t packed =
                                            (static_cast<uint32_t>(other) << 16) | static_cast<uint32_t>(val);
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
                });
            }
        }
    }
};

// Separate entry type keeps the original DecodeMatrix64 kernel symbol intact.
template <int BM, int BN, int WM, int WN, int Band, int StoreColumns>
struct Int8NNDecodeRowColTilePipeline : Int8NNDecodeMatrix64Pipeline<BM, BN, WM, WN, Band>
{
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        Int8NNDecodeMatrix64Pipeline<BM, BN, WM, WN, Band>::template operator()<StoreColumns>(args);
    }
};

// Single-Kernel Zero-Barrier Wave-Private Direct-to-LDS B + Direct-VGPR A + Intra-WG LSU
template <int BM, int BN, int WN, int LSU, int Band = 1, bool SlcB = false>
struct Int8NNWavePrivateLsuPipeline
{
    static constexpr int Waves         = WN * LSU;
    static constexpr int Threads       = Waves * 64;
    static constexpr int RM            = BM / 16;
    static constexpr int RN            = BN / (WN * 16);
    static constexpr int WaveSlotBytes = (RN == 4) ? 2048 : 1024;
    static constexpr int MainLdsBytes  = Waves * 4 * WaveSlotBytes;
    static constexpr int RedLdsBytes   = (LSU > 1) ? (LSU * BM * BN * 4) : 0;
    static constexpr int LdsBytes      = MainLdsBytes > RedLdsBytes ? MainLdsBytes : RedLdsBytes;
    static constexpr int LoadsPerIter  = (RN == 4 ? 2 : 1) + RM;
    static_assert((BM == 16 || BM == 32) && (RN == 2 || RN == 4) &&
                  (LSU == 1 || LSU == 2 || LSU == 4 || LSU == 8));
    static_assert(LdsBytes <= 65536);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;

    CK_TILE_DEVICE static V4 resource(const void* p, unsigned bytes)
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        return V4{static_cast<int>(address),
                  static_cast<int>(address >> 32),
                  static_cast<int>(bytes),
                  0x00020000};
    }
    template <bool Slc = false>
    CK_TILE_DEVICE static void
    direct_load_scalar(V4 r, unsigned vaddr, unsigned soffset, unsigned base)
    {
        if constexpr (Slc)
        {
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds"
                         :
                         : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                         : "memory");
        }
        else
        {
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                         :
                         : "v"(vaddr), "s"(r), "s"(soffset), "s"(base)
                         : "memory");
        }
    }
    CK_TILE_DEVICE static void load_a_vgpr(V2& dst, V4 r, unsigned vaddr, unsigned soffset)
    {
        asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen"
                     : "=v"(dst)
                     : "v"(vaddr), "s"(r), "s"(soffset)
                     : "memory");
    }
    template <unsigned ImmOffset>
    CK_TILE_DEVICE static void buffer_store_int32(int val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (ImmOffset == 0)
        {
            asm volatile("buffer_store_dword %0, %1, %2, %3 offen"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                         : "memory");
        }
        else
        {
            asm volatile("buffer_store_dword %0, %1, %2, %3 offen offset:%4"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                         : "memory");
        }
    }
    CK_TILE_DEVICE static void buffer_store_dwordx4(V4 val, unsigned vaddr, V4 r, unsigned soffset)
    {
        asm volatile("buffer_store_dwordx4 %0, %1, %2, %3 offen"
                     :
                     : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                     : "memory");
    }
    template <unsigned ImmOffset = 0>
    CK_TILE_DEVICE static void buffer_store_short(uint16_t val, unsigned vaddr, V4 r, unsigned soffset)
    {
        if constexpr (ImmOffset == 0)
        {
            asm volatile("buffer_store_short %0, %1, %2, %3 offen"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset)
                         : "memory");
        }
        else
        {
            asm volatile("buffer_store_short %0, %1, %2, %3 offen offset:%4"
                         :
                         : "v"(val), "v"(vaddr), "s"(r), "s"(soffset), "n"(ImmOffset)
                         : "memory");
        }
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
        __shared__ __align__(16) unsigned char storage[LdsBytes];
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

        auto issue_global = [&](int it, int slot, bool check_k_tail) {
            const int st          = lk + it * LSU;
            const unsigned a_soff = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(st * 32));
            const unsigned b_soff =
                __builtin_amdgcn_readfirstlane(static_cast<unsigned>(st) * b_step32);
            const unsigned s_lds = wave_lds_base + static_cast<unsigned>(slot * WaveSlotBytes);
            direct_load_scalar<SlcB>(br, b_vaddr0, b_soff, s_lds);
            if constexpr (RN > 2)
                direct_load_scalar<SlcB>(br, b_vaddr1, b_soff, s_lds + 1024u);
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
        };

        V4 q0, q1;
        auto consume_slot = [&](auto slot_c) {
            constexpr int S = decltype(slot_c)::value;
            do_issue_lds_read<S, RN>(q0, q1, b_read_addr0, b_read_addr1);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            do_compute_slot<RN, RM>(acc, a_pipe[S], q0, q1);
        };

        if (my_iters >= 4)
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
                    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(3 * LoadsPerIter) : "memory");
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
                        issue_global(it + 3, (p + 3) % 4, it + 3 == my_iters - 1);
                    __builtin_amdgcn_sched_barrier(0);
                    const int rem_flight = (my_iters - 1) - it;
                    if (rem_flight >= 3)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(3 * LoadsPerIter) : "memory");
                    else if (rem_flight == 2)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(2 * LoadsPerIter) : "memory");
                    else if (rem_flight == 1)
                        asm volatile("s_waitcnt vmcnt(%0)" ::"n"(1 * LoadsPerIter) : "memory");
                    else
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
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



        if constexpr (LSU == 1)
        {
            if (d.scale_mode == 0)
            {
                const unsigned sc_bytes =
                    __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 4u);
                const long long rem_rows = static_cast<long long>(d.m) - mb;
                if (rem_rows <= 0)
                    return;
                const unsigned long long rem_bytes =
                    static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
                const unsigned cr_bytes =
                    rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
                const auto cr        = resource(static_cast<int*>(d.c) + static_cast<long long>(mb) * d.sc, cr_bytes);
                const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                                       static_cast<unsigned>(nb_wave + (lane % 16)) * 4u;
                static_for<0, RM, 1>{}([&](auto r_idx) {
                    constexpr int r = decltype(r_idx)::value;
                    static_for<0, 4, 1>{}([&](auto j_idx) {
                        constexpr int j = decltype(j_idx)::value;
                        if (r * 16 + j * 4 < rem_rows)
                        {
                            const unsigned soff = __builtin_amdgcn_readfirstlane(
                                static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                            static_for<0, RN, 1>{}([&](auto c_idx) {
                                constexpr int c = decltype(c_idx)::value;
                                if (nb_wave + c * 16 < d.n)
                                {
                                    buffer_store_int32<static_cast<unsigned>(c * 64)>(
                                        acc[r][c][j], vaddr, cr, soff);
                                }
                            });
                        }
                    });
                });
            }
            else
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
                const auto cr        = resource(static_cast<bf16_t*>(d.c) + static_cast<long long>(mb) * d.sc, cr_bytes);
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
                                    val = bit_cast<uint16_t>(int8_nn_scale_bf16(f));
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
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
            auto* red_lds          = reinterpret_cast<int*>(storage);
            const int slice_base   = lk * (BM * BN);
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
                            red_lds[slice_base + m_local * BN + n_local_base + c * 16] =
                                acc[r][c][j];
                        }
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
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

            if (d.scale_mode == 0)
            {
                const unsigned sc_bytes =
                    __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 4u);
                const unsigned long long rem_bytes =
                    static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
                const unsigned cr_bytes =
                    rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
                const auto cr         = resource(static_cast<int*>(d.c) + static_cast<long long>(mb) * d.sc, cr_bytes);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
#pragma unroll
                for (int p = 0; p < TotalPasses; ++p)
                {
                    const int row_local = p * RowsPerPass + row_base;
                    if (row_local < valid_rows)
                    {
                        const int idx = row_local * BN + col_local;
                        V4 sum        = *reinterpret_cast<const V4*>(&red_lds[idx]);
#pragma unroll
                        for (int s = 1; s < LSU; ++s)
                        {
                            const V4 term = *reinterpret_cast<const V4*>(&red_lds[s * (BM * BN) + idx]);
                            sum[0] += term[0];
                            sum[1] += term[1];
                            sum[2] += term[2];
                            sum[3] += term[3];
                        }
                        const unsigned vaddr = static_cast<unsigned>(row_local) * sc_bytes +
                                               static_cast<unsigned>(nb + col_local) * 4u;
                        if (nb + col_local + 4 <= d.n)
                        {
                            buffer_store_dwordx4(sum, vaddr, cr, 0);
                        }
                        else
                        {
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                if (nb + col_local + c < d.n)
                                    buffer_store_int32<0>(
                                        sum[c], vaddr + static_cast<unsigned>(c * 4), cr, 0);
                            }
                        }
                    }
                }
#pragma clang diagnostic pop
            }
            else
            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
#pragma unroll
                for (int p = 0; p < TotalPasses; ++p)
                {
                    const int row_local = p * RowsPerPass + row_base;
                    if (row_local < valid_rows)
                    {
                        const int idx = row_local * BN + col_local;
                        V4 sum        = *reinterpret_cast<const V4*>(&red_lds[idx]);
#pragma unroll
                        for (int s = 1; s < LSU; ++s)
                        {
                            const V4 term = *reinterpret_cast<const V4*>(&red_lds[s * (BM * BN) + idx]);
                            sum[0] += term[0];
                            sum[1] += term[1];
                            sum[2] += term[2];
                            sum[3] += term[3];
                        }
                        const float sa = d.scale_a[mb + row_local];
                        auto* out_row = static_cast<bf16_t*>(d.c) +
                                        static_cast<long long>(mb + row_local) * d.sc;
                        const int n = nb + col_local;
                        if (n + 3 < d.n)
                        {
                            using F4 = ext_vector_t<float, 4>;
                            F4 sb;
                            __builtin_memcpy(&sb, d.scale_b + n, sizeof(sb));
                            uint64_t packed = 0;
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                const float f = static_cast<float>(sum[c]) * (sa * sb[c]);
                                const uint16_t value = bit_cast<uint16_t>(int8_nn_scale_bf16(f));
                                packed |= static_cast<uint64_t>(value) << (c * 16);
                            }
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
                                    out_row[n + c] = int8_nn_scale_bf16(f);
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
          int LongKPolicy   = 0,
          int ScalePolicy   = 1>
inline float launch_int8_nn_matrix(const std::vector<Int8NNDecodeArgs>& args,
                                   const stream_config& s)
{
    static_assert(ScalePolicy == 1 || ScalePolicy == 2);
    static_assert(ScalePolicy != 2 ||
                  (EpiTiles == 2 && EpiSwizzle == 0 &&
                   (LongKPolicy == 4 || LongKPolicy == 5 || LongKPolicy == 6)));
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < (Pad ? 16 : 32) || d.k % (Pad ? 16 : 32) || d.n % (Pad ? 16 : BN) ||
            d.sa != d.k || d.sb != d.n || reinterpret_cast<uintptr_t>(d.a) % 16 ||
            reinterpret_cast<uintptr_t>(d.b) % 16)
            return -1;
    if constexpr (LongKPolicy >= 10)
    {
        if (args[0].m % BM || args[0].k < 256)
            return launch_int8_nn_mmac(args, s);
    }
    else if constexpr (V7Schedule)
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
                                         LongKPolicy,
                                         ScalePolicy>(args, s);
    }
    // Specialize only the three no-spill large-tile schedules used by scale.
    // Other configurations keep one shared instance and their existing mapping.
    if constexpr (LongKPolicy == 4 || LongKPolicy == 5 || LongKPolicy == 6)
    {
        bool uniform_scale = args[0].scale_mode == 1;
        for (const auto& d : args)
            uniform_scale = uniform_scale && d.scale_mode == 1;
        if (uniform_scale)
        {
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
                                                            LongKPolicy,
                                                            ScalePolicy>>(args, s);
        }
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

template <int BM, int BN, int WM, int WN, int Band = 1, int StoreColumns = 0>
inline float launch_int8_nn_decode_matrix64(const std::vector<Int8NNDecodeArgs>& args,
                                            const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < 512 || d.k % 64 != 0 || d.n % BN != 0 || d.sa != d.k || d.sb != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 16 || reinterpret_cast<uintptr_t>(d.b) % 16)
            return launch_int8_nn_mmac(args, s);
    if constexpr (StoreColumns == 4)
        for (const auto& d : args)
            if (d.scale_mode != 1 || d.sc % 4 || reinterpret_cast<uintptr_t>(d.c) % 8)
                return launch_int8_nn_decode_matrix64<BM, BN, WM, WN, Band>(args, s);

    using Pipeline = std::conditional_t<
        StoreColumns == 0,
        Int8NNDecodeMatrix64Pipeline<BM, BN, WM, WN, Band>,
        Int8NNDecodeRowColTilePipeline<BM, BN, WM, WN, Band, StoreColumns>>;
    return launch_int8_nn_grid<BM, BN, WM * WN * 64, Pipeline>(args, s);
}

template <int BM, int BN, int WN, int LSU, int Band = 1, bool SlcB = false>
inline float launch_int8_nn_wave_private_lsu(const std::vector<Int8NNDecodeArgs>& args,
                                             const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < 64 || d.k % 16 != 0 || d.n % 16 != 0 || d.sa != d.k || d.sb != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 8 || reinterpret_cast<uintptr_t>(d.b) % 16)
            return launch_int8_nn_mmac(args, s);
    return launch_int8_nn_grid<
        BM,
        BN,
        WN * LSU * 64,
        Int8NNWavePrivateLsuPipeline<BM, BN, WN, LSU, Band, SlcB>>(args, s);
}


} // namespace ck_tile
