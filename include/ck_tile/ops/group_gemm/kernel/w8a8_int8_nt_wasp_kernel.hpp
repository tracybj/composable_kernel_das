// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nt_epilogue.hpp"

namespace ck_tile {

// -----------------------------------------------------------------------------
// Unified Scaled WASP Kernel (BF16 / FP16)
// -----------------------------------------------------------------------------
template <class E>
struct Int8NtHasSmemEpi : std::false_type
{
};

template <class P, bool BF, bool PB>
struct Int8NtHasSmemEpi<GroupedInt8NtPairedStoreEpilogue<P, BF, PB>> : std::true_type
{
};

template <class P, class = void>
struct Int8NtTransposedSnake : std::false_type
{
};

template <class P>
struct Int8NtTransposedSnake<P, std::void_t<decltype(P::TransposedSnake)>>
    : std::bool_constant<P::TransposedSnake>
{
};

template <class P, class = void>
struct Int8NtDisableSnake : std::false_type
{
};

template <class P>
struct Int8NtDisableSnake<P, std::void_t<decltype(P::DisableSnake)>>
    : std::bool_constant<P::DisableSnake>
{
};

template <class P, bool BFloat = false, class Epilogue = GroupedInt8NtScaledWaspEpilogue<P, BFloat>>
struct GroupedInt8NtWaspKernel
{
    // The prefetched E4M3 epilogue is probed only for complete panels
    // and K128 stages. Retain the generic fallback for invalid arguments.
    static constexpr bool kFullPanels =
        std::is_same_v<Epilogue, GroupedFp8NtPrefetchedEpilogue<P>>;
    static constexpr bool kAllowK16 =
        !kFullPanels && P::Transpose && P::Pipeline::MasksInactiveN && (P::Pipeline::BAddressMode != 0);

    template <bool AllowTransposedMTail = false>
    CK_TILE_DEVICE static bool is_native(const UniversalGemmKernelArgs<>& a, index_t nb)
    {
        constexpr index_t m_align =
            (AllowTransposedMTail && P::Transpose && P::Pipeline::MasksInactiveN) ? 16 : P::BM;
        constexpr index_t n_align = (P::BN == 384 || P::Pipeline::MasksInactiveN) ? 32 : P::BN;
        return a.M % m_align == 0 && a.N % n_align == 0 &&
               (kAllowK16 ? (a.K % 16 == 0) : (a.K % 128 == 0)) && a.stride_Bs[0] > 0 &&
               (P::Pipeline::BAddressMode != 0 || a.stride_Bs[0] < 16384) &&
               static_cast<long long>(min(index_t(P::BM), a.M)) * a.stride_As[0] <= 0x7fffffffLL &&
               static_cast<long long>(a.N - nb) * a.stride_Bs[0] <= 0x7fffffffLL;
    }

    template <class StoreFn>
    CK_TILE_DEVICE static void
    scalar_fallback(const UniversalGemmKernelArgs<>& a, index_t mb, index_t nb, StoreFn&& store_fn)
    {
        const index_t vm = min(index_t(P::BM), a.M - mb), vn = min(index_t(P::BN), a.N - nb);
        for(index_t t = get_thread_id(); t < vm * vn; t += P::Threads)
        {
            const index_t row = mb + t / vn, col = nb + t % vn;
            using InDataType = typename P::ADataType;
            using AccScalar  = typename P::AccDataType;
            AccScalar sum    = 0;
            const auto* ap   = static_cast<const InDataType*>(a.as_ptr[0]) +
                             static_cast<long long>(row) * a.stride_As[0];
            const auto* bp   = static_cast<const InDataType*>(a.bs_ptr[0]);
            for(index_t k = 0; k < a.K; ++k)
            {
                const long long bo = static_cast<long long>(col) * a.stride_Bs[0] + k;
                if constexpr(std::is_same_v<InDataType, int8_t> ||
                             std::is_same_v<InDataType, signed char>)
                    sum += static_cast<AccScalar>(ap[k]) * static_cast<AccScalar>(bp[bo]);
                else
                    sum += type_convert<AccScalar>(ap[k]) * type_convert<AccScalar>(bp[bo]);
            }
            store_fn(row, col, sum);
        }
    }

    template <bool AllowTransposedMTail, class FallbackFn, class EpiFn, class PrepareFn = std::nullptr_t>
    CK_TILE_DEVICE static void
    run_tile(const GemmTransKernelArg* args,
             FallbackFn&& fallback_fn,
             EpiFn&& epi_fn,
             PrepareFn prepare = nullptr)
    {
        const auto o = args[blockIdx.z].group_karg;
        if(o.M <= 0 || o.N <= 0 || o.K <= 0)
            return;
        const UniversalGemmKernelArgs<> a{P::Transpose ? o.bs_ptr : o.as_ptr,
                                          P::Transpose ? o.as_ptr : o.bs_ptr,
                                          o.ds_ptr,
                                          o.e_ptr,
                                          P::Transpose ? o.N : o.M,
                                          P::Transpose ? o.M : o.N,
                                          o.K,
                                          P::Transpose ? o.stride_Bs : o.stride_As,
                                          P::Transpose ? o.stride_As : o.stride_Bs,
                                          o.stride_Ds,
                                          o.stride_E,
                                          o.k_batch};
        const index_t mt = (a.M + P::BM - 1) / P::BM, nt = (a.N + P::BN - 1) / P::BN;
        if(blockIdx.x >= mt * nt)
            return;
        const index_t cluster = blockIdx.x / (P::MGroup * nt);
        const index_t inner   = blockIdx.x % (P::MGroup * nt);
        index_t local_m;
        index_t local_n;
        if((mt % P::MGroup) == 0 || cluster < mt / P::MGroup)
        {
            // Full clusters use compile-time divisors. Only the last partial
            // cluster requires division by its runtime row count.
            local_m = inner % P::MGroup;
            local_n = inner / P::MGroup;
        }
        else
        {
            const index_t rows = mt % P::MGroup;
            local_m            = inner % rows;
            local_n            = inner / rows;
        }
        if constexpr(P::Pipeline::MasksInactiveN && !Int8NtDisableSnake<P>::value &&
                     (!P::Transpose || Int8NtTransposedSnake<P>::value))
        {
            if(cluster & 1)
                local_n = nt - 1 - local_n;
        }
        const index_t mb = (cluster * P::MGroup + local_m) * P::BM;
        const index_t nb = local_n * P::BN;
        if(mb >= a.M || nb >= a.N)
            return;
        using InDataType = typename P::ADataType;
        __shared__ __align__(16) InDataType smem[P::Pipeline::kWaspLdsBytes];
        if(!is_native<AllowTransposedMTail>(a, nb))
        {
            fallback_fn(o, a, mb, nb, smem);
            return;
        }
        typename P::Pipeline::AccTile acc;
        const auto* ap =
            static_cast<const InDataType*>(a.as_ptr[0]) + static_cast<long long>(mb) * a.stride_As[0];
        const auto* bp = static_cast<const InDataType*>(a.bs_ptr[0]) +
                         static_cast<long long>(nb) * a.stride_Bs[0];
        constexpr bool has_m_tail = !kFullPanels && P::Transpose && P::Pipeline::MasksInactiveN;
        const index_t m_valid     = has_m_tail ? min(index_t(P::BM), a.M - mb) : P::BM;
        const index_t num_k_loops = kAllowK16 ? (a.K + 127) / 128 : (a.K / 128);
        const uint32_t k_rem      = kAllowK16 ? static_cast<uint32_t>(a.K & 127) : 0u;
        if constexpr(!std::is_same_v<PrepareFn, std::nullptr_t>)
            prepare(o, mb, nb);
        typename P::Pipeline{}.run_raw_into(
            ap, a.stride_As[0], m_valid, bp, a.stride_Bs[0], a.N, nb, num_k_loops, acc, smem, k_rem);
        if constexpr(P::Pipeline::MasksInactiveN &&
                     !(Int8NtLdsEpiTrait<P>::value && Int8NtHasSmemEpi<Epilogue>::value))
        {
            const index_t wave = get_warp_id();
            if(wave < P::ProducerWaves || nb + (wave - P::ProducerWaves) * 32 >= a.N)
                return;
        }
        epi_fn(o, a, mb, nb, acc, smem);
    }

    // Fused Scaled (BF16 / FP16) entry point
    CK_TILE_DEVICE void operator()(const GemmTransKernelArg* args,
                                   const Int8NtScaleArgs* scales) const
    {
        using InDataType = typename P::ADataType;
        using AccScalar  = typename P::AccDataType;
        Epilogue epilogue;
        run_tile<!kFullPanels>(
            args,
            [scales](const auto& o, const auto& a, index_t mb, index_t nb, InDataType*) {
                scalar_fallback(a, mb, nb, [&](index_t row, index_t col, AccScalar sum) {
                    Int8NtDequantStore<BFloat>{scales[blockIdx.z]}.one(
                        o, P::Transpose ? col : row, P::Transpose ? row : col, sum);
                });
            },
            [&](const auto& o, const auto&, index_t mb, index_t nb, const auto& acc, InDataType* smem) {
                if constexpr(Int8NtLdsEpiTrait<P>::value && Int8NtHasSmemEpi<Epilogue>::value)
                    epilogue(o, mb, nb, acc, scales[blockIdx.z], smem);
                else
                    epilogue(o, mb, nb, acc, scales[blockIdx.z]);
            },
            [&](const auto& o, index_t mb, index_t nb) {
                if constexpr(kFullPanels)
                    epilogue.prefetch(o, mb, nb, scales[blockIdx.z]);
            });
    }
};

template <class P, bool BFloat, class Epilogue = GroupedInt8NtScaledWaspEpilogue<P, BFloat>>
using GroupedInt8NtScaledWaspKernel = GroupedInt8NtWaspKernel<P, BFloat, Epilogue>;

// Each wave fetches 16 or 32 columns of B directly into registers. All waves
// cooperate on A and rotate through the LDS buffers. B's cache swizzle
// uses the largest power-of-two divisor of the physical byte stride.
template <int Rows, int Cols, int Depth, bool DeferA, bool Stream,
          int ColsPerWave = 16, int ReadBatch = Rows / 16, int Stages = 2,
          int FixedPanels = 0, bool MaskK = false, bool MaskN = false>
struct GroupedFp8NtMixedKernel
{
    static_assert(Rows == 32 || Rows == 64 || Rows == 128);
    static_assert(ColsPerWave == 16 || ColsPerWave == 32);
    static_assert(Depth == 256 || Depth == 512);
    static constexpr int BM = Rows, BN = Cols, BK = Depth, Waves = BN / ColsPerWave;
    using Problem = GroupedInt8NtTileProblem<BM, BN, BK, 1, Waves, false, false, false,
                                             false, 1, true, 0, fp8_t>;
    using Pipeline = GroupedInt8NtTilePipeline<Problem>;
    using Operand  = typename Pipeline::OperandPair;
    using Mmac     = typename Problem::Mmac;
    using Acc      = typename Mmac::CVecType;
    static constexpr bool DeferB = !DeferA;
    static constexpr bool LoadScaleEarly = Stream || BM >= 64 || MaskN;
    static constexpr int NR        = Problem::NR;
    static constexpr int MR        = Problem::MR;
    static constexpr int LoadBytes = Problem::Threads * Problem::InputVectorBytes;
    static constexpr int ABytes    = BM * BK;
    static constexpr int ALoads    = ABytes / LoadBytes;
    static constexpr int BLoads    = BK / 64;
    static_assert(ABytes % LoadBytes == 0 && Stages * ABytes <= 65536);
    static_assert(Stages == 2 || (Stages == 3 && DeferA));
    static_assert(!(MaskK || MaskN) || (Stages == 2 && FixedPanels > 0));
    static_assert(FixedPanels == 0 || (DeferA && FixedPanels >= Stages));
    static constexpr int Pending = (Stages - 2) * (ALoads + NR * BLoads) +
                                   (DeferA ? NR * BLoads : ALoads);
    static_assert(Pending <= 15);
    static constexpr int Groups    = MR / ReadBatch;
    static constexpr int Steps     = BLoads * Groups;
    static_assert(MR % ReadBatch == 0 && ALoads + NR * BLoads <= 15);
    static_assert(NR * 16 == ColsPerWave && Waves * ColsPerWave == BN);

    static constexpr bool supports(int m, int n, int k)
    {
        if(m != BM || n < 256 || n > 8192)
            return false;
        if constexpr(FixedPanels != 0)
        {
            if(n % (MaskN ? 16 : BN) != 0)
                return false;
            if constexpr(MaskK)
                return k % 16 == 0 && k > BK * (FixedPanels - 1) && k <= BK * FixedPanels;
            return k == BK * FixedPanels;
        }
        return n % BN == 0 && k >= 512 && k <= 8192 && k % BK == 0;
    }

    CK_TILE_DEVICE void operator()(const GemmTransKernelArg* args,
                                   const Int8NtScaleArgs* scales) const
    {
        __shared__ __align__(16) fp8_t lds[Stages * ABytes];
        const auto a        = args[blockIdx.z].group_karg;
        const auto scale    = scales[blockIdx.z];
        const uint32_t tid  = get_thread_id();
        const uint32_t wave = tid / 64, lane = tid % 64;
        const uint32_t n = a.N, k = a.K, nb = blockIdx.x * BN + wave * ColsPerWave;
        const auto ar = Pipeline::make_rsrc(a.as_ptr[0], BM * k);
        const auto br = grouped_int8_nt_wasp_core_detail::wasp_make_buffer_rsrc(
            a.bs_ptr[0], k & (~k + 1u), n * k);
        const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
        const uint32_t dst  = __builtin_amdgcn_readfirstlane(base + wave * 1024);
        const uint32_t boff = (nb + lane % 16) * k + lane / 16 * 16;
        Acc acc[MR][NR]{};
        Operand b[Stages][BLoads][NR];
        // An out-of-bounds vector load supplies zeros. Mask K explicitly
        // since an unmasked vector would otherwise enter the next row.
        constexpr uint32_t oob = 0x80000000u;
        auto load_a = [&](uint32_t kb, int slot) {
#pragma unroll
            for(int i = 0; i < ALoads; ++i)
            {
                const uint32_t row = (tid * 16 + i * LoadBytes) / BK;
                const uint32_t vec = ((tid % (BK / 16)) ^ (row & 7)) * 16;
                Pipeline::template direct_load_lds<false>(
                    ar, MaskK && kb + vec >= k ? oob : row * k + vec, kb,
                    dst + i * LoadBytes + slot * ABytes);
            }
        };
        auto load_b = [&](uint32_t kb, int slot) {
#pragma unroll
            for(int s = 0; s < BLoads; ++s)
#pragma unroll
                for(int j = 0; j < NR; ++j)
                    b[slot][s][j].pair = Pipeline::template buffer_load_b128<Stream>(
                        br, MaskK && kb + 64 * s + (lane / 16) * 16 >= k
                                ? oob
                                : boff + j * 16 * k,
                        kb + 64 * s);
        };

        // On the last few panels of a three-stage loop, finish the
        // outstanding loads before deciding whether to refill a slot.
        auto run = [&](auto index, auto drain, uint32_t kb) {
            constexpr int slot   = decltype(index)::value;
            constexpr int refill = (slot + Stages - 1) % Stages;
            constexpr int left   = decltype(drain)::value;
            constexpr bool tail  = left != 0;
            constexpr int next   = tail ? (left - 1) * (ALoads + NR * BLoads) : Pending;
            const uint32_t future = kb + (Stages - 1) * BK;
            const bool more = !tail || (FixedPanels == 0 && Stages == 3 && future < k);
            if(more)
            {
                if constexpr(!DeferA)
                    load_a(future, refill);
                if constexpr(!DeferB)
                    load_b(future, refill);
            }
            // Wait only for the current slot. The following barrier makes
            // its complete A panel visible to every wave.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(%0)" : : "n"(next) : "memory");
#pragma unroll
            for(int s = 0; s < BLoads; ++s)
#pragma unroll
                for(int j = 0; j < NR; ++j)
                    asm volatile("" : "+v"(b[slot][s][j].pair) : : "memory");
            asm volatile("s_barrier" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            // With a deferred A load the barrier above also protects
            // reuse of the previous slot, eliminating the second barrier.
            if(more)
            {
                if constexpr(DeferA)
                    load_a(future, refill);
                if constexpr(DeferB)
                    load_b(future, refill);
            }

            // Stagger the reads within a K64 fragment. For M128 this
            // limits live A operands while reusing B for both row groups.
            Operand av[2][ReadBatch];
            auto read_a = [&](int step) {
                const uint32_t vec = (step / Groups * 4 + lane / 16) ^ (lane & 7);
#pragma unroll
                for(int i = 0; i < ReadBatch; ++i)
                {
                    const uint32_t row  = lane % 16 + 16 * ((step % Groups) * ReadBatch + i);
                    const uint32_t addr = base + ABytes * slot + row * BK + vec * 16;
                    asm volatile("ds_read_b128 %0, %1" : "=v"(av[step % 2][i].pair)
                                                         : "v"(addr) : "memory");
                }
            };
            read_a(0);
            static_for<0, Steps, 1>{}([&](auto step) {
                constexpr int s     = decltype(step)::value;
                constexpr int first = (s % Groups) * ReadBatch;
                if constexpr(s + 1 < Steps)
                    read_a(s + 1);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(%0)" : : "n"(s + 1 < Steps ? ReadBatch : 0)
                             : "memory");
#pragma unroll
                for(int i = 0; i < ReadBatch; ++i)
                    asm volatile("" : "+v"(av[s % 2][i].pair) : : "memory");
                if constexpr(s + 1 == Steps && !tail && !DeferA)
                    asm volatile("s_barrier" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for(int sub = 0; sub < 2; ++sub)
#pragma unroll
                    for(int i = 0; i < ReadBatch; ++i)
#pragma unroll
                        for(int j = 0; j < NR; ++j)
                            Mmac{}(acc[first + i][j],
                                   b[slot][s / Groups][j].frag[sub],
                                   av[s % 2][i].frag[sub]);
                __builtin_amdgcn_sched_barrier(0);
            });
        };

        constexpr int token_blocks = (BM + 63) / 64;
        float token[token_blocks], column[NR];
        if constexpr(LoadScaleEarly)
        {
#pragma unroll
            for(int i = 0; i < token_blocks; ++i)
            {
                const auto r = static_cast<long long>(i * 64 + lane % BM);
                token[i] = scale.a ? scale.a[r * scale.a_stride] : 1.0f;
            }
#pragma unroll
            for(int j = 0; j < NR; ++j)
            {
                const auto c = static_cast<long long>(nb + lane % 16 + j * 16);
                column[j] = scale.b && (!MaskN || c < n)
                                ? scale.b[c * scale.b_stride]
                                : 1.0f;
            }
        }
        load_a(0, 0);
        load_b(0, 0);
        if constexpr(Stages == 3)
        {
            load_a(BK, 1);
            load_b(BK, 1);
        }
        if constexpr(FixedPanels != 0)
        {
            // A known trip count lets the last iterations retire just
            // the active panel while the remaining loads finish.
            static_for<0, FixedPanels, 1>{}([&](auto step) {
                constexpr int i    = decltype(step)::value;
                constexpr int left = FixedPanels - i;
                run(number<i % Stages>{}, number<(left < Stages ? left : 0)>{}, i * BK);
            });
        }
        else if constexpr(Stages == 3)
        {
            // Keep two complete panels in flight. Each wave can issue
            // its next private B reads before the A publication barrier.
            uint32_t kb = 0;
            for(; kb + 5 * BK <= k; kb += 3 * BK)
            {
                run(number<0>{}, number<0>{}, kb);
                run(number<1>{}, number<0>{}, kb + BK);
                run(number<2>{}, number<0>{}, kb + 2 * BK);
            }
            static_for<0, 4, 1>{}([&](auto step) {
                constexpr int i = decltype(step)::value;
                if(kb + i * BK < k)
                    run(number<i % 3>{}, number<1>{}, kb + i * BK);
            });
        }
        else
        {
            for(uint32_t kb = 0; kb + 2 * BK < k; kb += 2 * BK)
            {
                run(number<0>{}, number<0>{}, kb);
                run(number<1>{}, number<0>{}, kb + BK);
            }
            if(k % (2 * BK))
                run(number<0>{}, number<1>{}, k - BK);
            else
            {
                run(number<0>{}, number<0>{}, k - 2 * BK);
                run(number<1>{}, number<1>{}, k - BK);
            }
        }
        const auto cr = Pipeline::make_rsrc(a.e_ptr, BM * n * sizeof(uint16_t));
#pragma unroll
        for(int i = 0; i < MR; ++i)
#pragma unroll
            for(int z = 0; z < 4; ++z)
            {
                const uint32_t row = i * 16 + lane / 16 + 4 * z;
                float sa;
                if constexpr(LoadScaleEarly)
                    sa = bit_cast<float>(__builtin_amdgcn_ds_bpermute(
                        (row % 64) * 4, bit_cast<int>(token[i / 4])));
#pragma unroll
                for(int j = 0; j < NR; ++j)
                {
                    const uint32_t col = nb + lane % 16 + j * 16;
                    if(MaskN && col >= n)
                        continue;
                    if constexpr(LoadScaleEarly)
                    {
                        const uint32_t bits =
                            Int8NtDequantConvert<true>::run(acc[i][j][z], sa * column[j]);
                        const uint32_t off = row * n + col;
                        if constexpr(Stream)
                            asm volatile("buffer_store_short %0, %1, %2, 0 offen slc"
                                         :
                                         : "v"(bits), "v"(off * 2), "s"(cr)
                                         : "memory");
                        else
                            static_cast<uint16_t*>(a.e_ptr)[off] = static_cast<uint16_t>(bits);
                    }
                    else
                        Int8NtDequantStore<true>{scale}.one(a, row, col, acc[i][j][z]);
                }
            }
    }
};

} // namespace ck_tile
