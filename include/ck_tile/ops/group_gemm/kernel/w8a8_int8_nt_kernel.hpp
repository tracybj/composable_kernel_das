// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_pipeline.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nt_epilogue.hpp"

namespace ck_tile {

template <class P, class Epilogue>
struct GroupedInt8NtTileKernel
{
    template <class EpiFn>
    CK_TILE_DEVICE static void run_tile(const GemmTransKernelArg* args, EpiFn&& epi_fn)
    {
        const index_t tid = get_thread_id();
        __builtin_assume(tid < P::Threads);
        using ArgStorage = std::
            conditional_t<P::CopyArg, UniversalGemmKernelArgs<>, const UniversalGemmKernelArgs<>&>;
        const ArgStorage a = args[blockIdx.z].group_karg;
        index_t mb, nb;
        if constexpr(P::MGroup > 0)
        {
            if(a.M <= 0 || a.N <= 0 || a.K <= 0)
                return;
            const index_t nt      = (a.N + P::BN - 1) / P::BN;
            const index_t linear  = blockIdx.x;
            const index_t cluster = linear / (P::MGroup * nt);
            const index_t inner   = linear % (P::MGroup * nt);
            mb                    = (cluster * P::MGroup + inner % P::MGroup) * P::BM;
            nb                    = (inner / P::MGroup) * P::BN;
            if(mb >= a.M || nb >= a.N)
                return;
        }
        else
        {
            mb = (P::MFirst ? blockIdx.x : blockIdx.y) * P::BM;
            nb = (P::MFirst ? blockIdx.y : blockIdx.x) * P::BN;
        }
        if constexpr(!P::Aligned)
            if(a.M <= 0 || a.N <= 0 || a.K <= 0 || mb >= a.M || nb >= a.N)
                return;
        using Policy = GroupedInt8NtTilePolicy<P>;
        using InDataType = typename P::ADataType;
        __shared__ __align__(16) InDataType smem[Policy::SmemBytes];
        typename P::Mmac::CVecType c[P::MR][P::NR]{};
        GroupedInt8NtTilePipeline<P>{}(a, mb, nb, smem, c);
        epi_fn(a, mb, nb, smem, c);
    }

    // Fused Scaled (BF16 / FP16) entry point
    CK_TILE_DEVICE void operator()(const GemmTransKernelArg* args,
                                   const Int8NtScaleArgs* scales) const
    {
        using InDataType = typename P::ADataType;
        run_tile(
            args, [scales](const auto& a, index_t mb, index_t nb, InDataType* smem, const auto& c) {
                Epilogue{}(a, mb, nb, smem, c, scales[blockIdx.z]);
            });
    }
};

template <class P, bool BFloat>
using GroupedInt8NtScaledTileKernel =
    GroupedInt8NtTileKernel<P, GroupedInt8NtScaledTileEpilogue<P, BFloat>>;

// Compute B*A^T in registers to write adjacent BF16 columns from consecutive
// lanes. The host selects one M tile per group and contiguous E4M3 operands.
template <bool SlcB, bool MaskTails = false, int Prefetch = 0, int Rows = 16>
struct GroupedFp8NtSmallMKernel
{
    static_assert(Rows == 16 || Rows == 32);
    static constexpr bool FivePanels = Prefetch > 2;
    static_assert((MaskTails && (Prefetch == 1 || (Prefetch >= 3 && Prefetch <= 5))) ||
                  (!MaskTails && Prefetch >= 0 && Prefetch <= 2));
    static_assert(Prefetch || (Rows == 16 && !MaskTails));
    static constexpr int BM = Rows, BN = Rows == 16 || FivePanels ? 64 : 96, BK = 256;
    static constexpr int XorMask = Prefetch == 4 ? 3 : 7;
    static constexpr int WM = BM / 16, WN = 4 / WM;
    using Problem = GroupedInt8NtTileProblem<BM, BN, BK, WM, WN, false, false, false, false,
                                             1, true, 0, fp8_t, !Prefetch, (Prefetch != 0), SlcB>;
    using Pipeline = GroupedInt8NtTilePipeline<Problem>;
    using Operand  = typename Pipeline::OperandPair;
    using Mmac     = typename Problem::Mmac;
    using Acc      = typename Mmac::CVecType;

    static constexpr int NR        = Problem::NR;
    static constexpr int VecBytes  = Problem::InputVectorBytes;
    static constexpr int LoadBytes = Problem::Threads * VecBytes;
    static constexpr int ALoads    = BM * BK / LoadBytes;
    static constexpr int BLoads    = BN * BK / LoadBytes;
    static_assert(LoadBytes == 16 * BK && Problem::MR == 1);

    static constexpr bool supports(int m, int n, int k)
    {
        return m > 0 && (BM == 16 ? m <= BM : m == BM) && n >= 256 && n <= 8192 &&
               k >= 512 && k <= 8192 && n % (MaskTails || Prefetch ? VecBytes : BN) == 0 &&
               k % (MaskTails ? VecBytes : BK) == 0 &&
               (!MaskTails || (k % BK != 0 && (!FivePanels || k / BK == 4)));
    }

    CK_TILE_DEVICE static void
    compute(uint32_t base, uint32_t lane, uint32_t wave, Acc (&acc)[NR])
    {
        Operand av[2], bv[2][NR];
        // Each LDS read covers two consecutive K32 instructions. Match the
        // XOR on the low vector bits used by the global loads below.
        auto read_pair = [&](int step) {
            const uint32_t vec = (step * 4 + lane / 16) ^ (lane & XorMask);
            const uint32_t src = base + (lane % 16) * BK + vec * VecBytes;
            const uint32_t a   = src + (wave / WN) * LoadBytes;
            asm volatile("ds_read_b128 %0, %1" : "=v"(av[step % 2].pair) : "v"(a) : "memory");
#pragma unroll
            for(int j = 0; j < NR; ++j)
            {
                const uint32_t b = src + (ALoads + (wave % WN) * NR + j) * LoadBytes;
                asm volatile("ds_read_b128 %0, %1" : "=v"(bv[step % 2][j].pair) : "v"(b) : "memory");
            }
        };
        read_pair(0);
        static_for<0, BK / 64, 1>{}([&](auto step) {
            constexpr int s = decltype(step)::value;
            constexpr bool more = s + 1 < BK / 64;
            if constexpr(more)
                read_pair(s + 1);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt lgkmcnt(%0)" : : "n"(more ? 1 + NR : 0) : "memory");
            asm volatile("" : "+v"(av[s % 2].pair) : : "memory");
#pragma unroll
            for(int j = 0; j < NR; ++j)
                asm volatile("" : "+v"(bv[s % 2][j].pair) : : "memory");
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for(int i = 0; i < 2; ++i)
#pragma unroll
                for(int j = 0; j < NR; ++j)
                    Mmac{}(acc[j], bv[s % 2][j].frag[i], av[s % 2].frag[i]);
            __builtin_amdgcn_sched_barrier(0);
        });
    }

    CK_TILE_DEVICE void operator()(const GemmTransKernelArg* args,
                                   const Int8NtScaleArgs* scales) const
    {
        __shared__ __align__(16) fp8_t lds[(BM + BN) * BK];
        const auto a        = args[blockIdx.z].group_karg;
        const auto scale    = scales[blockIdx.z];
        const uint32_t tid  = get_thread_id();
        const uint32_t wave = tid / 64, lane = tid % 64;
        const uint32_t m = a.M, n = a.N, k = a.K;
        const uint32_t nb = blockIdx.x * BN;
        const auto ar = Pipeline::make_rsrc(a.as_ptr[0], m * k);
        const auto br = Pipeline::make_rsrc(a.bs_ptr[0], n * k);

        // The descriptors bound the valid rows. Each load covers 16 rows
        // across four waves, with a 16-byte vector per lane.
        const uint32_t r   = tid / (BK / VecBytes);
        const uint32_t vec = ((tid % (BK / VecBytes)) ^ (r & XorMask)) * VecBytes;
        const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
        Acc acc[NR]{};

        float sa[4], sb[NR];
        auto load_scales = [&]() {
#pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                const uint32_t row = (wave / WN) * 16 + lane / 16 + 4 * i;
                sa[i] = (scale.a && row < m)
                            ? scale.a[static_cast<long long>(row) * scale.a_stride]
                            : 1.0f;
            }
#pragma unroll
            for(int j = 0; j < NR; ++j)
            {
                const uint32_t col = nb + ((wave % WN) * NR + j) * 16 + lane % 16;
                sb[j] = (scale.b && col < n)
                            ? scale.b[static_cast<long long>(col) * scale.b_stride]
                            : 1.0f;
            }
        };
        if constexpr(FivePanels)
            load_scales();

        if constexpr(Prefetch != 0)
        {
            Operand regs[Prefetch][ALoads + BLoads];
            auto issue = [&](uint32_t kb, int slot, bool last) {
                // Exclude vectors beyond the physical K extent. An OOB
                // buffer load zero-fills the complete 16-byte vector.
                const bool zero = MaskTails && last && vec >= k % BK;
                constexpr uint32_t oob = 0x80000000u;
#pragma unroll
                for(int i = 0; i < ALoads; ++i)
                    regs[slot][i].pair = Pipeline::template buffer_load_b128<false>(
                        ar, zero ? oob : (r + i * 16) * k + vec, kb);
#pragma unroll
                for(int j = 0; j < BLoads; ++j)
                    regs[slot][ALoads + j].pair = Pipeline::template buffer_load_b128<SlcB>(
                        br, zero ? oob : (nb + r + j * 16) * k + vec, kb);
            };
            auto publish = [&](int slot, auto pending) {
                constexpr int future = decltype(pending)::value;
                if constexpr(Prefetch >= 2)
                    __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(%0)" : : "n"(future) : "memory");
#pragma unroll
                for(int i = 0; i < ALoads + BLoads; ++i)
                {
                    const uint32_t dest = base + tid * VecBytes + i * LoadBytes;
                    asm volatile("ds_write_b128 %0, %1" : : "v"(dest), "v"(regs[slot][i].pair) : "memory");
                }
                if constexpr(Prefetch == 1)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            };
            auto consume = [&]() {
                if constexpr(Prefetch >= 2)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                block_sync_lds();
                compute(base, lane, wave, acc);
            };
            issue(0, 0, false);
            if constexpr(FivePanels)
            {
                // Preload complete panels, mask the fifth and drain only
                // the loads that are still outstanding at each iteration.
                constexpr int panels = 5;
                constexpr int loads  = ALoads + BLoads;
                static_assert(Prefetch <= panels);
                static_for<1, Prefetch, 1>{}([&](auto slot) {
                    constexpr int i = decltype(slot)::value;
                    issue(i * BK, i, i + 1 == panels);
                });
                static_for<0, panels, 1>{}([&](auto step) {
                    constexpr int i      = decltype(step)::value;
                    constexpr int slot   = i % Prefetch;
                    constexpr int refill = i + Prefetch;
                    constexpr int pending = refill < panels ? Prefetch - 1 : panels - i - 1;
                    // Saturating vmcnt at 15 waits for extra loads if all
                    // five panels were issued before the first LDS write.
                    constexpr int count = pending * loads;
                    publish(slot, number<(count > 15 ? 15 : count)>{});
                    if constexpr(refill < panels)
                        issue(refill * BK, slot, refill + 1 == panels);
                    if constexpr(i + 1 < panels)
                    {
                        consume();
                        block_sync_lds();
                    }
                });
            }
            else if constexpr(Prefetch == 2)
            {
                // Two register slots share one LDS panel. Wait only for
                // the older loads, refill their slot, then consume the
                // published data while both groups of loads are in flight.
                constexpr int pending = ALoads + BLoads;
                static_assert(pending <= 15);
                issue(BK, 1, false);
                for(uint32_t kb = 2 * BK; kb + BK < k; kb += 2 * BK)
                {
                    publish(0, number<pending>{});
                    issue(kb, 0, false);
                    consume();
                    block_sync_lds();
                    publish(1, number<pending>{});
                    issue(kb + BK, 1, false);
                    consume();
                    block_sync_lds();
                }
                publish(0, number<pending>{});
                if(k % (2 * BK))
                {
                    issue(k - BK, 0, false);
                    consume();
                    block_sync_lds();
                    publish(1, number<pending>{});
                    consume();
                    block_sync_lds();
                    publish(0, number<0>{});
                }
                else
                {
                    consume();
                    block_sync_lds();
                    publish(1, number<0>{});
                }
            }
            else
            {
                auto step = [&](uint32_t kb, bool last) {
                    publish(0, number<0>{});
                    issue(kb, 0, last);
                    consume();
                    block_sync_lds();
                };
                const uint32_t aligned = MaskTails ? k - k % BK : k;
                for(uint32_t kb = BK; kb < aligned; kb += BK)
                    step(kb, false);
                if constexpr(MaskTails)
                    step(aligned, true);
                publish(0, number<0>{});
            }
            consume();
        }
        else
        {
            static_assert(BM == 16);
            const uint32_t dst = __builtin_amdgcn_readfirstlane(base + wave * 64 * VecBytes);
            for(uint32_t kb = 0; kb < k; kb += BK)
            {
                Pipeline::template direct_load_lds<false>(ar, r * k + vec, kb, dst);
#pragma unroll
                for(int j = 0; j < BLoads; ++j)
                {
                    const uint32_t off = (nb + r + j * 16) * k + vec;
                    Pipeline::template direct_load_lds<SlcB>(
                        br, off, kb, dst + (j + 1) * LoadBytes);
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                block_sync_lds();
                compute(base, lane, wave, acc);
                if(kb + BK < k)
                    block_sync_lds();
            }
        }

        if constexpr(Prefetch != 0)
        {
            // Keep streaming C writes from displacing the input panels.
            // The FP32 scale product and BF16 conversion match store.one.
            if constexpr(!FivePanels)
                load_scales();
            const auto cr = Pipeline::make_rsrc(a.e_ptr, m * n * sizeof(uint16_t));
#pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                const uint32_t row = (wave / WN) * 16 + lane / 16 + 4 * i;
                if(row < m)
                {
#pragma unroll
                    for(int j = 0; j < NR; ++j)
                    {
                        const uint32_t col = nb + ((wave % WN) * NR + j) * 16 + lane % 16;
                        if(col < n)
                        {
                            const uint32_t bits =
                                Int8NtDequantConvert<true>::run(acc[j][i], sa[i] * sb[j]);
                            const uint32_t off = (row * n + col) * sizeof(uint16_t);
                            if constexpr(BM == 16 || MaskTails)
                                asm volatile("buffer_store_short %0, %1, %2, 0 offen slc"
                                             :
                                             : "v"(bits), "v"(off), "s"(cr)
                                             : "memory");
                            else
                                static_cast<uint16_t*>(a.e_ptr)[row * n + col] =
                                    static_cast<uint16_t>(bits);
                        }
                    }
                }
            }
        }
        else
        {
            const Int8NtDequantStore<true> store{scale};
            const uint32_t col = nb + wave * 16 + lane % 16;
#pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                const uint32_t row = lane / 16 + 4 * i;
                if(row < m)
                    store.one(a, row, col, acc[0][i]);
            }
        }
    }
};

} // namespace ck_tile
