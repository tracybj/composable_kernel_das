// SPDX-License-Identifier: MIT
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_policy.hpp"
namespace ck_tile {
template <class P, class Policy = GroupedInt8NtTilePolicy<P>>
struct GroupedInt8NtTilePipeline
{
    using Mmac = typename P::Mmac;
    using InDataType = typename P::ADataType;
    using Copy = typename P::CopyVector;
    using Acc  = typename Mmac::CVecType;
    using Rsrc = int32_t __attribute__((ext_vector_type(4)));
    struct GlobalTile
    {
        Copy a[Policy::AVectors], b[Policy::BVectors];
    };
    union alignas(16) OperandPair
    {
        Copy pair;
        typename Mmac::AVecType frag[2];
    };
    static_assert(sizeof(OperandPair) == P::InputVectorBytes);

    static constexpr index_t VecsPerRow  = P::BK / P::InputVectorBytes;
    static constexpr index_t RowsPerStep = P::Threads / VecsPerRow;
    static constexpr index_t ActiveALoads =
        (P::BM * VecsPerRow + P::Threads - 1) / P::Threads;
    static constexpr index_t ActiveBLoads =
        (P::BN * VecsPerRow + P::Threads - 1) / P::Threads;
    static constexpr index_t TotalFastLoads = ActiveALoads + ActiveBLoads;
    static constexpr index_t SwzPitch       = P::BK;
    static constexpr index_t SwzBOffset     = P::BM * SwzPitch;
    static constexpr bool FastXorSwizzle =
        (P::BK >= 64) && (P::BK % 64 == 0) &&
        ((RowsPerStep % 8 == 0) || (RowsPerStep == 4));

    CK_TILE_DEVICE static Rsrc make_rsrc(const void* ptr, uint32_t size_bytes)
    {
        Rsrc r;
        const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
        r[0] = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(addr & 0xffffffffu));
        r[1] = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(addr >> 32));
        r[2] = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(size_bytes));
        r[3] = __builtin_amdgcn_readfirstlane(0x00020000);
        return r;
    }

    template <bool Slc = false>
    CK_TILE_DEVICE static Copy buffer_load_b128(Rsrc rsrc, uint32_t voff, uint32_t soff)
    {
        const uint32_t ss = __builtin_amdgcn_readfirstlane(soff);
        Copy out;
        if constexpr(Slc)
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen slc"
                         : "=v"(out)
                         : "v"(voff), "s"(rsrc), "s"(ss)
                         : "memory");
        else
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=v"(out)
                         : "v"(voff), "s"(rsrc), "s"(ss)
                         : "memory");
        return out;
    }

    template <bool Slc = false>
    CK_TILE_DEVICE static void
    direct_load_lds(Rsrc rsrc, uint32_t voff, uint32_t soff, uint32_t m0_base)
    {
        const uint32_t m0s = __builtin_amdgcn_readfirstlane(m0_base);
        const uint32_t ss  = __builtin_amdgcn_readfirstlane(soff);
        if constexpr(Slc)
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen slc lds"
                         :
                         : "v"(voff), "s"(rsrc), "s"(ss), "s"(m0s)
                         : "memory");
        else
            asm volatile("s_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %0, %1, %2 offen lds"
                         :
                         : "v"(voff), "s"(rsrc), "s"(ss), "s"(m0s)
                         : "memory");
    }

    CK_TILE_DEVICE GlobalTile Load(const UniversalGemmKernelArgs<>& arg,
                                   index_t mb,
                                   index_t nb,
                                   index_t kb) const
    {
        GlobalTile v{};
        const index_t tid = get_thread_id();
        static_for<0, Policy::AVectors, 1>{}([&](auto i) {
            constexpr index_t j = decltype(i)::value;
            const index_t vec = tid + j * P::Threads, row = vec / (P::BK / P::InputVectorBytes),
                          ko = (vec % (P::BK / P::InputVectorBytes)) * P::InputVectorBytes;
            if(row < P::BM &&
               (P::Aligned || (mb + row < arg.M && kb + ko + P::InputVectorBytes <= arg.K)))
                v.a[j] = *reinterpret_cast<const Copy*>(
                    static_cast<const InDataType*>(arg.as_ptr[0]) +
                    static_cast<long long>(mb + row) * arg.stride_As[0] + kb + ko);
        });
        static_for<0, Policy::BVectors, 1>{}([&](auto i) {
            constexpr index_t j = decltype(i)::value;
            const index_t vec = tid + j * P::Threads, row = vec / (P::BK / P::InputVectorBytes),
                          ko = (vec % (P::BK / P::InputVectorBytes)) * P::InputVectorBytes;
            if(row < P::BN &&
               (P::Aligned || (nb + row < arg.N && kb + ko + P::InputVectorBytes <= arg.K)))
                v.b[j] = *reinterpret_cast<const Copy*>(
                    static_cast<const InDataType*>(arg.bs_ptr[0]) +
                    static_cast<long long>(nb + row) * arg.stride_Bs[0] + kb + ko);
        });
        return v;
    }

    CK_TILE_DEVICE void Stage(const GlobalTile& v, InDataType* smem) const
    {
        const index_t tid = get_thread_id();
        static_for<0, Policy::AVectors, 1>{}([&](auto i) {
            constexpr index_t j = decltype(i)::value;
            const index_t vec = tid + j * P::Threads, row = vec / (P::BK / P::InputVectorBytes),
                          ko = (vec % (P::BK / P::InputVectorBytes)) * P::InputVectorBytes;
            if(row < P::BM)
            {
                *reinterpret_cast<Copy*>(smem + row * Policy::OperandPitch + ko) = v.a[j];
            }
        });
        static_for<0, Policy::BVectors, 1>{}([&](auto i) {
            constexpr index_t j = decltype(i)::value;
            const index_t vec = tid + j * P::Threads, row = vec / (P::BK / P::InputVectorBytes),
                          ko = (vec % (P::BK / P::InputVectorBytes)) * P::InputVectorBytes;
            if(row < P::BN)
            {
                *reinterpret_cast<Copy*>(smem + Policy::BPitchOffset + row * Policy::OperandPitch +
                                         ko) = v.b[j];
            }
        });
    }

    CK_TILE_DEVICE void StageFast(const GlobalTile& v, InDataType* smem) const
    {
        const uint32_t tid   = static_cast<uint32_t>(get_thread_id());
        const uint32_t row0  = tid / VecsPerRow;
        const uint32_t col16 = tid % VecsPerRow;
        if constexpr(FastXorSwizzle && (RowsPerStep % 8 == 0))
        {
            const uint32_t ko_swz = (col16 ^ (row0 & 7u)) * P::InputVectorBytes;
            InDataType* const sbase   = smem + row0 * SwzPitch + ko_swz;
            static_for<0, ActiveALoads, 1>{}([&](auto i) {
                constexpr index_t j   = decltype(i)::value;
                constexpr index_t rem = TotalFastLoads - 1 - j;
                if constexpr(rem <= 15)
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(rem) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(15)" ::: "memory");
                *reinterpret_cast<Copy*>(sbase + j * RowsPerStep * SwzPitch) = v.a[j];
            });
            static_for<0, ActiveBLoads, 1>{}([&](auto i) {
                constexpr index_t j   = decltype(i)::value;
                constexpr index_t rem = ActiveBLoads - 1 - j;
                if constexpr(rem <= 15)
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(rem) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(15)" ::: "memory");
                *reinterpret_cast<Copy*>(sbase + SwzBOffset + j * RowsPerStep * SwzPitch) = v.b[j];
            });
        }
        else if constexpr(FastXorSwizzle && (RowsPerStep == 4))
        {
            InDataType* const sbase0 =
                smem + row0 * SwzPitch + ((col16 ^ (row0 & 7u)) * P::InputVectorBytes);
            InDataType* const sbase1 =
                smem + row0 * SwzPitch + ((col16 ^ ((row0 + 4u) & 7u)) * P::InputVectorBytes);
            static_for<0, ActiveALoads, 1>{}([&](auto i) {
                constexpr index_t j   = decltype(i)::value;
                constexpr index_t rem = TotalFastLoads - 1 - j;
                if constexpr(rem <= 15)
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(rem) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(15)" ::: "memory");
                InDataType* const sb = (j & 1) ? sbase1 : sbase0;
                *reinterpret_cast<Copy*>(sb + j * RowsPerStep * SwzPitch) = v.a[j];
            });
            static_for<0, ActiveBLoads, 1>{}([&](auto i) {
                constexpr index_t j   = decltype(i)::value;
                constexpr index_t rem = ActiveBLoads - 1 - j;
                if constexpr(rem <= 15)
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(rem) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(15)" ::: "memory");
                InDataType* const sb = (j & 1) ? sbase1 : sbase0;
                *reinterpret_cast<Copy*>(sb + SwzBOffset + j * RowsPerStep * SwzPitch) = v.b[j];
            });
        }
        else
        {
            const uint32_t ko   = col16 * P::InputVectorBytes;
            InDataType* const sbase = smem + row0 * Policy::OperandPitch + ko;
            static_for<0, ActiveALoads, 1>{}([&](auto i) {
                constexpr index_t j   = decltype(i)::value;
                constexpr index_t rem = TotalFastLoads - 1 - j;
                if constexpr(rem <= 15)
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(rem) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(15)" ::: "memory");
                *reinterpret_cast<Copy*>(sbase + j * RowsPerStep * Policy::OperandPitch) = v.a[j];
            });
            static_for<0, ActiveBLoads, 1>{}([&](auto i) {
                constexpr index_t j   = decltype(i)::value;
                constexpr index_t rem = ActiveBLoads - 1 - j;
                if constexpr(rem <= 15)
                    asm volatile("s_waitcnt vmcnt(%0)" : : "n"(rem) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(15)" ::: "memory");
                *reinterpret_cast<Copy*>(sbase + Policy::BPitchOffset +
                                         j * RowsPerStep * Policy::OperandPitch) = v.b[j];
            });
        }
    }

    CK_TILE_DEVICE void ComputeFast(const InDataType* smem, Acc (&c)[P::MR][P::NR]) const
    {
        if constexpr(!FastXorSwizzle)
        {
            Compute(smem, c);
            return;
        }
        const uint32_t tid         = static_cast<uint32_t>(get_thread_id());
        const uint32_t lane        = tid % P::WaveSize;
        const uint32_t wave        = tid / P::WaveSize;
        const uint32_t wm          = wave / P::WN;
        const uint32_t wn          = wave % P::WN;
        const uint32_t r7          = lane & 7u;
        const uint32_t q           = lane / P::MmacRows;
        const uint32_t ko0         = (q ^ r7) * P::InputVectorBytes;
        const uint32_t ko1         = ((q + 4u) ^ r7) * P::InputVectorBytes;
        const uint32_t a_row0      = wm * (P::BM / P::WM) + (lane % P::MmacRows);
        const uint32_t b_row0      = wn * (P::BN / P::WN) + (lane % P::MmacCols);
        const InDataType* const a_sm0  = smem + a_row0 * SwzPitch + ko0;
        const InDataType* const a_sm1  = smem + a_row0 * SwzPitch + ko1;
        const InDataType* const b_sm0  = smem + SwzBOffset + b_row0 * SwzPitch + ko0;
        const InDataType* const b_sm1  = smem + SwzBOffset + b_row0 * SwzPitch + ko1;
        static_for<0, P::BK, 2 * P::MmacK>{}([&](auto kk) {
            constexpr index_t k_base   = decltype(kk)::value;
            constexpr index_t k_high   = k_base & ~index_t(127);
            constexpr bool odd_half    = ((k_base / 64) & 1) != 0;
            const InDataType* const a_smem = odd_half ? a_sm1 : a_sm0;
            const InDataType* const b_smem = odd_half ? b_sm1 : b_sm0;
            OperandPair av[P::MR];
            OperandPair bv[P::NR];
            static_for<0, P::MR, 1>{}([&](auto i) {
                constexpr index_t mi = decltype(i)::value;
                av[mi].pair          = *reinterpret_cast<const Copy*>(
                    a_smem + (mi * P::MmacRows * SwzPitch + k_high));
            });
            static_for<0, P::NR, 1>{}([&](auto j) {
                constexpr index_t ni = decltype(j)::value;
                bv[ni].pair          = *reinterpret_cast<const Copy*>(
                    b_smem + (ni * P::MmacCols * SwzPitch + k_high));
            });
            static_for<0, 2, 1>{}([&](auto s) {
                constexpr index_t sub = decltype(s)::value;
                static_for<0, P::MR, 1>{}([&](auto i) {
                    static_for<0, P::NR, 1>{}([&](auto j) {
                        Mmac{}(c[decltype(i)::value][decltype(j)::value],
                               av[decltype(i)::value].frag[sub],
                               bv[decltype(j)::value].frag[sub]);
                    });
                });
            });
        });
    }

    CK_TILE_DEVICE void Compute(const InDataType* smem, Acc (&c)[P::MR][P::NR]) const
    {
        const index_t lane = get_thread_id() % P::WaveSize, wave = get_thread_id() / P::WaveSize;
        const index_t wm = wave / P::WN, wn = wave % P::WN,
                      ko = (lane / P::MmacRows) * P::InputVectorBytes;
        const uint32_t a_row0      = static_cast<uint32_t>(wm * (P::BM / P::WM) + lane % P::MmacRows);
        const uint32_t b_row0      = static_cast<uint32_t>(wn * (P::BN / P::WN) + lane % P::MmacCols);
        const InDataType* const a_smem = smem + a_row0 * Policy::OperandPitch + ko;
        const InDataType* const b_smem = smem + Policy::BPitchOffset + b_row0 * Policy::OperandPitch + ko;
        static_for<0, P::BK, 2 * P::MmacK>{}([&](auto kk) {
            constexpr index_t k_base = decltype(kk)::value;
            OperandPair av[P::MR];
            OperandPair bv[P::NR];
            static_for<0, P::MR, 1>{}([&](auto i) {
                constexpr index_t mi = decltype(i)::value;
                av[mi].pair          = *reinterpret_cast<const Copy*>(
                    a_smem + (mi * P::MmacRows * Policy::OperandPitch + k_base));
            });
            static_for<0, P::NR, 1>{}([&](auto j) {
                constexpr index_t ni = decltype(j)::value;
                bv[ni].pair          = *reinterpret_cast<const Copy*>(
                    b_smem + (ni * P::MmacCols * Policy::OperandPitch + k_base));
            });
            static_for<0, 2, 1>{}([&](auto s) {
                constexpr index_t sub = decltype(s)::value;
                static_for<0, P::MR, 1>{}([&](auto i) {
                    static_for<0, P::NR, 1>{}([&](auto j) {
                        Mmac{}(c[decltype(i)::value][decltype(j)::value],
                               av[decltype(i)::value].frag[sub],
                               bv[decltype(j)::value].frag[sub]);
                    });
                });
            });
        });
    }

    CK_TILE_DEVICE void operator()(const UniversalGemmKernelArgs<>& arg,
                                   index_t mb,
                                   index_t nb,
                                   InDataType* smem,
                                   Acc (&c)[P::MR][P::NR]) const
    {
        if constexpr(P::DirectLds || P::VPrefLds)
        {
            if(mb >= arg.M || nb >= arg.N || arg.K <= 0)
                return;
            constexpr index_t BlockLoadBytes = P::Threads * P::InputVectorBytes;
            constexpr index_t WaveBytes      = P::WaveSize * P::InputVectorBytes;
            constexpr index_t ABytes         = P::BM * P::BK;
            constexpr index_t BBytes         = P::BN * P::BK;
            constexpr index_t ALoads         = ABytes / BlockLoadBytes;
            constexpr index_t BLoads         = BBytes / BlockLoadBytes;
            constexpr uint32_t SwzMask =
                (VecsPerRow >= 8) ? 7u : static_cast<uint32_t>(VecsPerRow - 1);
            const uint32_t tid   = static_cast<uint32_t>(get_thread_id());
            const uint32_t wave  = tid / P::WaveSize;
            const uint32_t lane  = tid % P::WaveSize;
            const uint32_t wm    = wave / P::WN;
            const uint32_t wn    = wave % P::WN;
            const uint32_t col16 = lane % P::MmacRows;
            const uint32_t qk    = lane / P::MmacRows;
            const index_t rem_m  = arg.M - mb < P::BM ? arg.M - mb : P::BM;
            const index_t rem_n  = arg.N - nb < P::BN ? arg.N - nb : P::BN;
            const long long as_ll   = arg.stride_As[0];
            const long long bs_ll   = arg.stride_Bs[0];
            const long long a_bytes = static_cast<long long>(rem_m) * as_ll;
            const long long b_bytes = static_cast<long long>(rem_n) * bs_ll;
            if(a_bytes <= 0x7fffffffLL && b_bytes <= 0x7fffffffLL)
            {
                const auto* const a_base_ptr =
                    static_cast<const InDataType*>(arg.as_ptr[0]) + static_cast<long long>(mb) * as_ll;
                const auto* const b_base_ptr =
                    static_cast<const InDataType*>(arg.bs_ptr[0]) + static_cast<long long>(nb) * bs_ll;
                const Rsrc a_rsrc = make_rsrc(a_base_ptr, static_cast<uint32_t>(a_bytes));
                const Rsrc b_rsrc = make_rsrc(b_base_ptr, static_cast<uint32_t>(b_bytes));

                const index_t a_row_base = static_cast<index_t>(wm) * (P::BM / P::WM) + static_cast<index_t>(col16);
                const index_t b_row_base = static_cast<index_t>(wn) * (P::BN / P::WN) + static_cast<index_t>(col16);

                auto compute_bk = [&]() {
                    constexpr index_t KSteps = P::BK / (2 * P::MmacK);
                    constexpr int kStepReads = P::MR + P::NR;
                    auto ds_read_b128_v = [](const InDataType* ptr, Copy& out) {
                        const uint32_t addr =
                            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
                        asm volatile("ds_read_b128 %0, %1" : "=v"(out) : "v"(addr) : "memory");
                    };
                    auto mark_ready = [](OperandPair (&av)[P::MR], OperandPair (&bv)[P::NR]) {
#pragma unroll
                        for(index_t i = 0; i < P::MR; ++i)
                            asm volatile("" : "+v"(av[i].pair) :: "memory");
#pragma unroll
                        for(index_t j = 0; j < P::NR; ++j)
                            asm volatile("" : "+v"(bv[j].pair) :: "memory");
                    };
                    auto read_step = [&](index_t ks_idx, OperandPair (&av)[P::MR], OperandPair (&bv)[P::NR]) {
                        const uint32_t q = static_cast<uint32_t>(ks_idx * 4 + qk);
                        static_for<0, P::MR, 1>{}([&](auto i) {
                            constexpr index_t mi = decltype(i)::value;
                            const index_t row    = a_row_base + mi * P::MmacRows;
                            const uint32_t ko    = (q ^ (static_cast<uint32_t>(row) & SwzMask)) * P::InputVectorBytes;
                            ds_read_b128_v(smem + row * P::BK + ko, av[mi].pair);
                        });
                        static_for<0, P::NR, 1>{}([&](auto j) {
                            constexpr index_t ni = decltype(j)::value;
                            const index_t row    = b_row_base + ni * P::MmacCols;
                            const uint32_t ko    = (q ^ (static_cast<uint32_t>(row) & SwzMask)) * P::InputVectorBytes;
                            ds_read_b128_v(smem + ABytes + row * P::BK + ko, bv[ni].pair);
                        });
                    };
                    OperandPair av[2][P::MR], bv[2][P::NR];
                    read_step(0, av[0], bv[0]);
                    static_for<0, KSteps, 1>{}([&](auto s_idx) {
                        constexpr index_t ks_idx = decltype(s_idx)::value;
                        constexpr index_t cbuf   = ks_idx & 1;
                        constexpr index_t nbuf   = cbuf ^ 1;
                        if constexpr(ks_idx + 1 < KSteps)
                        {
                            read_step(ks_idx + 1, av[nbuf], bv[nbuf]);
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt lgkmcnt(%0)" : : "n"(kStepReads) : "memory");
                        }
                        else
                        {
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
                        mark_ready(av[cbuf], bv[cbuf]);
                        __builtin_amdgcn_sched_barrier(0);
                        static_for<0, 2, 1>{}([&](auto sub_i) {
                            constexpr index_t sub = decltype(sub_i)::value;
                            static_for<0, P::MR, 1>{}([&](auto i) {
                                static_for<0, P::NR, 1>{}([&](auto j) {
                                    Mmac{}(c[decltype(i)::value][decltype(j)::value],
                                           av[cbuf][decltype(i)::value].frag[sub],
                                           bv[cbuf][decltype(j)::value].frag[sub]);
                                });
                            });
                        });
                        __builtin_amdgcn_sched_barrier(0);
                    });
                };

                const index_t k_aligned = (arg.K / P::BK) * P::BK;
                if constexpr(P::DirectLds)
                {
                    uint32_t a_voff[ALoads], b_voff[BLoads];
                    index_t a_ak[ALoads], b_ak[BLoads];
                    static_for<0, ALoads, 1>{}([&](auto i) {
                        constexpr index_t q = decltype(i)::value;
                        const index_t lin   = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                        const index_t row   = lin / P::BK;
                        const index_t vec   = (lin % P::BK) / P::InputVectorBytes;
                        const index_t ak    = (vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes;
                        const index_t mr    = row < rem_m ? row : rem_m - 1;
                        a_ak[q]             = ak;
                        a_voff[q]           = static_cast<uint32_t>(static_cast<long long>(mr) * as_ll + ak);
                    });
                    static_for<0, BLoads, 1>{}([&](auto i) {
                        constexpr index_t q = decltype(i)::value;
                        const index_t lin   = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                        const index_t row   = lin / P::BK;
                        const index_t vec   = (lin % P::BK) / P::InputVectorBytes;
                        const index_t ak    = (vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes;
                        const index_t nr    = row < rem_n ? row : rem_n - 1;
                        b_ak[q]             = ak;
                        b_voff[q]           = static_cast<uint32_t>(static_cast<long long>(nr) * bs_ll + ak);
                    });
                    const uint32_t base_lds = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
                    const uint32_t a_lds    = __builtin_amdgcn_readfirstlane(base_lds + wave * WaveBytes);
                    const uint32_t b_lds    = __builtin_amdgcn_readfirstlane(base_lds + static_cast<uint32_t>(ABytes) + wave * WaveBytes);
                    for(index_t kb = 0; kb < k_aligned; kb += P::BK)
                    {
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            direct_load_lds<false>(a_rsrc, a_voff[q], static_cast<uint32_t>(kb), a_lds + q * BlockLoadBytes);
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            direct_load_lds<P::SlcB>(b_rsrc, b_voff[q], static_cast<uint32_t>(kb), b_lds + q * BlockLoadBytes);
                        });
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                        block_sync_lds();
                        compute_bk();
                        if(kb + P::BK < arg.K)
                            block_sync_lds();
                    }
                    if(k_aligned < arg.K && (arg.K % P::InputVectorBytes == 0))
                    {
                        const index_t rem_k = arg.K - k_aligned;
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            const uint32_t vo   = (a_ak[q] < rem_k) ? a_voff[q] : 0x80000000u;
                            direct_load_lds<false>(a_rsrc, vo, static_cast<uint32_t>(k_aligned), a_lds + q * BlockLoadBytes);
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            const uint32_t vo   = (b_ak[q] < rem_k) ? b_voff[q] : 0x80000000u;
                            direct_load_lds<P::SlcB>(b_rsrc, vo, static_cast<uint32_t>(k_aligned), b_lds + q * BlockLoadBytes);
                        });
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                        block_sync_lds();
                        compute_bk();
                        return;
                    }
                }
                else
                {
                    if(k_aligned > 0)
                    {
                        uint32_t a_voff[ALoads], b_voff[BLoads], a_lds[ALoads], b_lds[BLoads];
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            const index_t lin   = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                            const index_t row   = lin / P::BK;
                            const index_t vec   = (lin % P::BK) / P::InputVectorBytes;
                            const index_t mr    = row < rem_m ? row : rem_m - 1;
                            a_voff[q]           = static_cast<uint32_t>(static_cast<long long>(mr) * as_ll + vec * P::InputVectorBytes);
                            a_lds[q]            = static_cast<uint32_t>(row * P::BK + (vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes);
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            const index_t lin   = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                            const index_t row   = lin / P::BK;
                            const index_t vec   = (lin % P::BK) / P::InputVectorBytes;
                            const index_t nr    = row < rem_n ? row : rem_n - 1;
                            b_voff[q]           = static_cast<uint32_t>(static_cast<long long>(nr) * bs_ll + vec * P::InputVectorBytes);
                            b_lds[q]            = static_cast<uint32_t>(ABytes + row * P::BK + (vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes);
                        });
                        Copy ap[ALoads], bp[BLoads];
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            ap[q]               = buffer_load_b128<false>(a_rsrc, a_voff[q], 0);
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            bp[q]               = buffer_load_b128<P::SlcB>(b_rsrc, b_voff[q], 0);
                        });
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            *reinterpret_cast<Copy*>(smem + a_lds[q]) = ap[q];
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            *reinterpret_cast<Copy*>(smem + b_lds[q]) = bp[q];
                        });
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        block_sync_lds();

                        for(index_t kb = 0; kb < k_aligned; kb += P::BK)
                        {
                            const bool has_next = (kb + P::BK < k_aligned);
                            if(has_next)
                            {
                                const uint32_t nkb = static_cast<uint32_t>(kb + P::BK);
                                static_for<0, ALoads, 1>{}([&](auto i) {
                                    constexpr index_t q = decltype(i)::value;
                                    ap[q]               = buffer_load_b128<false>(a_rsrc, a_voff[q], nkb);
                                });
                                static_for<0, BLoads, 1>{}([&](auto i) {
                                    constexpr index_t q = decltype(i)::value;
                                    bp[q]               = buffer_load_b128<P::SlcB>(b_rsrc, b_voff[q], nkb);
                                });
                            }
                            compute_bk();
                            if(has_next)
                            {
                                block_sync_lds();
                                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                                static_for<0, ALoads, 1>{}([&](auto i) {
                                    constexpr index_t q = decltype(i)::value;
                                    *reinterpret_cast<Copy*>(smem + a_lds[q]) = ap[q];
                                });
                                static_for<0, BLoads, 1>{}([&](auto i) {
                                    constexpr index_t q = decltype(i)::value;
                                    *reinterpret_cast<Copy*>(smem + b_lds[q]) = bp[q];
                                });
                                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                block_sync_lds();
                            }
                            else if(k_aligned < arg.K)
                            {
                                block_sync_lds();
                            }
                        }
                    }
                }

                if(k_aligned < arg.K)
                {
                    if(!P::DirectLds && (arg.K % P::InputVectorBytes == 0))
                    {
                        const index_t rem_k = arg.K - k_aligned;
                        const uint32_t kb_s = static_cast<uint32_t>(k_aligned);
                        Copy ap[ALoads], bp[BLoads];
                        uint32_t a_lds_t[ALoads], b_lds_t[BLoads];
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            const index_t lin   = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                            const index_t row   = lin / P::BK;
                            const index_t vec   = (lin % P::BK) / P::InputVectorBytes;
                            const index_t ko    = vec * P::InputVectorBytes;
                            const uint32_t vo   = (row < rem_m && ko < rem_k)
                                                      ? static_cast<uint32_t>(static_cast<long long>(row) * as_ll + ko)
                                                      : 0x80000000u;
                            a_lds_t[q] = static_cast<uint32_t>(row * P::BK + (vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes);
                            ap[q]      = buffer_load_b128<false>(a_rsrc, vo, kb_s);
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            const index_t lin   = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                            const index_t row   = lin / P::BK;
                            const index_t vec   = (lin % P::BK) / P::InputVectorBytes;
                            const index_t ko    = vec * P::InputVectorBytes;
                            const uint32_t vo   = (row < rem_n && ko < rem_k)
                                                      ? static_cast<uint32_t>(static_cast<long long>(row) * bs_ll + ko)
                                                      : 0x80000000u;
                            b_lds_t[q] = static_cast<uint32_t>(ABytes + row * P::BK + (vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes);
                            bp[q]      = buffer_load_b128<P::SlcB>(b_rsrc, vo, kb_s);
                        });
                        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                        static_for<0, ALoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            *reinterpret_cast<Copy*>(smem + a_lds_t[q]) = ap[q];
                        });
                        static_for<0, BLoads, 1>{}([&](auto i) {
                            constexpr index_t q = decltype(i)::value;
                            *reinterpret_cast<Copy*>(smem + b_lds_t[q]) = bp[q];
                        });
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        block_sync_lds();
                        compute_bk();
                        return;
                    }
                    const index_t rem_k = arg.K - k_aligned;
                    auto load_tail = [&](const auto* base_ptr, long long stride, index_t rem_rows, index_t smem_off, index_t loads_n) {
                        for(index_t q = 0; q < loads_n; ++q)
                        {
                            const index_t lin = q * BlockLoadBytes + static_cast<index_t>(tid) * P::InputVectorBytes;
                            const index_t row = lin / P::BK;
                            const index_t vec = (lin % P::BK) / P::InputVectorBytes;
                            const index_t ko  = vec * P::InputVectorBytes;
                            const uint32_t lds_ko =
                                static_cast<uint32_t>((vec ^ (row & static_cast<index_t>(SwzMask))) * P::InputVectorBytes);
                            const long long row_off =
                                static_cast<long long>(row) * stride + k_aligned + ko;
                            Copy v{};
                            if(row < rem_rows && ko + P::InputVectorBytes <= rem_k)
                                v = *reinterpret_cast<const Copy*>(base_ptr + row_off);
                            *reinterpret_cast<Copy*>(smem + smem_off + row * P::BK + lds_ko) = v;
                            if(row < rem_rows && ko < rem_k && ko + P::InputVectorBytes > rem_k)
                            {
                                for(index_t b = 0; b < rem_k - ko; ++b)
                                    smem[smem_off + row * P::BK + lds_ko + b] = base_ptr[row_off + b];
                            }
                        }
                    };
                    load_tail(a_base_ptr, as_ll, rem_m, 0, ALoads);
                    load_tail(b_base_ptr, bs_ll, rem_n, ABytes, BLoads);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    block_sync_lds();
                    compute_bk();
                }
                return;
            }
        }
        if constexpr(P::Peeled && P::Aligned && (P::Threads % VecsPerRow == 0) &&
                     (P::BM % RowsPerStep == 0) && (P::BN % RowsPerStep == 0) &&
                     (TotalFastLoads <= 16))
        {
            const long long a_bytes = static_cast<long long>(P::BM) * arg.stride_As[0];
            const long long b_bytes = static_cast<long long>(P::BN) * arg.stride_Bs[0];
            if(a_bytes <= 0x7fffffffLL && b_bytes <= 0x7fffffffLL)
            {
                const uint32_t tid  = static_cast<uint32_t>(get_thread_id());
                const uint32_t row0 = tid / VecsPerRow;
                const uint32_t ko   = (tid % VecsPerRow) * P::InputVectorBytes;
                const uint32_t as   = static_cast<uint32_t>(arg.stride_As[0]);
                const uint32_t bs   = static_cast<uint32_t>(arg.stride_Bs[0]);
                const Rsrc a_rsrc   = make_rsrc(static_cast<const InDataType*>(arg.as_ptr[0]) +
                                                  static_cast<long long>(mb) * arg.stride_As[0],
                                              static_cast<uint32_t>(a_bytes));
                const Rsrc b_rsrc   = make_rsrc(static_cast<const InDataType*>(arg.bs_ptr[0]) +
                                                  static_cast<long long>(nb) * arg.stride_Bs[0],
                                              static_cast<uint32_t>(b_bytes));
                uint32_t a_off[ActiveALoads];
                uint32_t b_off[ActiveBLoads];
                static_for<0, ActiveALoads, 1>{}([&](auto i) {
                    constexpr index_t j = decltype(i)::value;
                    a_off[j]            = (row0 + j * RowsPerStep) * as + ko;
                });
                static_for<0, ActiveBLoads, 1>{}([&](auto i) {
                    constexpr index_t j = decltype(i)::value;
                    b_off[j]            = (row0 + j * RowsPerStep) * bs + ko;
                });
                auto load_fast = [&](index_t kb_offset) {
                    GlobalTile v{};
                    const uint32_t soff =
                        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(kb_offset));
                    static_for<0, ActiveALoads, 1>{}([&](auto i) {
                        constexpr index_t j = decltype(i)::value;
                        v.a[j]              = buffer_load_b128(a_rsrc, a_off[j], soff);
                    });
                    static_for<0, ActiveBLoads, 1>{}([&](auto i) {
                        constexpr index_t j = decltype(i)::value;
                        v.b[j]              = buffer_load_b128<P::SlcB>(b_rsrc, b_off[j], soff);
                    });
                    return v;
                };
                auto current = load_fast(0);
                StageFast(current, smem);
                block_sync_lds();
                for(index_t kb = 0; kb + P::BK < arg.K; kb += P::BK)
                {
                    auto next = load_fast(kb + P::BK);
                    __builtin_amdgcn_sched_barrier(0);
                    ComputeFast(smem, c);
                    __builtin_amdgcn_sched_barrier(0);
                    block_sync_lds();
                    StageFast(next, smem);
                    block_sync_lds();
                }
                ComputeFast(smem, c);
                return;
            }
        }
        auto current = Load(arg, mb, nb, 0);
        Stage(current, smem);
        block_sync_lds();
        // The next global tile stays packed in VGPR while MMAC consumes LDS.
        // All waves finish reading before Stage overwrites this single buffer.
        if constexpr(P::Peeled)
        {
            for(index_t kb = 0; kb + P::BK < arg.K; kb += P::BK)
            {
                auto next = Load(arg, mb, nb, kb + P::BK);
                __builtin_amdgcn_sched_barrier(0);
                Compute(smem, c);
                __builtin_amdgcn_sched_barrier(0);
                block_sync_lds();
                Stage(next, next_smem_alias(smem));
                block_sync_lds();
            }
            Compute(smem, c);
        }
        else
        {
            for(index_t kb = 0; kb < arg.K; kb += P::BK)
            {
                GlobalTile next{};
                if(kb + P::BK < arg.K)
                    next = Load(arg, mb, nb, kb + P::BK);
                InDataType* current_smem = smem;
                Compute(current_smem, c);
                if(kb + P::BK < arg.K)
                {
                    InDataType* next_smem = smem;
                    block_sync_lds();
                    Stage(next, next_smem);
                    block_sync_lds();
                }
            }
        }
    }

    CK_TILE_DEVICE static InDataType* next_smem_alias(InDataType* smem) { return smem; }
};
} // namespace ck_tile
