// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_mmac_pipeline.hpp"
#include <cstdint>
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"
// Prefetch policies retain their proven device bodies and template names.
namespace ck_tile {
// Experimental NN-only packed B transpose; selected explicitly by environment.
// -> packed MMAC operands. Four waves cover a 64x64 output tile.
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
struct Int8NNPrefetchPipeline
{
    static constexpr int BK = KB, Pitch = KB + 8;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
    static constexpr int Threads = WM * WN * 64, Step = Threads * 4;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) signed char as[BM * Pitch];
        __shared__ __align__(16) signed char bs[BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        const int wm = wave / WN, wn = wave % WN, kl = (lane / 16) * 8;
        V4 acc[RM][RN]{};
        // Prefetch next HBM tile into private registers while MMAC consumes current LDS.
        // No additional LDS slot; ownership changes only after the final block barrier.
        unsigned ag[(BM * BK + Step - 1) / Step], bg[(BK * BN + Step - 1) / Step];
        constexpr int NGroups = BN / 64, KWaves = (WM * WN) / NGroups;
        static_assert(NGroups <= WM * WN && (WM * WN) % NGroups == 0);
        auto prefetch = [&](int base) {
#pragma unroll
            for (int q = 0; q < (BM * BK + Step - 1) / Step; ++q)
            {
                const int l = tid * 4 + q * Step, row = l / BK, kk = l % BK;
                unsigned v = 0;
                if (l < BM * BK && mb + row < d.m && base + kk + 3 < d.k)
                    v = *reinterpret_cast<const unsigned*>(
                        d.a + static_cast<long long>(mb + row) * d.sa + base + kk);
                ag[q] = v;
            }
#pragma unroll
            for (int q = 0; q < BK / (4 * KWaves); ++q)
            {
                const int kk  = 4 * (wave / NGroups) + q * 4 * KWaves + lane / 16;
                const int col = (wave % NGroups) * 64 + (lane % 16) * 4;
                unsigned v    = 0;
                if (base + kk < d.k && nb + col + 3 < d.n)
                    v = *reinterpret_cast<const unsigned*>(
                        d.b + static_cast<long long>(base + kk) * d.sb + nb + col);
                bg[q] = v;
            }
        };
        prefetch(0);
        for (int kb = 0; kb < d.k; kb += BK)
        {
#pragma unroll
            for (int q = 0; q < (BM * BK + Step - 1) / Step; ++q)
            {
                const int l = tid * 4 + q * Step;
                if (l < BM * BK)
                {
                    const int row = l / BK, kk = l % BK;
                    const unsigned v = ag[q];
                    *reinterpret_cast<unsigned*>(as + row * Pitch + kk) = v;
                }
            }
            // A wave transposes four K rows x four adjacent N bytes in registers.
            // Two lane exchanges replace four ds_write_b8 with one aligned ds_write_b32.
            // Each wave must participate even for an out-of-bounds N vector (zero input).
            static_assert(BN % 64 == 0 && BN <= 256);

#pragma unroll
            for (int q = 0; q < BK / (4 * KWaves); ++q)
            {
                const int kk0 = 4 * (wave / NGroups) + q * 4 * KWaves;
                unsigned v    = bg[q];
                unsigned x    = __shfl_xor(v, 16, 64);
                v             = (lane & 16) ? ((x >> 8) & 0x00ff00ffu) | (v & 0xff00ff00u)
                                            : (v & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
                x             = __shfl_xor(v, 32, 64);
                v = (lane & 32) ? (v & 0xffff0000u) | (x >> 16) : (v & 0xffffu) | (x << 16);
                const int n = (wave % NGroups) * 64 + (lane % 16) * 4 + lane / 16;
                *reinterpret_cast<unsigned*>(bs + n * Pitch + kk0) = v;
            }
            block_sync_lds();
            if (kb + BK < d.k)
                prefetch(kb + BK);
#pragma unroll
            for (int ki = 0; ki < BK; ki += 32)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = *reinterpret_cast<const V2*>(
                        as + (wm * RM * 16 + r * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = *reinterpret_cast<const V2*>(
                        bs + (wn * RN * 16 + c * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            block_sync_lds();
        }
        float sb[RN][4];
        if (d.scale_mode != 0)
        {
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    sb[c][j] = (n < d.n) ? d.scale_b[n] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
            if (m >= d.m)
                continue;
            const float sa = (d.scale_mode != 0) ? d.scale_a[m] : 0.0f;
            auto* out_row_bf16 = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
            auto* out_row_int  = static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    if (n < d.n)
                    {
                        if (d.scale_mode == 0)
                            out_row_int[n] = acc[r][c][j];
                        else
                            out_row_bf16[n] = bit_cast<bf16_t>(scale_elem_to_bf16(acc[r][c][j], sa, sb[c][j]));
                    }
                }
            }
        }
    }
};

template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
inline float launch_int8_nn_prefetch_tile(const std::vector<Int8NNDecodeArgs>& args,
                                          const stream_config& s)
{
    return launch_int8_nn_grid<BM, BN, WM * WN * 64, Int8NNPrefetchPipeline<BM, BN, WM, WN, KB>>(
        args, s);
}
#ifndef CK_INT8_NN_BM
#define CK_INT8_NN_BM 64
#define CK_INT8_NN_BN 64
#define CK_INT8_NN_WM 2
#define CK_INT8_NN_WN 2
#endif
#ifndef CK_INT8_NN_BK
#define CK_INT8_NN_BK 64
#endif
inline float launch_int8_nn_prefetch(const std::vector<Int8NNDecodeArgs>& args,
                                     const stream_config& s)
{
    return launch_int8_nn_prefetch_tile<CK_INT8_NN_BM,
                                        CK_INT8_NN_BN,
                                        CK_INT8_NN_WM,
                                        CK_INT8_NN_WN,
                                        CK_INT8_NN_BK>(args, s);
}
} // namespace ck_tile

namespace ck_tile {
// Scalar B LDS transpose with next-K register prefetch. Tile and wave geometry
// are parameters; compact two-wave configurations reuse this same pipeline.
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
struct Int8NNScalarPrefetchPipeline
{
    static constexpr int BK = KB, Pitch = KB + 8;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
    static constexpr int Threads = WM * WN * 64, Step = Threads * 4;
    static constexpr int ALoads = (BM * BK + Step - 1) / Step, BLoads = (BK * BN + Step - 1) / Step;
    static constexpr bool LegacyB = Threads == 256 && BN >= 64;
    static_assert(BM % (WM * 16) == 0 && BN % (WN * 16) == 0 && BK % 32 == 0);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) signed char as[BM * Pitch];
        __shared__ __align__(16) signed char bs[BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        const int wm = wave / WN, wn = wave % WN, kl = (lane / 16) * 8;
        V4 acc[RM][RN]{};
        // Prefetch next HBM tile into private registers while MMAC consumes current LDS.
        // No additional LDS slot; ownership changes only after the final block barrier.
        unsigned ag[ALoads], bg[BLoads];
        constexpr int NGroups = BN >= 64 ? BN / 64 : 1, KWaves = 4 / NGroups;
        auto prefetch = [&](int base) {
#pragma unroll
            for (int q = 0; q < (BM * BK + Step - 1) / Step; ++q)
            {
                const int l = tid * 4 + q * Step, row = l / BK, kk = l % BK;
                unsigned v = 0;
                if (l < BM * BK && mb + row < d.m && base + kk + 3 < d.k)
                    v = *reinterpret_cast<const unsigned*>(
                        d.a + static_cast<long long>(mb + row) * d.sa + base + kk);
                ag[q] = v;
            }
#pragma unroll
            for (int q = 0; q < BLoads; ++q)
            {
                const int l = tid * 4 + q * Step;
                int kk, col;
                if constexpr (LegacyB)
                {
                    kk  = 4 * (wave / NGroups) + q * 4 * KWaves + lane / 16;
                    col = (wave % NGroups) * 64 + (lane % 16) * 4;
                }
                else
                {
                    kk  = l / BN;
                    col = l % BN;
                }
                unsigned v = 0;
                if ((LegacyB || l < BK * BN) && base + kk < d.k && nb + col + 3 < d.n)
                    v = *reinterpret_cast<const unsigned*>(
                        d.b + static_cast<long long>(base + kk) * d.sb + nb + col);
                bg[q] = v;
            }
        };
        prefetch(0);
        for (int kb = 0; kb < d.k; kb += BK)
        {
#pragma unroll
            for (int q = 0; q < (BM * BK + Step - 1) / Step; ++q)
            {
                const int l = tid * 4 + q * Step;
                if (l < BM * BK)
                {
                    const int row = l / BK, kk = l % BK;
                    const unsigned v = ag[q];
                    *reinterpret_cast<unsigned*>(as + row * Pitch + kk) = v;
                }
            }
            // Control experiment: keep the original scalar-byte B LDS transpose.
            // Isolate global prefetch benefits from the cost of register lane exchanges.
            // Each wave must participate even for an out-of-bounds N vector (zero input).
            static_assert(BN % 16 == 0 && BN <= 256);

#pragma unroll
            for (int q = 0; q < BLoads; ++q)
            {
                unsigned v  = bg[q];
                const int l = tid * 4 + q * Step;
                int kk, col;
                if constexpr (LegacyB)
                {
                    kk  = 4 * (wave / NGroups) + q * 4 * KWaves + lane / 16;
                    col = (wave % NGroups) * 64 + (lane % 16) * 4;
                }
                else
                {
                    kk  = l / BN;
                    col = l % BN;
                }
                if constexpr (!LegacyB)
                {
                    if (l >= BK * BN)
                        continue;
                }
                bs[(col + 0) * Pitch + kk] = static_cast<signed char>(v);
                bs[(col + 1) * Pitch + kk] = static_cast<signed char>(v >> 8);
                bs[(col + 2) * Pitch + kk] = static_cast<signed char>(v >> 16);
                bs[(col + 3) * Pitch + kk] = static_cast<signed char>(v >> 24);
            }
            block_sync_lds();
            if (kb + BK < d.k)
                prefetch(kb + BK);
#pragma unroll
            for (int ki = 0; ki < BK; ki += 32)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = *reinterpret_cast<const V2*>(
                        as + (wm * RM * 16 + r * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = *reinterpret_cast<const V2*>(
                        bs + (wn * RN * 16 + c * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            block_sync_lds();
        }
        float sb[RN][4];
        if (d.scale_mode != 0)
        {
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    sb[c][j] = (n < d.n) ? d.scale_b[n] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
            if (m >= d.m)
                continue;
            const float sa = (d.scale_mode != 0) ? d.scale_a[m] : 0.0f;
            auto* out_row_bf16 = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
            auto* out_row_int  = static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    if (n < d.n)
                    {
                        if (d.scale_mode == 0)
                            out_row_int[n] = acc[r][c][j];
                        else
                            out_row_bf16[n] = bit_cast<bf16_t>(scale_elem_to_bf16(acc[r][c][j], sa, sb[c][j]));
                    }
                }
            }
        }
    }
};

template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
inline float launch_int8_nn_scalar_prefetch_tile(const std::vector<Int8NNDecodeArgs>& args,
                                                 const stream_config& s)
{
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNScalarPrefetchPipeline<BM, BN, WM, WN, KB>>(args, s);
}
#ifndef CK_INT8_NN_BM
#define CK_INT8_NN_BM 64
#define CK_INT8_NN_BN 64
#define CK_INT8_NN_WM 2
#define CK_INT8_NN_WN 2
#endif
#ifndef CK_INT8_NN_BK
#define CK_INT8_NN_BK 64
#endif
inline float launch_int8_nn_scalar_prefetch(const std::vector<Int8NNDecodeArgs>& args,
                                            const stream_config& s)
{
    return launch_int8_nn_scalar_prefetch_tile<CK_INT8_NN_BM,
                                               CK_INT8_NN_BN,
                                               CK_INT8_NN_WM,
                                               CK_INT8_NN_WN,
                                               CK_INT8_NN_BK>(args, s);
}
} // namespace ck_tile

#pragma once

namespace ck_tile {
// NN-only multi-stage global-to-register prefetch, with a single LDS tile.
// Packed B transpose feeds INT8 MMAC. Geometry and prefetch depth are independent.
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64, int Depth = 2>
struct Int8NNDeepPrefetchPipeline
{
    static constexpr int BK = KB, Pitch = KB + 8;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
    static constexpr int Threads = WM * WN * 64, Step = Threads * 4;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) signed char as[BM * Pitch];
        __shared__ __align__(16) signed char bs[BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        const int wm = wave / WN, wn = wave % WN, kl = (lane / 16) * 8;
        V4 acc[RM][RN]{};
        // Prefetch Depth K tiles ahead in a register ring while MMAC consumes LDS.
        // No additional LDS slot; ownership changes only after the final block barrier.
        static_assert(Depth >= 2 && Depth <= 4);
        unsigned ag[Depth][(BM * BK + Step - 1) / Step], bg[Depth][(BK * BN + Step - 1) / Step];
        constexpr int NGroups = BN / 64, KWaves = (WM * WN) / NGroups;
        static_assert(NGroups <= WM * WN && (WM * WN) % NGroups == 0);
        auto prefetch = [&](auto phase, int base) {
            constexpr int slot = decltype(phase)::value;
#pragma unroll
            for (int q = 0; q < (BM * BK + Step - 1) / Step; ++q)
            {
                const int l = tid * 4 + q * Step, row = l / BK, kk = l % BK;
                unsigned v = 0;
                if (l < BM * BK && mb + row < d.m && base + kk + 3 < d.k)
                    v = *reinterpret_cast<const unsigned*>(
                        d.a + static_cast<long long>(mb + row) * d.sa + base + kk);
                ag[slot][q] = v;
            }
#pragma unroll
            for (int q = 0; q < BK / (4 * KWaves); ++q)
            {
                const int kk  = 4 * (wave / NGroups) + q * 4 * KWaves + lane / 16;
                const int col = (wave % NGroups) * 64 + (lane % 16) * 4;
                unsigned v    = 0;
                if (base + kk < d.k && nb + col + 3 < d.n)
                    v = *reinterpret_cast<const unsigned*>(
                        d.b + static_cast<long long>(base + kk) * d.sb + nb + col);
                bg[slot][q] = v;
            }
        };
        auto step = [&](auto phase, int kb) {
            constexpr int slot = decltype(phase)::value;
#pragma unroll
            for (int q = 0; q < (BM * BK + Step - 1) / Step; ++q)
            {
                const int l = tid * 4 + q * Step;
                if (l < BM * BK)
                {
                    const int row = l / BK, kk = l % BK;
                    const unsigned v = ag[slot][q];
                    *reinterpret_cast<unsigned*>(as + row * Pitch + kk) = v;
                }
            }
            // A wave transposes four K rows x four adjacent N bytes in registers.
            // Two lane exchanges replace four ds_write_b8 with one aligned ds_write_b32.
            // Each wave must participate even for an out-of-bounds N vector (zero input).
            static_assert(BN % 64 == 0 && BN <= 256);

#pragma unroll
            for (int q = 0; q < BK / (4 * KWaves); ++q)
            {
                const int kk0 = 4 * (wave / NGroups) + q * 4 * KWaves;
                unsigned v    = bg[slot][q];
                unsigned x    = __shfl_xor(v, 16, 64);
                v             = (lane & 16) ? ((x >> 8) & 0x00ff00ffu) | (v & 0xff00ff00u)
                                            : (v & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
                x             = __shfl_xor(v, 32, 64);
                v = (lane & 32) ? (v & 0xffff0000u) | (x >> 16) : (v & 0xffffu) | (x << 16);
                const int n = (wave % NGroups) * 64 + (lane % 16) * 4 + lane / 16;
                *reinterpret_cast<unsigned*>(bs + n * Pitch + kk0) = v;
            }
            block_sync_lds();
            if (kb + Depth * BK < d.k)
                prefetch(phase, kb + Depth * BK);
#pragma unroll
            for (int ki = 0; ki < BK; ki += 32)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = *reinterpret_cast<const V2*>(
                        as + (wm * RM * 16 + r * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = *reinterpret_cast<const V2*>(
                        bs + (wn * RN * 16 + c * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            block_sync_lds();
        };
        // All ring indices are compile-time constants: runtime indexing spills
        // these private arrays to scratch on the target compiler.
        prefetch(number<0>{}, 0);
        if (BK < d.k)
            prefetch(number<1>{}, BK);
        if constexpr (Depth >= 3)
        {
            if (2 * BK < d.k)
                prefetch(number<2>{}, 2 * BK);
        }
        if constexpr (Depth >= 4)
        {
            if (3 * BK < d.k)
                prefetch(number<3>{}, 3 * BK);
        }
        for (int kb = 0; kb < d.k; kb += Depth * BK)
        {
            step(number<0>{}, kb);
            if (kb + BK < d.k)
                step(number<1>{}, kb + BK);
            if constexpr (Depth >= 3)
            {
                if (kb + 2 * BK < d.k)
                    step(number<2>{}, kb + 2 * BK);
            }
            if constexpr (Depth >= 4)
            {
                if (kb + 3 * BK < d.k)
                    step(number<3>{}, kb + 3 * BK);
            }
        }
        float sb[RN][4];
        if (d.scale_mode != 0)
        {
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    sb[c][j] = (n < d.n) ? d.scale_b[n] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
            if (m >= d.m)
                continue;
            const float sa = (d.scale_mode != 0) ? d.scale_a[m] : 0.0f;
            auto* out_row_bf16 = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
            auto* out_row_int  = static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    if (n < d.n)
                    {
                        if (d.scale_mode == 0)
                            out_row_int[n] = acc[r][c][j];
                        else
                            out_row_bf16[n] = bit_cast<bf16_t>(scale_elem_to_bf16(acc[r][c][j], sa, sb[c][j]));
                    }
                }
            }
        }
    }
};

template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64, int Depth = 2>
inline float launch_int8_nn_deep_prefetch_tile(const std::vector<Int8NNDecodeArgs>& args,
                                               const stream_config& s)
{
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNDeepPrefetchPipeline<BM, BN, WM, WN, KB, Depth>>(args, s);
}
} // namespace ck_tile

namespace ck_tile {
// One 16-byte global vector replaces four scalar dword loads. Four K rows are
// transposed within wave registers, then packed B dwords are committed to LDS.
// The next global tile is prefetched while current LDS operands feed MMAC.
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int BK = 64>
struct Int8NNVectorPrefetchPipeline
{
    static constexpr int Threads = 64 * WM * WN, Step = Threads * 16, Pitch = BK + 8;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16), NBlocks = BN / 16;
    static constexpr int AL = (BM * BK + Step - 1) / Step, BL = (BN * BK + Step - 1) / Step;
    static_assert(BM % (WM * 16) == 0 && BN % (WN * 16) == 0 && BK % 32 == 0 && BN >= 32 &&
                  BN <= 256);
    using U4 = ext_vector_t<unsigned, 4>;
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) signed char as[BM * Pitch], bs[BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        const int wm = wave / WN, wn = wave % WN, kl = (lane / 16) * 8;
        U4 ag[AL], bg[BL];
        V4 acc[RM][RN]{};
        auto prefetch = [&](int base) {
#pragma unroll
            for (int q = 0; q < AL; ++q)
            {
                const int l = tid * 16 + q * Step, row = l / BK, k = l % BK;
                U4 v{};
                if (l < BM * BK && mb + row < d.m && base + k + 15 < d.k)
                    v = *reinterpret_cast<const U4*>(d.a + static_cast<long long>(mb + row) * d.sa +
                                                     base + k);
                ag[q] = v;
            }
#pragma unroll
            for (int q = 0; q < BL; ++q)
            {
                const int l = tid * 16 + q * Step, k = l / BN, n = l % BN;
                U4 v{};
                if (l < BK * BN && base + k < d.k && nb + n + 15 < d.n)
                    v = *reinterpret_cast<const U4*>(d.b + static_cast<long long>(base + k) * d.sb +
                                                     nb + n);
                bg[q] = v;
            }
        };
        prefetch(0);
        for (int kb = 0; kb < d.k; kb += BK)
        {
#pragma unroll
            for (int q = 0; q < AL; ++q)
            {
                const int l = tid * 16 + q * Step, row = l / BK, k = l % BK;
                if (l < BM * BK)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        *reinterpret_cast<unsigned*>(as + row * Pitch + k + 4 * j) = ag[q][j];
                }
            }
#pragma unroll
            for (int q = 0; q < BL; ++q)
            {
                const int l = tid * 16 + q * Step, row = l / BN, col = l % BN;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    unsigned v = bg[q][j], x = __shfl_xor(v, NBlocks, 64);
                    v           = (lane & NBlocks) ? ((x >> 8) & 0x00ff00ffu) | (v & 0xff00ff00u)
                                                   : (v & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
                    x           = __shfl_xor(v, 2 * NBlocks, 64);
                    v           = (lane & (2 * NBlocks)) ? (v & 0xffff0000u) | (x >> 16)
                                                         : (v & 0xffffu) | (x << 16);
                    const int n = col + j * 4 + row % 4, k = 4 * (row / 4);
                    if (k < BK)
                        *reinterpret_cast<unsigned*>(bs + n * Pitch + k) = v;
                }
            }
            block_sync_lds();
            if (kb + BK < d.k)
                prefetch(kb + BK);
#pragma unroll
            for (int ki = 0; ki < BK; ki += 32)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = *reinterpret_cast<const V2*>(
                        as + (wm * RM * 16 + r * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = *reinterpret_cast<const V2*>(
                        bs + (wn * RN * 16 + c * 16 + lane % 16) * Pitch + ki + kl);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            block_sync_lds();
        }
        float sb[RN][4];
        if (d.scale_mode != 0)
        {
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    sb[c][j] = (n < d.n) ? d.scale_b[n] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
            if (m >= d.m)
                continue;
            const float sa = (d.scale_mode != 0) ? d.scale_a[m] : 0.0f;
            auto* out_row_bf16 = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
            auto* out_row_int  = static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    if (n < d.n)
                    {
                        if (d.scale_mode == 0)
                            out_row_int[n] = acc[r][c][j];
                        else
                            out_row_bf16[n] = bit_cast<bf16_t>(scale_elem_to_bf16(acc[r][c][j], sa, sb[c][j]));
                    }
                }
            }
        }
    }
};
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int BK = 64>
inline float launch_int8_nn_vector_prefetch(const std::vector<Int8NNDecodeArgs>& args,
                                            const stream_config& s)
{
    for (const auto& d : args)
    {
        if (reinterpret_cast<std::uintptr_t>(d.a) % 16 ||
            reinterpret_cast<std::uintptr_t>(d.b) % 16 || d.k % 16 || d.n % 16)
            return launch_int8_nn_mmac(args, s);
    }
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNVectorPrefetchPipeline<BM, BN, WM, WN, BK>>(args, s);
}
} // namespace ck_tile

namespace ck_tile {
// Two LDS slots merge the old read-complete and new write-publish barriers.
// Global next-tile loads overlap current MMAC; one barrier per K tile instead
// of two. The increased LDS footprint is deliberately an explicit candidate.
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int BK = 64>
struct Int8NNDoubleLdsPipeline
{
    static constexpr int Threads = 64 * WM * WN, Step = Threads * 4, Pitch = BK + 8;
    static constexpr int AL = (BM * BK + Step - 1) / Step, BL = (BN * BK + Step - 1) / Step;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const
    {
        __shared__ __align__(16) signed char as[2][BM * Pitch], bs[2][BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, wm = wave / WN,
                  wn = wave % WN;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        unsigned ag[AL], bg[BL];
        V4 acc[RM][RN]{};
        auto prefetch = [&](int base) {
#pragma unroll
            for (int q = 0; q < AL; ++q)
            {
                const int l = tid * 4 + q * Step, row = l / BK, k = l % BK;
                unsigned v = 0;
                if (l < BM * BK && mb + row < d.m && base + k + 3 < d.k)
                    v = *reinterpret_cast<const unsigned*>(
                        d.a + static_cast<long long>(mb + row) * d.sa + base + k);
                ag[q] = v;
            }
#pragma unroll
            for (int q = 0; q < BL; ++q)
            {
                const int l = tid * 4 + q * Step, k = l / BN, n = l % BN;
                unsigned v = 0;
                if (l < BK * BN && base + k < d.k && nb + n + 3 < d.n)
                    v = *reinterpret_cast<const unsigned*>(
                        d.b + static_cast<long long>(base + k) * d.sb + nb + n);
                bg[q] = v;
            }
        };
        auto publish = [&](int slot) {
#pragma unroll
            for (int q = 0; q < AL; ++q)
            {
                const int l = tid * 4 + q * Step;
                if (l < BM * BK)
                    *reinterpret_cast<unsigned*>(as[slot] + (l / BK) * Pitch + l % BK) = ag[q];
            }
#pragma unroll
            for (int q = 0; q < BL; ++q)
            {
                const int l = tid * 4 + q * Step, k = l / BN, n = l % BN;
                if (l < BK * BN)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        bs[slot][(n + j) * Pitch + k] = static_cast<signed char>(bg[q] >> (8 * j));
                }
            }
        };
        prefetch(0);
        publish(0);
        block_sync_lds();
        int slot = 0;
        for (int kb = 0; kb < d.k; kb += BK)
        {
            const bool next = kb + BK < d.k;
            if (next)
                prefetch(kb + BK);
#pragma unroll
            for (int ki = 0; ki < BK; ki += 32)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    av[r] = *reinterpret_cast<const V2*>(
                        as[slot] + (wm * RM * 16 + r * 16 + lane % 16) * Pitch + ki +
                        (lane / 16) * 8);
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    bv[c] = *reinterpret_cast<const V2*>(
                        bs[slot] + (wn * RN * 16 + c * 16 + lane % 16) * Pitch + ki +
                        (lane / 16) * 8);
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        WarpGemmAttributeMmacImplI8I8I32M16N16K32{}(acc[r][c], av[r], bv[c]);
                }
            }
            if (next)
            {
                publish(slot ^ 1);
                block_sync_lds();
                slot ^= 1;
            }
        }
        float sb[RN][4];
        if (d.scale_mode != 0)
        {
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    sb[c][j] = (n < d.n) ? d.scale_b[n] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
            if (m >= d.m)
                continue;
            const float sa = (d.scale_mode != 0) ? d.scale_a[m] : 0.0f;
            auto* out_row_bf16 = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
            auto* out_row_int  = static_cast<int*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    if (n < d.n)
                    {
                        if (d.scale_mode == 0)
                            out_row_int[n] = acc[r][c][j];
                        else
                            out_row_bf16[n] = bit_cast<bf16_t>(scale_elem_to_bf16(acc[r][c][j], sa, sb[c][j]));
                    }
                }
            }
        }
    }
};
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int BK = 64>
inline float launch_int8_nn_double_lds(const std::vector<Int8NNDecodeArgs>& args,
                                       const stream_config& s)
{
    return launch_int8_nn_grid<BM, BN, WM * WN * 64, Int8NNDoubleLdsPipeline<BM, BN, WM, WN, BK>>(
        args, s);
}
} // namespace ck_tile
