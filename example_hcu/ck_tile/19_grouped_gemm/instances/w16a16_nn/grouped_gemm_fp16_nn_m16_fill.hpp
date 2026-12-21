// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_fp16_nn_m16_short_k.hpp"

namespace ck_tile {
// Each variant isolates a different part of the short-K schedule.
template <typename Problem, int Variant>
struct Fp16M16FillProblem : Problem {};

template <int Variant>
struct Fp16M16FillGeometry : Fp16M16CompactAGeometry
{
    static_assert(Variant == 0 || Variant == 1);
    static constexpr bool kPrimeB          = Variant == 0;
    static constexpr bool kTransposeOutput = false;
    static constexpr index_t kNumStagesA   = Variant == 1 ? 3 : 2;
    static constexpr index_t kLdsBytes     = kLdsBaseA + kNumStagesA * kLdsBytesA;
    static_assert(kLdsBytes <= 32768 && kNumStagesB == 3);
};

template <typename Problem, int Variant>
struct V7S2A3BGeometryOf<Fp16M16NWavesProblem<Fp16M16FillProblem<Problem, Variant>>>
{
    using type = Fp16M16FillGeometry<Variant>;
};

template <typename Problem, int Variant>
inline constexpr bool kFp16M16FixedBStride<Fp16M16FillProblem<Problem, Variant>> = true;

template <typename AccTile>
struct Fp16M16TransposedStore : Fp16M16NWavesStore<AccTile>
{
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        // The scalar input fallback uses the original (A,B) accumulator layout.
        if(p.a_stride != p.k || p.b_stride != 2048 ||
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) != 0)
        {
            Fp16M16NWavesStore<AccTile>::store_tile(p, acc, smem);
            return;
        }
        // MMAC(B,A) gives 16 adjacent columns to each quarter-wave. No output LDS is used.
        const int lane = threadIdx.x % 64;
        const int column = p.n_start + (threadIdx.x / 64) * 32 + lane % 16;
        auto* dst = static_cast<half_t*>(p.d_ptr);
        static_for<0, 4, 1>{}([&](auto j) {
            const int row = p.m_start + lane / 16 + 4 * j;
            if(row < p.m)
                static_for<0, 2, 1>{}([&](auto n) {
                    dst[static_cast<int64_t>(row) * p.d_stride + column + 16 * n] =
                        v7u_epi_detail::fp32_to<half_t>(acc.v[n][decltype(j)::value]);
                });
        });
    }
};
} // namespace ck_tile
