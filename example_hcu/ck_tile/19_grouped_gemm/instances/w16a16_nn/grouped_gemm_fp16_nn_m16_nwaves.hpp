// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile {
template <typename Problem>
struct Fp16M16NWavesProblem : Problem {};

// Retain the two A slots, three B slots and per-wave global load addresses of 7102.
// All four consumers use the same 16 A rows and disjoint 32-column B panels.
struct Fp16M16NWavesGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr index_t kBlockM        = 16;
    static constexpr index_t kWaveTileM     = kBlockM;
    static constexpr index_t kWaveTileN     = kBlockN / kWaves;
    static constexpr index_t kMTilesPerWave = kWaveTileM / 16;
    static constexpr index_t kNTilesPerWave = kWaveTileN / 16;
    static constexpr index_t kMmacPerStage  = kMTilesPerWave * kNTilesPerWave;
    static constexpr index_t kReadsPerStage = kMTilesPerWave + kNTilesPerWave;
};

template <typename Problem>
struct V7S2A3BGeometryOf<Fp16M16NWavesProblem<Problem>> { using type = Fp16M16NWavesGeometry; };

template <typename Problem>
struct Fp16M16SingleAWaveProblem : Problem {};

struct Fp16M16CompactAGeometry : Fp16M16NWavesGeometry
{
    static constexpr bool kSingleAWave     = true;
    static constexpr index_t kLdsBytesA    = kBlockM * kStageK * sizeof(half_t);
    static constexpr index_t kLdsBaseB     = 0;
    static constexpr index_t kLdsBaseA     = kNumStagesB * kLdsBytesB;
    static constexpr index_t kLdsBytes     = kLdsBaseA + kNumStagesA * kLdsBytesA;

    // After the final CTA barrier, some waves may start the 4 KiB output
    // staging while others are still reading the last two K32 panels.
    static constexpr index_t kStages = 768 / kStageK;
    static constexpr index_t kStoreBytes = kBlockM * kBlockN * sizeof(half_t);
    static_assert(kLdsBaseA >= kStoreBytes &&
                  (kStages - 2) % kNumStagesB * kLdsBytesB >= kStoreBytes &&
                  (kStages - 1) % kNumStagesB * kLdsBytesB >= kStoreBytes);
};

template <typename Problem>
struct V7S2A3BGeometryOf<Fp16M16NWavesProblem<Fp16M16SingleAWaveProblem<Problem>>>
{
    using type = Fp16M16CompactAGeometry;
};

template <typename Problem>
struct Fp16M16FixedBStrideProblem : Problem {};

template <typename>
inline constexpr bool kFp16M16FixedBStride = false;

template <typename Problem>
inline constexpr bool kFp16M16FixedBStride<Fp16M16FixedBStrideProblem<Problem>> = true;

template <typename Problem, int FixedStages>
struct Fp16M16NWavesSchedule : Bf16NNScheduleV7SmallMK32S2A3B<Fp16M16NWavesProblem<Problem>, false, FixedStages>
{
    using Base = Bf16NNScheduleV7SmallMK32S2A3B<Fp16M16NWavesProblem<Problem>, false, FixedStages>;
    using typename Base::AccTile;
    using typename Base::G;

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        if(p.a_stride == p.k && p.b_stride == (kFp16M16FixedBStride<Problem> ? 2048 : p.n) &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) == 0)
        {
            if constexpr(kFp16M16FixedBStride<Problem>)
            {
                auto dense = p;
                dense.b_stride = 2048;
                Base::run_tile(dense, acc, smem);
            }
            else
                Base::run_tile(p, acc, smem);
            return;
        }
        // Arbitrary row pitches and half-aligned subviews cannot use the dense SRDs.
        // Pack the same four K values per lane for the same hardware matrix operation.
        const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
        const int row = p.m_start + lane % 16;
        const int col = p.n_start + wave * G::kWaveTileN + lane % 16;
        const auto* a = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b = static_cast<const uint16_t*>(p.b_ptr);
        acc = {};
        for(int base = 0; base < p.k; base += 16)
        {
            const int k = base + 4 * (lane / 16);
            v7u::vec4_bf16 av{};
            if(row < p.m)
                __builtin_memcpy(&av, a + static_cast<int64_t>(row) * p.a_stride + k, sizeof(av));
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                v7u::vec4_bf16 bv;
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[decltype(j)::value] = b[static_cast<int64_t>(k + j) * p.b_stride + col + 16 * n];
                });
                acc.v[n] = v7u::mmac_w16<half_t>(av, bv, acc.v[n]);
            });
        }
    }
};

template <typename AccTile>
struct Fp16M16NWavesStore : GroupedGemmV7SmallMStoreEpilogue<half_t, AccTile, Fp16M16NWavesGeometry>
{
    using Base = GroupedGemmV7SmallMStoreEpilogue<half_t, AccTile, Fp16M16NWavesGeometry>;
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        if(p.d_stride == p.n && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
        {
            Base::store_tile(p, acc, smem);
            return;
        }
        const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
        const int row = p.m_start + lane % 16;
        if(row < p.m)
        {
            auto* dest = static_cast<half_t*>(p.d_ptr) + static_cast<int64_t>(row) * p.d_stride +
                         p.n_start + wave * Fp16M16NWavesGeometry::kWaveTileN + lane / 16;
            static_for<0, Fp16M16NWavesGeometry::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    dest[n * 16 + j * 4] = v7u_epi_detail::fp32_to<half_t>(acc.v[n][decltype(j)::value]);
                });
            });
        }
    }
};
} // namespace ck_tile
