// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_v7_epilogue.hpp"

namespace ck_tile {
template <class T, class G, bool FullTile = false>
struct W4A16NNEpilogue
{
    using Acc = V7SmallMAccTile<G>;
    static_assert(G::kTransposeOutput);
    CK_TILE_DEVICE static T scale_output(float x, float factor)
    {
        const float scaled = x * factor;
        // The shared NN conversion preserves NaNs in the scaled result.
        return v7u_epi_detail::fp32_to<T>(scaled);
    }

    CK_TILE_DEVICE static void
    store_tile(const V7UniformTileParams& p, const T* scale, const Acc& acc)
    {
        // Reversed MMAC operands give one output column per lane per
        // N fragment. All eight rows owned by the lane share its scale.
        constexpr int waves_n = G::kBlockN / G::kWaveTileN;
        const int wave        = threadIdx.x / G::kWaveSize;
        const int lane        = threadIdx.x % G::kWaveSize;
        const int m0          = p.m_start + (wave / waves_n) * G::kWaveTileM + lane / 16;
        const int n0          = p.n_start + (wave % waves_n) * G::kWaveTileN + lane % 16;
        if(!FullTile && (m0 >= p.m || n0 >= p.n))
            return;
        float factors[G::kNTilesPerWave];
#pragma unroll
        for(int nf = 0; nf < G::kNTilesPerWave; ++nf)
        {
            const int n = n0 + 16 * nf;
            factors[nf] = type_convert<float>(scale[FullTile || n < p.n ? n : n0]);
        }

        auto* out = static_cast<T*>(p.d_ptr);
#pragma unroll
        for(int mf = 0; mf < G::kMTilesPerWave; ++mf)
#pragma unroll
            for(int c = 0; c < 4; ++c)
            {
                const int m = m0 + 16 * mf + 4 * c;
                if(FullTile || m < p.m)
                {
#pragma unroll
                    for(int nf = 0; nf < G::kNTilesPerWave; ++nf)
                    {
                        const int n = n0 + 16 * nf;
                        if(FullTile || n < p.n)
                        {
                            const auto x            = acc.v[mf * G::kNTilesPerWave + nf][c];
                            out[m * p.d_stride + n] = scale_output(x, factors[nf]);
                        }
                    }
                }
            }
    }
};

// The paired MMAC layout gives each lane a pair of adjacent columns
// in each 32-column fragment. Load their scales and store C in pairs.
template <class T, class G, bool FullTile = false>
struct W4A16NNDecodeEpilogue
{
    using AccTile = V7SmallMAccTile<G>;
    CK_TILE_DEVICE static void
    store_tile(const V7UniformTileParams& p, const T* scale, const AccTile& acc)
    {
        const int wave        = threadIdx.x / 64;
        const int lane        = threadIdx.x % 64;
        constexpr int Frags   = G::kMmacPerStage / G::kMTilesPerWave;
        constexpr int cols    = Frags * 16;
        constexpr int waves_n = G::kBlockN / cols;
        const int m0 =
            (FullTile ? p.m_start + (wave / waves_n) * G::kMTilesPerWave * 16 : 0) + lane / 16;
        const int n0 = p.n_start + (wave % waves_n) * cols + (lane & 15) * 2;
        if(!FullTile && (m0 >= p.m || n0 >= p.n))
            return;
        auto* out = static_cast<T*>(p.d_ptr);
        if constexpr(FullTile)
        {
            // Only full tiles have all lanes active here. Scale before the
            // wave check, since even a finite accumulator can yield NaN
            // (e.g. 0 * Inf). Pay for payload handling only on affected waves.
            AccTile scaled;
#pragma unroll
            for(int f = 0; f < Frags / 2; ++f)
            {
                T factors[2];
                __builtin_memcpy(factors, scale + n0 + 32 * f, sizeof(factors));
#pragma unroll
                for(int r = 0; r < G::kMTilesPerWave; ++r)
#pragma unroll
                    for(int j = 0; j < 2; ++j)
                    {
                        const int i = Frags * r + 2 * f + j;
                        scaled.v[i] = acc.v[i] * type_convert<float>(factors[j]);
                    }
            }
            // Write the column fragments of each row together, reusing its
            // base address and limiting the live output registers.
            const auto store_pairs = [&](auto check_nan) {
#pragma unroll
                for(int r = 0; r < G::kMTilesPerWave; ++r)
#pragma unroll
                    for(int c = 0; c < 4; ++c)
#pragma unroll
                        for(int f = 0; f < Frags / 2; ++f)
                        {
                            const int m   = m0 + r * 16 + c * 4;
                            const int i   = Frags * r + 2 * f;
                            const float a = scaled.v[i][c], b = scaled.v[i + 1][c];
                            const uint32_t pair = decltype(check_nan)::value
                                                      ? f32x2_to_bf16x2_rne_safe(a, b)
                                                      : f32x2_to_bf16x2_rne_no_nan(a, b);
                            __builtin_memcpy(
                                out + m * p.d_stride + n0 + 32 * f, &pair, sizeof(pair));
                        }
            };
            // The condition is uniform across the wave. Specialize both
            // loops so the common path has no per-element class checks.
            if(bf16_wave_has_nan<G::kMmacPerStage>(scaled))
                store_pairs(std::true_type{});
            else
                store_pairs(std::false_type{});
            return;
        }

#pragma unroll
        for(int f = 0; f < Frags / 2; ++f)
        {
            const int n = n0 + 32 * f;
            if(n >= p.n)
                continue;
            T factors[2];
            __builtin_memcpy(factors, scale + n, sizeof(factors));
#pragma unroll
            for(int r = 0; r < G::kMTilesPerWave; ++r)
#pragma unroll
                for(int c = 0; c < 4; ++c)
                {
                    const int m = m0 + r * 16 + c * 4;
                    if(m < p.m)
                    {
                        T pair[2];
#pragma unroll
                        for(int j = 0; j < 2; ++j)
                            pair[j] = W4A16NNEpilogue<T, G>::scale_output(
                                acc.v[Frags * r + 2 * f + j][c], type_convert<float>(factors[j]));
                        __builtin_memcpy(out + m * p.d_stride + n, pair, sizeof(pair));
                    }
                }
        }
    }
};
} // namespace ck_tile
