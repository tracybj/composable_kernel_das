// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_policy.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nn_problem.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// NN-only block pipeline: coalesced global vectors -> A LDS / transposed B LDS
// -> packed MMAC operands. Four waves cover a 64x64 output tile.
template <class Problem>
struct Int8NNMmacPipeline
{
    using Tile = typename Problem::Tile;
    using OutDataType = typename Problem::OutDataType;
    using InDataType  = typename Problem::ADataType;
    using AccScalar   = typename Problem::AccDataType;
    using AccVec      = ext_vector_t<AccScalar, 4>;
    static constexpr int BM = Tile::kM, BN = Tile::kN, BK = Tile::kK;
    static constexpr int WM = Tile::kWM, WN = Tile::kWN;
    static constexpr int Threads = Tile::Threads;
    static constexpr int RM = Tile::RM, RN = Tile::RN;
    static constexpr int LdsPadding = Int8NNNativeMmac::ABytesPerLane;
    static constexpr int Pitch = BK + LdsPadding;
    static constexpr int CopyBytes = sizeof(unsigned);
    static_assert(BK % Tile::kWarpK == 0 && Threads == 256);
    using V2 = ext_vector_t<int, 2>;
    using V4 = ext_vector_t<int, 4>;
    template <class ArgumentArray>
    CK_TILE_DEVICE void operator()(ArgumentArray args) const
    {
        __shared__ __align__(16) InDataType as[BM * Pitch];
        __shared__ __align__(16) InDataType bs[BN * Pitch];
        const auto d  = args[blockIdx.z];
        const int tid = threadIdx.x, lane = tid % Tile::WaveSize, wave = tid / Tile::WaveSize;
        const int mb = static_cast<int>(blockIdx.y) * BM, nb = static_cast<int>(blockIdx.x) * BN;
        const int wm = wave / WN, wn = wave % WN, kl = (lane / Tile::kWarpM) * Int8NNNativeMmac::ABytesPerLane;
        AccVec acc[RM][RN]{};
        for (int kb = 0; kb < d.k; kb += BK)
        {
            for (int l = tid * CopyBytes; l < BM * BK; l += Threads * CopyBytes)
            {
                const int row = l / BK, kk = l % BK;
                unsigned v = 0;
                if (mb + row < d.m && kb + kk + CopyBytes - 1 < d.k)
                    __builtin_memcpy(&v, d.a + static_cast<long long>(mb + row) * d.sa + kb + kk, sizeof(v));
                __builtin_memcpy(as + row * Pitch + kk, &v, sizeof(v));
            }
            for (int l = tid * CopyBytes; l < BK * BN; l += Threads * CopyBytes)
            {
                const int kk = l / BN, col = l % BN;
                unsigned v = 0;
                if (kb + kk < d.k && nb + col + CopyBytes - 1 < d.n)
                    __builtin_memcpy(&v, d.b + static_cast<long long>(kb + kk) * d.sb + nb + col, sizeof(v));
                const uint8_t b0 = static_cast<uint8_t>(v);
                const uint8_t b1 = static_cast<uint8_t>(v >> 8);
                const uint8_t b2 = static_cast<uint8_t>(v >> 16);
                const uint8_t b3 = static_cast<uint8_t>(v >> 24);
                bs[(col + 0) * Pitch + kk] = bit_cast<InDataType>(b0);
                bs[(col + 1) * Pitch + kk] = bit_cast<InDataType>(b1);
                bs[(col + 2) * Pitch + kk] = bit_cast<InDataType>(b2);
                bs[(col + 3) * Pitch + kk] = bit_cast<InDataType>(b3);
            }
            block_sync_lds();
#pragma unroll
            for (int ki = 0; ki < BK; ki += Tile::kWarpK)
            {
                V2 av[RM], bv[RN];
#pragma unroll
                for (int r = 0; r < RM; ++r)
                    __builtin_memcpy(
                        &av[r],
                        as + (wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM) * Pitch + ki + kl,
                        sizeof(V2));
#pragma unroll
                for (int c = 0; c < RN; ++c)
                    __builtin_memcpy(
                        &bv[c],
                        bs + (wn * RN * Tile::kWarpN + c * Tile::kWarpN + lane % Tile::kWarpM) * Pitch + ki + kl,
                        sizeof(V2));
#pragma unroll
                for (int r = 0; r < RM; ++r)
                {
#pragma unroll
                    for (int c = 0; c < RN; ++c)
                        w8a8_nn_mmac<InDataType, false>(acc[r][c], av[r], bv[c]);
                }
            }
            block_sync_lds();
        }
        {
            float sb[RN][Tile::AccElementsPerLane];
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                {
                    const int n = nb + wn * RN * Tile::kWarpN + c * Tile::kWarpN + lane / Tile::kWarpM + j * Tile::TransposedAccColumnStride;
                    sb[c][j] = n < d.n ? d.scale_b[n] : 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int m = mb + wm * RM * Tile::kWarpM + r * Tile::kWarpM + lane % Tile::kWarpM;
                if (m >= d.m)
                    continue;
                const float sa = d.scale_a[m];
                auto* out_row = static_cast<OutDataType*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
#pragma unroll
                    for (int j = 0; j < Tile::AccElementsPerLane; ++j)
                    {
                        const int n = nb + wn * RN * Tile::kWarpN + c * Tile::kWarpN + lane / Tile::kWarpM + j * Tile::TransposedAccColumnStride;
                        if (n < d.n)
                        {
                            out_row[n] = bit_cast<OutDataType>(scale_elem_to_u16<OutDataType>(acc[r][c][j], sa, sb[c][j]));
                        }
                    }
                }
            }
        }
    }
};

} // namespace ck_tile
