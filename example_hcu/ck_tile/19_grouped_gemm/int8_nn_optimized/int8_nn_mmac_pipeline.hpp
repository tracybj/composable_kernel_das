// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_types.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

namespace ck_tile {
// NN-only block pipeline: coalesced global vectors -> A LDS / transposed B LDS
// -> packed MMAC operands. Four waves cover a 64x64 output tile.
template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
struct Int8NNMmacPipeline
{
    static constexpr int BK = KB, Pitch = KB + 8;
    static constexpr int RM = BM / (WM * 16), RN = BN / (WN * 16);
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
        for (int kb = 0; kb < d.k; kb += BK)
        {
for (int l = tid * 4; l < BM * BK; l += 256 * 4)
            {
                const int row = l / BK, kk = l % BK;
                unsigned v = 0;
                if (mb + row < d.m && kb + kk + 3 < d.k)
                    v = *reinterpret_cast<const unsigned*>(
                        d.a + static_cast<long long>(mb + row) * d.sa + kb + kk);
                *reinterpret_cast<unsigned*>(as + row * Pitch + kk) = v;
            }
for (int l = tid * 4; l < BK * BN; l += 256 * 4)
            {
                const int kk = l / BN, col = l % BN;
                unsigned v = 0;
                if (kb + kk < d.k && nb + col + 3 < d.n)
                    v = *reinterpret_cast<const unsigned*>(
                        d.b + static_cast<long long>(kb + kk) * d.sb + nb + col);
                bs[(col + 0) * Pitch + kk] = static_cast<signed char>(v);
                bs[(col + 1) * Pitch + kk] = static_cast<signed char>(v >> 8);
                bs[(col + 2) * Pitch + kk] = static_cast<signed char>(v >> 16);
                bs[(col + 3) * Pitch + kk] = static_cast<signed char>(v >> 24);
            }
            block_sync_lds();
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
        if (d.scale_mode == 0)
        {
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                        if (m < d.m && n < d.n)
                            static_cast<int*>(d.c)[static_cast<long long>(m) * d.sc + n] = acc[r][c][j];
                    }
                }
            }
        }
        else
        {
            float sb[RN][4];
#pragma unroll
            for (int c = 0; c < RN; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                    sb[c][j] = n < d.n ? d.scale_b[n] : 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < RM; ++r)
            {
                const int m = mb + wm * RM * 16 + r * 16 + lane % 16;
                if (m >= d.m)
                    continue;
                const float sa = d.scale_a[m];
                auto* out_row = static_cast<bf16_t*>(d.c) + static_cast<long long>(m) * d.sc;
#pragma unroll
                for (int c = 0; c < RN; ++c)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        const int n = nb + wn * RN * 16 + c * 16 + lane / 16 + j * 4;
                        if (n < d.n)
                        {
                            out_row[n] = bit_cast<bf16_t>(scale_elem_to_bf16(acc[r][c][j], sa, sb[c][j]));
                        }
                    }
                }
            }
        }
    }
};

template <int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
inline float launch_int8_nn_mmac_tile(const std::vector<Int8NNDecodeArgs>& args,
                                      const stream_config& s)
{
    return launch_int8_nn_grid<BM, BN, 256, Int8NNMmacPipeline<BM, BN, WM, WN, KB>>(args, s);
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
inline float launch_int8_nn_mmac(const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    return launch_int8_nn_mmac_tile<CK_INT8_NN_BM,
                                    CK_INT8_NN_BN,
                                    CK_INT8_NN_WM,
                                    CK_INT8_NN_WN,
                                    CK_INT8_NN_BK>(args, s);
}
} // namespace ck_tile
