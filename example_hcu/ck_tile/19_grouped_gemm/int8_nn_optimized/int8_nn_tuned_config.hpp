// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <cstdint>

namespace ck_tile {

inline constexpr bool kInt8NNTuningComplete = true;

// Rule-based heuristic dispatch routing function for scaled INT8 NN -> BF16/FP16.
// Selects the optimal pipeline variant dynamically based on problem dimensions (G, M, N, K).
inline int select_int8_nn_variant(int g, int m, int n, int k)
{
    // 1. Prefill Tier: M >= 512
    if (m >= 512)
    {
        if (k >= 4096)
            return 63; // v32_pf_256_noslc_nb8: deep K buffering for long K
        if (k == 1536)
            return 66; // v32_pf_256_slca_b2
        return 58;     // v32_pf_256_noslc_b1
    }

    // 2. Mid-range Tier: M in [128, 256]
    if (m >= 128)
    {
        if (n == 3072 && k == 1232 && (g == 196 || g == 392))
            return 203; // matrix_128x128_s4_b2: handles K=1232 tail
        if ((n == 1232 || n == 3072) && (g == 196 || g == 392))
            return 208; // matrix_128x128_w2x4_s4

        if (m == 128 && k == 2048 && n == 1024)
            return 72; // v32_dec_128x128x64_b1
        if (m == 128 && k == 2048 && n == 1536 && (g == 4 || g == 16))
            return 72; // v32_dec_128x128x64_b1

        if (m == 256 && n == 7168 && k == 2048)
            return (g <= 8) ? 57 : 56;
        if (m == 256 && n == 4096 && k == 6144)
            return 57;
        if (m == 256 && n == 4096 && k == 7168)
            return (g <= 8) ? 56 : 69;
        if (m == 256 && k <= 1536)
            return (n == 2048 && g >= 32) ? 67 : 56;

        if (m == 128 && k <= 1536)
            return 67; // v32_pf_128_noslc_b1

        return 69; // v32_dec_128x256_b8
    }

    // 3. Decode Tier (Unaligned shapes: N=1232)
    if (n == 1232)
    {
        if (m <= 2)
            return 73;
        if (m <= 16)
            return 76; // v32_wp_16x64_lsu4
        if (m == 32)
            return 189; // vector_a_epilogue_slc
        return (g >= 392) ? 92 : 74;
    }

    // 4. Decode Tier: N=3072
    if (n == 3072)
    {
        if (g >= 392)
            return 93; // matrix_64x128_w4_pad
        if (k % 64 != 0 || (k == 1536 && m <= 16 && g <= 16))
            return (m <= 16) ? 73 : 74;
        return 70; // v32_dec_64x128x64_b1
    }

    // 5. Decode Tier (Standard Aligned shapes: M <= 64, N % 64 == 0)
    if (k <= 768 && n == 2048 && m <= 16)
        return (k == 768) ? 76 : 73;
    if (n == 1024 && k == 2048)
    {
        if (m == 32 && g >= 32)
            return 109;
        if (m == 32 && g == 16)
            return 183;
        if (m == 32 && g == 8)
            return 78;
        if (m == 1 && g == 16)
            return 73;
    }
    if (n == 1536 && k == 2048)
    {
        if (m == 32 && g == 8)
            return 78;
        if (m == 32 && g == 16)
            return 189;
        if (m <= 16 && g == 8)
            return 76;
    }
    if (m <= 4)
        return 70; // v32_dec_64x128x64_b1
    if (m == 8)
        return (n >= 4096) ? 109 : 70;
    if (m <= 64)
    {
        if (m == 32 && n <= 2048 && k <= 768)
            return 74; // v32_wp_32x128_lsu2: short-K <=768 beats BK64 v109
        return 109;    // rowcol_decode_tile4 (64x128 with StoreColumns=4)
    }

    return 70;
}

} // namespace ck_tile
