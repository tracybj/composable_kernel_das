// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <cstdint>

namespace ck_tile {

inline constexpr bool kInt8NNTuningComplete = true;

// Rule-based heuristic dispatch routing function.
// Selects the optimal pipeline variant dynamically based on problem dimensions
// (G, M, N, K) and scale mode, replacing the 1178-length static table lookups.
inline int select_int8_nn_variant(int g, int m, int n, int k, int scale_mode)
{
    // 1. Prefill Tier: M >= 512 (MoE Prefill phases: M in {2048, 4096, 8192, 16384})
    // Uses 256x256 large tiles with deep buffering and hardware prefetch.
    if (m >= 512)
    {
        if (k >= 6144)
        {
            if (scale_mode == 0 && n == 4096 && k == 6144 && m >= 16384)
                return 222; // v32_pf_256_w4x2_slca_nb8: case_1038 (9.356 ms, 705.1 TOPS, 0.991x BlasLt)
            return 63; // v32_pf_256_noslc_nb8: deep K buffering for long K
        }
        if (k >= 4096)
        {
            if (scale_mode == 0 && n == 4096)
                return 65; // v32_pf_256_slca_b1: case_0966 (3.458 ms, 1.022x BlasLt, +2.2% faster)
            return (scale_mode == 0 && n <= 3072) ? 58 : 63;
        }
        if (k == 2048 && n == 8192 && m >= 2048 && scale_mode == 0)
            return 234; // v32_pf_256_w4x2_slcc_b1_lds20: case_0497 (19.05 ms, 1.112x BlasLt, +10.6%), case_0498 (+7.5%)
        if (k == 2048 && n == 4096 && scale_mode == 0)
        {
            if (m >= 8192 && g >= 8)
                return 232; // v32_pf_256_w4x2_slca_b1_lds20: case_0339 (17.860 ms, 1.013x BlasLt), case_0346 (2.287 ms)
            return (g <= 4) ? 66 : 65;
        }
        if (k == 1536)
        {
            if (m >= 16384 && n <= 3072 && scale_mode == 0) return 58;
            if (scale_mode == 0 && n == 4096 && m >= 4096)
            {
                if (m >= 16384) return (g <= 8) ? 229 : 216; // v229 cr21 helps small-G (0302/0306/0294); v216 lds20 for G>=12
                if (m == 8192) return 218; // v32_pf_256_w2x4_noslc_b1_lds16: 1.015x~1.068x BlasLt across G=4..48
                return (g <= 8) ? 200 : 201; // M == 4096
            }
            return 66;
        }
        if (k == 1024 && n == 4096 && m >= 8192 && scale_mode == 0)
            return 216; // v32_pf_256_w2x4_slcc_b1_lds20: case_0138 (2.973 ms, 1.102x BlasLt, +11.2% speedup)
        if (k <= 768)
        {
            if (scale_mode == 0 && (m >= 4096 || static_cast<long long>(g) * m >= 32768))
                return 195; // v32_pf_256_slcc_b2: SLC bypass on C writeback (+3%~16% speedup across large C outputs)
            return (scale_mode == 0) ? 59 : 58;
        }
        return 58;     // v32_pf_256_noslc_b1: workhorse Ring4Deep Direct Epilogue
    }

    // 2. Mid-range Tier: M in [128, 256]
    // Uses 128x256 tile configurations.
    if (m >= 128)
    {
        // Specialized 128x128 4-slot Band=2 pipeline for unaligned K=1232, N=3072
        if (n == 3072 && k == 1232 && (g == 196 || g == 392))
            return 203; // matrix_128x128_s4_b2: case_0597 (1.3066 ms, +3.8% speedup, 1.628x BlasLt)

        // Native matrix reads with 16-byte tail masking for unaligned N
        if ((n == 1232 || n == 3072) && (g == 196 || g == 392))
            return 208; // matrix_128x128_w2x4_s4: case_0146 (0.800 ms), case_0154, case_0162 (2.554 ms, +5.4%)

        // BK=64 decode specialization for M=128, K=2048
        if (m == 128 && k == 2048 && n == 1024)
            return 72; // v32_dec_128x128x64_b1: case_0613, case_0622, case_0630, case_0638 (+15%~25% speedup)
        if (m == 128 && k == 2048 && n == 1536 && (g == 4 || g == 16))
            return 72; // v32_dec_128x128x64_b1: case_0670, case_0688 (+8%~18% speedup)

        // M=256, N=2048 short K
        if (m == 256 && n == 2048 && k == 768 && g <= 8 && scale_mode == 0)
            return 201; // v32_pf_256_w2x4_slca_b1: case_0075 (+10.5% speedup)
        if (m == 256 && n == 2048 && k == 512 && g <= 8 && scale_mode == 0)
            return 200; // v32_pf_256_w2x4_slca_b2: case_0034 (+6.3% speedup)

        if (scale_mode != 0)
        {
            // Scale=1 Mid-range tuned routes
            if (m == 256 && n == 7168 && k == 2048)
                return (g <= 8) ? 57 : 56; // case_0449 -> 57, case_0458 -> 56
            if (m == 256 && n == 4096 && k == 6144)
                return 57; // case_1025 -> 57
            if (m == 256 && n == 4096 && k == 7168)
                return (g <= 8) ? 56 : 69; // case_1095 -> 56, case_1104 -> 69
        }
        if (m == 128 && n == 2048 && k <= 768 && (scale_mode != 0 || g <= 8))
            return 67; // v32_pf_128_noslc_b1: +6.8%~+18.0% (Scale=0 G<=8), +13.2%~+36.1% (Scale=1)
        // Scale=0 Mid-range: v69 (128x256 b8) is the champion mid-range kernel across all N and K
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
            return 189; // vector_a_epilogue_slc: case_0144 (0.4128 ms, 1.042x BlasLt)
        return (g >= 392) ? 92 : 74;
    }

    // 4. Decode Tier: N=3072
    if (n == 3072)
    {
        if (g >= 392)
            return 93; // matrix_64x128_w4_pad
        if (m == 64 && k % 64 == 0)
            return (scale_mode == 0 && k == 4096 && g >= 12) ? 71 : 70; // BM64xBN128 single-CTA M-coverage for aligned K
        if (scale_mode == 0)
        {
            if (m <= 64 && k == 4096)
                return 70; // v32_dec_64x128x64_b1: case_0882, case_0883, case_0892 beat BlasLt!
        }
        else // Scale=1
        {
            if (m == 32 && k == 4096)
                return 78;  // case_0882 -> 78
            if (m <= 16 && k == 4096)
                return 70;
        }
        if (k == 3072 || (k == 1536 && (m >= 16 || g >= 16)))
            return 70; // v32_dec_64x128x64_b1: zero K-reduction, +2.5%~+30.9% over v73/v74 across M<=32, Scale=0/1
        if (m <= 16)
            return 73;
        return 74;
    }

    // 5. Decode Tier (Standard Aligned shapes: M <= 64, N % 64 == 0)
    if (scale_mode != 0) // Scale=1
    {
        if (k <= 768 && n == 2048 && m <= 16)
            return (k == 768) ? 76 : 73; // case_0010~0014, 0018~0022, 0029, 0062
        if (n == 1024 && k == 2048)
        {
            if (m == 32 && g >= 32)
                return 109; // case_0611, 0620 -> 109
            if (m == 32 && g == 16)
                return 183; // case_0628 -> v183 (0.0436 ms)
            if (m == 32 && g == 8)
                return 78;  // case_0636 -> v78
            if (m == 1 && g == 16)
                return 73;  // case_0623 -> v73
        }
        if (n == 1536 && k == 2048)
        {
            if (m == 32 && g == 8)
                return 78;  // case_0677 -> v78
            if (m == 32 && g == 16)
                return 189; // case_0668 -> v189: vector_a_epilogue_slc (0.0588 ms beats v75 0.0622 ms)
            if (m <= 16 && g == 8)
                return 76;  // case_0673~0676 -> v76
        }
        if (m <= 4)
            return 70; // v32_dec_64x128x64_b1
        if (m == 8)
            return (n >= 4096) ? 109 : 70;
        if (m <= 64)
        {
            if (m == 32 && n <= 2048)
                return 74; // v32_wp_32x128_lsu2
            return 109;    // rowcol_decode_tile4 (64x128 with StoreColumns=4)
        }
        return 70;
    }
    else // Scale=0
    {
        if (n == 1536 && k == 2048)
        {
            if (m == 32 && g == 8)
                return 78; // case_0677 (0.0332 ms)
            if (m <= 16 && g == 8)
                return 80; // case_0673..0676: v32_wp_16x64_lsu4_slcb (0.0276 ms, +24%~28% speedup)
        }
        // Scale=0: 64x128 b1 pipeline is the universal high-performing decoder
        return 70;
    }

    return 70;
}

} // namespace ck_tile
