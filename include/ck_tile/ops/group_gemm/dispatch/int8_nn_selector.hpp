// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.hpp"

namespace ck_tile {

inline constexpr bool kInt8NNTuningComplete = true;

// Rule-based heuristic dispatch routing function for scaled INT8 NN -> BF16/FP16.
// Selects the optimal pipeline variant dynamically based on problem dimensions (G, M, N, K).
inline Int8NNInstanceId select_int8_nn_instance(int g, int m, int n, int k)
{
    using Id = Int8NNInstanceId;

    // 1. Prefill Tier: M >= 512
    if (m >= 512)
    {
        if (k >= 4096)
            return Id::prefill_n_band; // v32_pf_256_noslc_nb8: deep K buffering for long K
        if (k == 1536)
            return Id::prefill_slc_a; // v32_pf_256_slca_b2
        return Id::prefill_ring;     // v32_pf_256_noslc_b1
    }

    // 2. Mid-range Tier: 128 <= M < 512
    if (m >= 128)
    {
        if ((n == 1232 || n == 3072) && (g == 196 || g == 392))
            return (n == 3072 && k == 1232) ? Id::matrix_128_pad_band4 : Id::matrix_128_pad_8wave;

        if (m == 128 && k == 2048 &&
            (n == 1024 || (n == 1536 && (g == 4 || g == 16))))
            return Id::decode_128_bk64; // v32_dec_128x128x64_b1

        if (k <= 1536 && (m == 128 || m == 256))
            return (m == 128 || (n == 2048 && g >= 32)) ? Id::matrix_128x128 : Id::prefill_overlap;

        if (m == 256)
        {
            const bool wide_short_k = n == 7168 && k == 2048;
            if (wide_short_k || (n == 4096 && k == 6144))
                return wide_short_k && g > 8 ? Id::prefill_overlap : Id::prefill_sticky;
            if (n == 4096 && k == 7168 && g <= 8)
                return Id::prefill_overlap;
        }

        return Id::matrix_128x256; // v32_dec_128x256_b8
    }

    // 3. Decode Tier (Unaligned shapes: N=1232)
    if (n == 1232)
    {
        if (m <= 2)
            return Id::wave16_n128;
        if (m <= 16)
            return Id::wave16_n64; // v32_wp_16x64_lsu4
        if (m == 32)
            return Id::wave32_vector_a; // vector_a_epilogue_slc
        return (g >= 392) ? Id::matrix_128_pad : Id::wave32_n128;
    }

    // N=3072 shares the BK64 default, with two exceptions.
    const bool wide_decode = n == 3072;
    if (wide_decode && g >= 392)
        return Id::matrix_64_pad;
    if (wide_decode && (k % 64 != 0 || (k == 1536 && m <= 16 && g <= 16)))
        return m <= 16 ? Id::wave16_n128 : Id::wave32_n128;

    // 5. Decode Tier: remaining N widths
    if (k <= 768 && n == 2048 && m <= 16)
    {
        // The narrower v76 tile supplies more CTAs for low-group K=768.
        const bool use_narrow_tile = k == 768 && (g < 4 || g > 64);
        return use_narrow_tile ? Id::wave16_n64 : Id::wave16_n128;
    }
    if (k == 2048 && (n == 1024 || n == 1536))
    {
        if (m == 32 && (g == 8 || g == 16))
            return g == 8 ? Id::wave32_n64_slc_b : Id::wave32_pair_scale;
        if (n == 1024 && m == 1 && g == 16)
            return Id::wave16_n128;
        if (n == 1536 && m <= 16 && g == 8)
            return Id::wave16_n64;
    }
    if (wide_decode || m <= 4 || m > 64 || (m == 8 && n < 4096))
        return Id::decode_bk64; // v32_dec_64x128x64_b1

    if (m == 32 && n <= 2048 && k <= 768)
        return Id::wave32_n128; // v32_wp_32x128_lsu2: short-K <=768 beats BK64 v109
    return Id::decode_bk64_vector_store;    // rowcol_decode_tile4 (64x128 with StoreColumns=4)
}

} // namespace ck_tile
