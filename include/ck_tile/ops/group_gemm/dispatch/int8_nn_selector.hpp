// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <cstdlib>
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.hpp"

namespace ck_tile {

// Rule-based heuristic dispatch routing function for scaled INT8 NN -> BF16/FP16.
// Selects the optimal pipeline variant dynamically based on problem dimensions (G, M, N, K).
inline Int8NNInstanceId select_int8_nn_instance(int g, int m, int n, int k)
{
    using Id = Int8NNInstanceId;
    if (const char* env_id = std::getenv("CK_INT8_TEST_ID"))
    {
        const int v = std::atoi(env_id);
        if (v > 0)
            return static_cast<Id>(v);
    }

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
    if (wide_decode && g == 8 && m == 16 && k == 1536)
        return Id::decode32_bk64_two_slots;
    if (wide_decode && g >= 392)
        return Id::matrix_64_pad;
    if (wide_decode && (k % 64 != 0 || (k == 1536 && m <= 16 && g <= 16)))
        return m <= 16 ? Id::wave16_n128 : Id::wave32_n128;

    // 5. Decode Tier: remaining N widths
    if (m == 64)
    {
        if (g == 8 && n == 2048 && k == 512)
            return Id::decode64_bk64_two_slots;
        if ((g == 8 && n == 2048 && k == 768) ||
            (g == 64 && n == 256 && k == 512))
            return Id::decode64_bk64_two_slots_no_priority;
    }
    if (k <= 768 && n == 2048 && m <= 16)
    {
        if (k == 512)
        {
            if (g == 16)
                return Id::wave16_n64_two_slots;
            if ((g == 8 && m <= 2) || (g == 32 && m == 8))
                return Id::wave16_n128_three_slots_slc_b;
            if (g == 8 && m == 4)
                return Id::wave16_n128_three_slots;
            if (m == 16 && (g == 8 || g == 32))
                return Id::wave16_n128_aligned_slc_b;
        }
        if (k == 768 && m == 16 && (g == 4 || g == 8 || g == 16))
            return Id::wave16_n128_aligned_slc_b;
        // The narrower v76 tile supplies more CTAs for low-group K=768.
        const bool use_narrow_tile = k == 768 && (g < 4 || g > 64);
        return use_narrow_tile ? Id::wave16_n64 : Id::wave16_n128;
    }
    const bool narrow_short_k = g == 64 && n == 256 && k == 512;
    const bool wide_mid_k = (g == 4 || g == 6) && n == 4096 && k == 1536;
    if (m <= 16 && (narrow_short_k || wide_mid_k))
        return Id::wave16_n128;

    if (m == 32)
    {
        if (n == 2048 && k == 512 && g == 8)
            return Id::wave32_n128_vector_a_first;
        if (n == 2048 && k == 768 && g == 4)
            return Id::decode32_bk64_no_priority;
        const bool short_k_tile =
            n == 2048 && ((k == 512 && (g == 32 || g == 64)) ||
                          (k == 768 && (g == 8 || g == 16 || g == 32)));
        if (short_k_tile || narrow_short_k || wide_mid_k)
            return Id::wave32_n128_vector_a_full_output;
    }

    if (k == 2048 && (n == 1024 || n == 1536))
    {
        if (n == 1024)
        {
            if (g == 32 && (m <= 8 || m == 32))
                return Id::decode32_bk64;
            if (g == 16 && m == 1)
                return Id::wave16_n128_three_slots_slc_b;
            if (g == 8 && m <= 8)
                return Id::wave16_n64_two_slots;
            if ((g == 8 && (m == 16 || m == 32)) ||
                (g == 16 && (m == 8 || m == 16 || m == 32)))
                return Id::decode32_bk64_no_priority;
            if (g == 16 && m <= 2)
                return Id::wave16_n128;
        }
        if (n == 1536)
        {
            if ((g == 4 && m <= 16) || (g == 16 && (m == 8 || m == 16 || m == 32)))
                return Id::decode32_bk64;
            if (g == 4 && m == 32)
                return Id::decode32_bk64_no_priority;
        }
        if (n == 1536 && ((g == 8 && m <= 16) || (g == 16 && (m == 2 || m == 4))))
            return Id::wave16_n64;
        if (n == 1536 && g == 8 && m == 32)
            return Id::wave32_pair_scale_reverse_n;
    }
    if (g == 4 && m == 32 && n == 3072 && k == 4096)
        return Id::decode32_bk64;
    if (wide_decode || m <= 4 || m > 64 || (m == 8 && n < 4096))
        return Id::decode_bk64; // v32_dec_64x128x64_b1

    if (m == 32 && n <= 2048 && k <= 768)
    {
        if (n == 2048 && g == 16 && k == 512)
            return Id::wave32_pair_scale;
        return Id::wave32_n128; // v32_wp_32x128_lsu2: short-K <=768 beats BK64 v109
    }
    return Id::decode_bk64_vector_store;    // rowcol_decode_tile4 (64x128 with StoreColumns=4)
}

} // namespace ck_tile
