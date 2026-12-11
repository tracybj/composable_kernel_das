// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"

namespace ck_tile {

// Simplified general rule-based dispatch selector for scaled INT8 NN -> BF16/FP16 on gfx936.
inline Int8NNInstanceId select_int8_nn_instance(int /*g*/, int m, int n, int k)
{
    using Id = Int8NNInstanceId;

    // 1. Unaligned N or K (general alignment check)
    if(n % 128 != 0 || k % 64 != 0)
    {
        if(m >= 128)
            return Id::matrix_128_pad_8wave;
        if(n % 128 != 0 && m <= 32)
            return m <= 16 ? Id::wave16_n64 : Id::wave32_vector_a;
        return Id::matrix_64_pad;
    }

    // 2. Prefill & Mid-range Tier: M >= 128
    if(m >= 256)
    {
        if(m < 512 && k <= 768)
            return Id::matrix_128x128;
        if(k >= 4096)
            return Id::prefill_n_band;
        if(k == 1536)
            return Id::prefill_slc_a;
        return Id::prefill_ring;
    }
    if(m >= 128)
        return k <= 1536 ? Id::matrix_128x128 : Id::matrix_128x256;

    // 3. Decode Tier: M < 128
    if(m == 64 && n >= 3072 && k >= 1024)
        return Id::decode_bk64_vector_store;
    if(m <= 8 && n >= 4096 && k >= 4096)
        return (k == 4096 && m <= 4) ? Id::decode32_bk64_no_priority : Id::decode_bk64;
    if(m <= 8 && (k <= 1536 || n == 4096))
        return Id::wave16_n128_three_slots_slc_b;
    if(m <= 32 && k == 2048 && (n == 1024 || n == 1536))
        return m <= 8 ? Id::decode32_bk64_no_priority
                      : (m == 32 ? Id::wave32_pair_scale_reverse_n : Id::decode_bk64_vector_store);
    if(n >= 3072 && k >= 1024)
        return Id::decode32_bk64_no_priority;
    if(m <= 16)
        return Id::wave16_n128;
    if(m == 32 && n <= 2048 && k <= 768)
        return Id::wave32_vector_a;
    return Id::decode_bk64;
}


// Rule-based dispatch selector tuned for FP8 NN -> BF16/FP16 on gfx938/gfx946 (64 CU).
inline Int8NNInstanceId select_fp8_nn_instance(int g, int m, int n, int k)
{
    using Id = Int8NNInstanceId;

    // 1. Unaligned N or K (e.g. K=1232 where k % 16 == 0 but k % 64 != 0)
    if(n % 128 != 0 || k % 64 != 0)
    {
        if(m >= 128)
            return Id::matrix_128_pad_8wave;
        if(n % 128 == 0 && k % 16 == 0)
        {
            if(m <= 16)
                return Id::wave16_n128;
            if(m == 32)
                return Id::wave32_n128_full_output;
        }
        if(n % 128 != 0 && m <= 32)
            return m <= 16 ? Id::wave16_n64 : Id::wave32_vector_a;
        return Id::matrix_64_pad;
    }

    // 2. Prefill & Mid-range Tier: M >= 128
    if(m >= 256)
    {
        if(m < 512 && k <= 768)
            return Id::matrix_128x128;
        if(k >= 4096)
            return Id::prefill_n_band;
        if(k == 1536)
            return Id::prefill_slc_a;
        return Id::prefill_ring;
    }
    if(m >= 128)
        return (k <= 768 || (g <= 16 && k <= 1536)) ? Id::matrix_128x128 : Id::matrix_128x256;

    // 3. Decode Tier: M < 128
    if(m == 64)
    {
        if(n >= 3072 && k == 1536 && g >= 16)
            return Id::decode64_bk64_two_slots_no_priority;
        if(n >= 3072 && k >= 1024)
            return Id::decode_bk64_vector_store;
        return Id::decode_bk64;
    }
    if(m == 16)
    {
        if(n >= 3072 && k >= 7168)
            return Id::decode_bk64_vector_store;
        if(n >= 3072 && k >= 1024)
            return k <= 1024 ? Id::wave16_n128 : Id::decode32_bk64_no_priority;
        return Id::wave16_n128;
    }
    if(m <= 8)
    {
        if(g <= 8 && k == 2048 && n == 4096)
            return Id::wave16_n128_three_slots_slc_b;
        if(n >= 2048 && k >= 2048)
            return (k >= 4096 && m <= 8 && n >= 4096 && g >= 48 && k != 5120)
                       ? Id::decode_bk64
                       : Id::decode32_bk64_no_priority;
        if(k <= 1536 || n == 4096)
            return Id::wave16_n128_three_slots_slc_b;
        if(k == 2048 && (n == 1024 || n == 1536))
            return Id::decode32_bk64_no_priority;
        return Id::wave16_n128;
    }
    // M == 32
    if(k == 2048 && (n == 1024 || n == 1536))
        return Id::wave32_pair_scale_reverse_n;
    if(n >= 3072 && k >= 1024)
        return Id::decode32_bk64_no_priority;
    if(n <= 2048 && k <= 768)
        return Id::wave32_vector_a;
    return Id::decode_bk64;
}

inline Int8NNInstanceId select_w8a8_nn_instance(GroupedGemmArch arch, int g, int m, int n, int k)
{
    if(arch == GroupedGemmArch::gfx938 || arch == GroupedGemmArch::gfx946)
        return select_fp8_nn_instance(g, m, n, k);
    return select_int8_nn_instance(g, m, n, k);
}

} // namespace ck_tile
