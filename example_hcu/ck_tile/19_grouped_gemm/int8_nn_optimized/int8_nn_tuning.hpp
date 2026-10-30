// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <algorithm>
#include <array>
#include <iostream>
#include <vector>

namespace ck_tile {
// Upper bound including reserved retired variant IDs.
inline constexpr int kInt8NNVariantCount = 58;
// Fixed validated configurations. Retired numeric IDs stay reserved.
// Tile parameters vary by shape; ordinary dispatch never autotunes.
inline const char* int8_nn_variant_name(int variant)
{
    switch (variant)
    {
    case 0:
        return "mmac64";
    case 1:
        return "prefetch";
    case 2:
        return "prefetch_scalar";
    case 3:
        return "prefetch128";
    case 4:
        return "prefetch_scalar128";
    case 5:
        return "compact32";
    case 6:
        return "compact64";
    case 7:
        return "compact_m16";
    case 9:
        return "vector64";
    case 14:
        return "double64";
    case 16:
        return "splitk2";
    case 17:
        return "splitk4";
    case 18:
        return "splitk8";
    case 20:
        return "splitk4_compact";
    case 25:
        return "m32_scalar4_k128";
    case 26:
        return "m32_packed4_k128";
    case 29:
        return "deep2_m32_k128";
    case 30:
        return "deep3_m16";
    case 31:
        return "deep3_m32";
    case 32:
        return "deep4_m16";
    case 33:
        return "vector_m16_k128";
    case 34:
        return "vector_m16_w4";
    case 35:
        return "splitk4_vector";
    case 36:
        return "splitk8_vector";
    case 37:
        return "splitk2_vector";
    case 41:
        return "prefill_v7_128x128_w4_b1";
    case 42:
        return "prefill_v7_128x256_w8_b4";
    case 43:
        return "prefill_v7_256x256_b1";
    case 44:
        return "prefill_v7_256x256_b2";
    case 48:
        return "prefill_epi4_256x256_v7b1";
    case 49:
        return "prefill_epi4_256x256_v7b2";
    case 54:
        return "prefill_longk_address";
    case 55:
        return "prefill_longk_overlap_full";
    case 56:
        return "prefill_longk_overlap_hoist";
    case 57:
        return "prefill_longk_sticky_hoist";
    default:
        return "invalid";
    }
}
inline float launch_int8_nn_variant(int variant,
                                    const std::vector<Int8NNDecodeArgs>& args,
                                    const stream_config& s)
{
    switch (variant)
    {
    case 1:
        return launch_int8_nn_prefetch(args, s);
    case 2:
        return launch_int8_nn_scalar_prefetch(args, s);
    case 3:
        return launch_int8_nn_prefetch_tile<128, 128, 2, 2>(args, s);
    case 4:
        return launch_int8_nn_scalar_prefetch_tile<128, 128, 2, 2>(args, s);
    case 5:
        return launch_int8_nn_scalar_prefetch_tile<16, 32, 1, 2, 32>(args, s);
    case 6:
        return launch_int8_nn_scalar_prefetch_tile<32, 64, 1, 2, 64>(args, s);
    case 7:
        return launch_int8_nn_scalar_prefetch_tile<16, 64, 1, 2, 64>(args, s);
    case 9:
        return launch_int8_nn_vector_prefetch(args, s);
    case 14:
        return launch_int8_nn_double_lds(args, s);
    case 16:
        return launch_int8_nn_splitk<2>(args, s);
    case 17:
        return launch_int8_nn_splitk<4>(args, s);
    case 18:
        return launch_int8_nn_splitk<8>(args, s);
    case 20:
        return launch_int8_nn_splitk<4, true>(args, s);
    case 25:
        return launch_int8_nn_scalar_prefetch_tile<32, 64, 2, 2, 128>(args, s);
    case 26:
        return launch_int8_nn_prefetch_tile<32, 64, 2, 2, 128>(args, s);
    case 29:
        return launch_int8_nn_deep_prefetch_tile<32, 64, 2, 2, 128, 2>(args, s);
    case 30:
        return launch_int8_nn_deep_prefetch_tile<16, 64, 1, 4, 64, 3>(args, s);
    case 31:
        return launch_int8_nn_deep_prefetch_tile<32, 64, 2, 2, 64, 3>(args, s);
    case 32:
        return launch_int8_nn_deep_prefetch_tile<16, 64, 1, 4, 64, 4>(args, s);
    case 33:
        return launch_int8_nn_vector_prefetch<16, 64, 1, 4, 128>(args, s);
    case 34:
        return launch_int8_nn_vector_prefetch<16, 64, 1, 4, 64>(args, s);
    case 35:
        return launch_int8_nn_splitk_vector<4, 16, 64, 1, 4, 64>(args, s);
    case 36:
        return launch_int8_nn_splitk_vector<8, 16, 64, 1, 4, 64>(args, s);
    case 37:
        return launch_int8_nn_splitk_vector<2, 16, 64, 1, 4, 64>(args, s);
    case 41:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 4, true, false, true, 1>(args, s);
    case 42:
        return launch_int8_nn_matrix<128, 256, 2, 4, true, 4, true, false, true, 4>(args, s);
    case 43:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1>(args, s);
    case 44:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 2>(args, s);
    case 48:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 4, 1>(
            args, s);
    case 49:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 2, false, 4, 1>(
            args, s);
    case 54:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 6>(
            args, s);
    case 55:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 3>(
            args, s);
    case 56:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 4>(
            args, s);
    case 57:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 5>(
            args, s);
    default:
        return launch_int8_nn_mmac(args, s);
    }
}
} // namespace ck_tile
