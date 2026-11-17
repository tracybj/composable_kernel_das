// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_kernel.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <vector>

namespace ck_tile {
// Upper bound including reserved retired variant IDs.
inline constexpr int kInt8NNVariantCount = 235;
// Fixed validated configurations. Retired numeric IDs stay reserved.
// Tile parameters vary by shape; ordinary dispatch never autotunes.
inline const char* int8_nn_variant_name(int variant)
{
    switch (variant)
    {
    case 56:
        return "prefill_longk_overlap_hoist";
    case 57:
        return "prefill_longk_sticky_hoist";
    case 58:
        return "v32_pf_256_noslc_b1";
    case 63:
        return "v32_pf_256_noslc_nb8";
    case 66:
        return "v32_pf_256_slca_b2";
    case 67:
        return "v32_pf_128_noslc_b1";
    case 69:
        return "v32_dec_128x256_b8";
    case 70:
        return "v32_dec_64x128x64_b1";
    case 72:
        return "v32_dec_128x128x64_b1";
    case 73:
        return "v32_wp_16x128_lsu2";
    case 74:
        return "v32_wp_32x128_lsu2";
    case 76:
        return "v32_wp_16x64_lsu4";
    case 78:
        return "v32_wp_32x64_lsu4_slcb";
    case 92:
        return "matrix_128x128_w4_pad";
    case 93:
        return "matrix_64x128_w4_pad";
    case 109:
        return "rowcol_decode_tile4";
    case 183:
        return "scaled_wp_32x64_pair16";
    case 189:
        return "vector_a_epilogue_slc";
    case 203:
        return "matrix_128x128_s4_b2";
    case 208:
        return "matrix_128x128_w2x4_s4";
    default:
        return "invalid";
    }

}
template <typename OutDataType = bf16_t>
inline float launch_int8_nn_variant(int variant,
                                    const std::vector<Int8NNDecodeArgs>& args,
                                    const stream_config& s)
{
    switch (variant)
    {
    case 56:
        return launch_int8_nn_matrix<OutDataType, 256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 4>(
            args, s);
    case 57:
        return launch_int8_nn_matrix<OutDataType, 256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 5>(
            args, s);
    case 58:
        return launch_int8_nn_matrix<OutDataType, 256,
                                     256,
                                     4,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     1,
                                     false,
                                     0,
                                     2,
                                     15>(args, s);
    case 63:
        return launch_int8_nn_matrix<OutDataType, 256,
                                     256,
                                     4,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     -8,
                                     false,
                                     0,
                                     2,
                                     15>(args, s);
    case 66:
        return launch_int8_nn_matrix<OutDataType, 256,
                                     256,
                                     4,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     2,
                                     false,
                                     0,
                                     2,
                                     11>(args, s);
    case 67:
        return launch_int8_nn_matrix<OutDataType, 128,
                                     128,
                                     2,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     1,
                                     false,
                                     0,
                                     2,
                                     10>(args, s);
    case 69:
        return launch_int8_nn_matrix<OutDataType, 128,
                                     256,
                                     2,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     8,
                                     false,
                                     0,
                                     2,
                                     10>(args, s);
    case 70:
        return launch_int8_nn_decode_matrix64<OutDataType, 64, 128, 2, 2, 1>(args, s);
    case 72:
        return launch_int8_nn_decode_matrix64<OutDataType, 128, 128, 2, 2, 1>(args, s);
    case 73:
        return launch_int8_nn_wave_private_lsu<OutDataType, 16, 128, 2, 2, 1>(args, s);
    case 74:
        return launch_int8_nn_wave_private_lsu<OutDataType, 32, 128, 2, 2, 1>(args, s);
    case 76:
        return launch_int8_nn_wave_private_lsu<OutDataType, 16, 64, 1, 4, 1>(args, s);
    case 78:
        return launch_int8_nn_wave_private_lsu<OutDataType, 32, 64, 1, 4, 1, true>(args, s);
    case 92:
        return launch_int8_nn_matrix<OutDataType, 128, 128, 2, 2, true, 2, true, false, false, 1, true>(args, s);
    case 93:
        return launch_int8_nn_matrix<OutDataType, 64, 128, 2, 2, true, 2, true, false, false, 1, true>(args, s);
    case 109:
        return launch_int8_nn_decode_matrix64<OutDataType, 64, 128, 2, 2, 1, 4>(args, s);
    // Explicit experiments with the same phased main loop and different LDS reductions.
    case 183:
        return launch_int8_nn_scaled_pair_decode<OutDataType>(args, s);
    case 189:
        return launch_int8_nn_vector_a_decode<OutDataType, false, true, false, 2>(args, s);
    case 203:
        return launch_int8_nn_matrix<OutDataType, 128, 128, 2, 2, true, 2, true, false, false, 4, true>(args, s);
    case 208:
        return launch_int8_nn_matrix<OutDataType, 128, 128, 2, 4, true, 2, true, false, false, 2, true>(args, s);
    default:
        return launch_int8_nn_mmac<OutDataType>(args, s);
    }

}
} // namespace ck_tile
