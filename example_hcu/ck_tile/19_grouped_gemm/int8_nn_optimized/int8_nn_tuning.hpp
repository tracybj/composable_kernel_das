// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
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
    {
        using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
        using Config = Int8NNMatrixOptions<true, 1, false,
                                          Int8NNMatrixSchedule::OverlapHoist,
                                          Int8NNMatrixWriteback::Shuffle2>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 57:
    {
        using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
        using Config = Int8NNMatrixOptions<true, 1, false,
                                          Int8NNMatrixSchedule::StickyHoist,
                                          Int8NNMatrixWriteback::Shuffle2>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 58:
    {
        using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
        using Config = Int8NNMatrixOptions<true, 1, false,
                                          Int8NNMatrixSchedule::Ring4,
                                          Int8NNMatrixWriteback::RingCompatible>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 63:
    {
        using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
        using Config = Int8NNMatrixOptions<true, -8, false,
                                          Int8NNMatrixSchedule::Ring4,
                                          Int8NNMatrixWriteback::RingCompatible>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 66:
    {
        using Tile = Int8NNTileShape<256, 256, 32, 4, 2>;
        using Config = Int8NNMatrixOptions<true, 2, false,
                                          Int8NNMatrixSchedule::Ring4SlcA,
                                          Int8NNMatrixWriteback::RingCompatible>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 67:
    {
        using Tile = Int8NNTileShape<128, 128, 32, 2, 2>;
        using Config = Int8NNMatrixOptions<true, 1, false,
                                          Int8NNMatrixSchedule::Ring4Priority,
                                          Int8NNMatrixWriteback::RingCompatible>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 69:
    {
        using Tile = Int8NNTileShape<128, 256, 32, 2, 2>;
        using Config = Int8NNMatrixOptions<true, 8, false,
                                          Int8NNMatrixSchedule::Ring4Priority,
                                          Int8NNMatrixWriteback::RingCompatible>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 70:
    {
        using Tile = Int8NNTileShape<64, 128, 64, 2, 2>;
        using Config = Int8NNDecode64Options<1, 0>;
        return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 72:
    {
        using Tile = Int8NNTileShape<128, 128, 64, 2, 2>;
        using Config = Int8NNDecode64Options<1, 0>;
        return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 73:
        return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 16, 128, 2, 2, 1>>(args, s);
    case 74:
        return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 32, 128, 2, 2, 1>>(args, s);
    case 76:
        return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 16, 64, 1, 4, 1>>(args, s);
    case 78:
        return launch_int8_nn_wave_private_lsu<Int8NNWaveInstance<OutDataType, 32, 64, 1, 4, 1, true>>(args, s);
    case 92:
    {
        using Tile = Int8NNTileShape<128, 128, 32, 2, 2>;
        using Config = Int8NNMatrixOptions<false, 1, true,
                                          Int8NNMatrixSchedule::Standard,
                                          Int8NNMatrixWriteback::Shuffle2>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 93:
    {
        using Tile = Int8NNTileShape<64, 128, 32, 2, 2>;
        using Config = Int8NNMatrixOptions<false, 1, true,
                                          Int8NNMatrixSchedule::Standard,
                                          Int8NNMatrixWriteback::Shuffle2>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 109:
    {
        using Tile = Int8NNTileShape<64, 128, 64, 2, 2>;
        using Config = Int8NNDecode64Options<1, 4>;
        return launch_int8_nn_decode_matrix64<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    // Explicit experiments with the same phased main loop and different LDS reductions.
    case 183:
        return launch_int8_nn_scaled_pair_decode<OutDataType>(args, s);
    case 189:
        return launch_int8_nn_vector_a_decode<OutDataType, false, true, false, 2>(args, s);
    case 203:
    {
        using Tile = Int8NNTileShape<128, 128, 32, 2, 2>;
        using Config = Int8NNMatrixOptions<false, 4, true,
                                          Int8NNMatrixSchedule::Standard,
                                          Int8NNMatrixWriteback::Shuffle2>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    case 208:
    {
        using Tile = Int8NNTileShape<128, 128, 32, 2, 4>;
        using Config = Int8NNMatrixOptions<false, 2, true,
                                          Int8NNMatrixSchedule::Standard,
                                          Int8NNMatrixWriteback::Shuffle2>;
        return launch_int8_nn_matrix<Int8NNProblem<Tile, OutDataType, Config>>(args, s);
    }
    default:
        return launch_int8_nn_mmac<OutDataType>(args, s);
    }

}
} // namespace ck_tile
