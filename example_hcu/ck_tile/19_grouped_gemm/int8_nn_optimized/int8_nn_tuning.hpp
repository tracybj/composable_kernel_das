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
    case 33:
        return "vector_m16_k128";
    case 34:
        return "vector_m16_w4";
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
    case 56:
        return "prefill_longk_overlap_hoist";
    case 57:
        return "prefill_longk_sticky_hoist";
    case 58:
        return "v32_pf_256_noslc_b1";
    case 59:
        return "v32_pf_256_noslc_b2";
    case 60:
        return "v32_pf_256_noslc_b5";
    case 61:
        return "v32_pf_256_noslc_nb4";
    case 62:
        return "v32_pf_256_slcc_nb4";
    case 63:
        return "v32_pf_256_noslc_nb8";
    case 65:
        return "v32_pf_256_slca_b1";
    case 66:
        return "v32_pf_256_slca_b2";
    case 67:
        return "v32_pf_128_noslc_b1";
    case 68:
        return "v32_dec_128x256_b1";
    case 69:
        return "v32_dec_128x256_b8";
    case 70:
        return "v32_dec_64x128x64_b1";
    case 71:
        return "v32_dec_64x128x64_b4";
    case 72:
        return "v32_dec_128x128x64_b1";
    case 73:
        return "v32_wp_16x128_lsu2";
    case 74:
        return "v32_wp_32x128_lsu2";
    case 75:
        return "v32_wp_32x64_lsu4";
    case 76:
        return "v32_wp_16x64_lsu4";
    case 77:
        return "v32_wp_16x64_lsu8";
    case 78:
        return "v32_wp_32x64_lsu4_slcb";
    case 79:
        return "v32_wp_32x64_lsu2_slcb";
    case 80:
        return "v32_wp_16x64_lsu4_slcb";
    case 81:
        return "v32_wp_32x64_lsu1_slcb";
    case 82:
        return "matrix_32x64_w2_pad";
    case 83:
        return "matrix_32x64_w2_pad_b2";
    case 84:
        return "matrix_32x64_w2_pad_b4";
    case 85:
        return "v32_wp_32x64_w2_lsu1";
    case 86:
        return "v32_wp_32x64_w2_lsu1_slcb";
    case 87:
        return "v32_wp_32x64_w2_lsu2";
    case 88:
        return "v32_wp_32x64_w2_lsu2_slcb";
    case 89:
        return "v32_wp_32x128_w4_lsu1";
    case 90:
        return "v32_wp_32x64_lsu4_b2";
    case 91:
        return "v32_wp_32x64_lsu4_b4";
    case 92:
        return "matrix_128x128_w4_pad";
    case 93:
        return "matrix_64x128_w4_pad";
    case 94:
        return "prefill_scale_sticky_b2";
    case 95:
        return "prefill_scale_sticky_b4";
    case 96:
        return "prefill_scale_prelds_overlap";
    case 97:
        return "prefill_scale_prelds_sticky";
    case 98:
        return "prefill_scale_prelds_address";
    case 109:
        return "rowcol_decode_tile4";
    case 158:
        return "probe_wp_swap_bk64_phased_wait";
    case 170:
        return "probe_wp_swap_bk64_phased_reduce32";
    case 183:
        return "scaled_wp_32x64_pair16";
    case 184:
        return "vector_a_wp_32x64_lsu4";
    case 185:
        return "v75_epilogue_pipe";
    case 186:
        return "v75_epilogue_slc";
    case 187:
        return "v75_epilogue_ptr";
    case 188:
        return "vector_a_epilogue_pipe";
    case 189:
        return "vector_a_epilogue_slc";
    case 190:
        return "v32_pf_256_slca_b3";
    case 191:
        return "v32_pf_256_slca_b4";
    case 192:
        return "v32_pf_256_slca_b8";
    case 193:
        return "v32_pf_256_slcac_b2";
    case 194:
        return "v32_pf_256_slcac_b4";
    case 195:
        return "v32_pf_256_slcc_b2";
    case 196:
        return "v32_pf_256_slcc_b4";
    case 197:
        return "v32_pf_256_slca_nb1";
    case 198:
        return "v32_pf_256_slca_nb2";
    case 199:
        return "v32_pf_256_slca_nb3";
    case 200:
        return "v32_pf_256_w2x4_slca_b2";
    case 201:
        return "v32_pf_256_w2x4_slca_b1";
    case 202:
        return "matrix_128x128_s4_b1";
    case 203:
        return "matrix_128x128_s4_b2";
    case 204:
        return "matrix_128x128_s4_b4";
    case 205:
        return "matrix_128x128_w4x2_s2";
    case 206:
        return "matrix_128x128_w2x4_s2";
    case 207:
        return "matrix_128x128_w4x2_s4";
    case 208:
        return "matrix_128x128_w2x4_s4";
    case 209:
        return "matrix_128x64_s2";
    case 210:
        return "matrix_128x64_s4";
    case 211:
        return "matrix_128x64_w4x1_s4";
    case 212:
        return "matrix_128x128_nb1";
    case 213:
        return "matrix_128x128_nb2";
    case 215:
        return "v32_pf_256_w2x4_noslc_b1_gds17";
    case 216:
        return "v32_pf_256_w2x4_slcc_b1_lds20";
    case 217:
        return "v32_pf_256_w2x4_slcc_b1_lds16";
    case 218:
        return "v32_pf_256_w2x4_noslc_b1_lds16";
    case 219:
        return "v32_pf_256_w2x4_noslc_nb4_lds16";
    case 220:
        return "v32_pf_256_w4x2_slcac_b1";
    case 221:
        return "v32_pf_256_w2x4_slcc_b1_gds17";
    case 222:
        return "v32_pf_256_w4x2_slca_nb8";
    case 223:
        return "v32_pf_256_w2x4_slcc_b2_gds17";
    case 224:
        return "v32_pf_128x256_w2x2_noslc_b1";
    case 225:
        return "v32_wp_32x128_lsu2_halfred";
    case 226:
        return "v32_wp_32x64_lsu2_halfred";
    case 227:
        return "v32_wp_32x256_w4_lsu1";
    case 228:
        return "v32_wp_16x256_w4_lsu1";
    case 229:
        return "v32_pf_256_w2x4_slcc_b1_cr21";
    case 230:
        return "v32_pf_256_w2x4_slcc_b1_blk22";
    case 231:
        return "v32_pf_256_w4x2_slca_b1_cr23";
    case 232:
        return "v32_pf_256_w4x2_slca_b1_lds20";
    case 233:
        return "v32_pf_256_w4x2_noslc_b1_lds20";
    case 234:
        return "v32_pf_256_w4x2_slcc_b1_lds20";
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
    case 5:
        return launch_int8_nn_scalar_prefetch_tile<16, 32, 1, 2, 32>(args, s);
    case 6:
        return launch_int8_nn_scalar_prefetch_tile<32, 64, 1, 2, 64>(args, s);
    case 7:
        return launch_int8_nn_scalar_prefetch_tile<16, 64, 1, 2, 64>(args, s);
    case 9:
        return launch_int8_nn_vector_prefetch(args, s);
    case 14:
        return launch_int8_nn_mmac(args, s);
    case 33:
        return launch_int8_nn_vector_prefetch<16, 64, 1, 4, 128>(args, s);
    case 34:
        return launch_int8_nn_vector_prefetch<16, 64, 1, 4, 64>(args, s);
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
    case 56:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 4>(
            args, s);
    case 57:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 2, 0, 5>(
            args, s);
    case 58:
        return launch_int8_nn_matrix<256,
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
    case 59:
        return launch_int8_nn_matrix<256,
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
                                     15>(args, s);
    case 60:
        return launch_int8_nn_matrix<256,
                                     256,
                                     4,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     5,
                                     false,
                                     0,
                                     2,
                                     15>(args, s);
    case 61:
        return launch_int8_nn_matrix<256,
                                     256,
                                     4,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     -4,
                                     false,
                                     0,
                                     2,
                                     10>(args, s);
    case 62:
        return launch_int8_nn_matrix<256,
                                     256,
                                     4,
                                     2,
                                     true,
                                     4,
                                     true,
                                     false,
                                     true,
                                     -4,
                                     false,
                                     0,
                                     2,
                                     12>(args, s);
    case 63:
        return launch_int8_nn_matrix<256,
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
    case 65:
        return launch_int8_nn_matrix<256,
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
                                     11>(args, s);
    case 66:
        return launch_int8_nn_matrix<256,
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
        return launch_int8_nn_matrix<128,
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
    case 68:
        return launch_int8_nn_matrix<128,
                                     256,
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
        return launch_int8_nn_matrix<128,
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
        return launch_int8_nn_decode_matrix64<64, 128, 2, 2, 1>(args, s);
    case 71:
        return launch_int8_nn_decode_matrix64<64, 128, 2, 2, 4>(args, s);
    case 72:
        return launch_int8_nn_decode_matrix64<128, 128, 2, 2, 1>(args, s);
    case 73:
        return launch_int8_nn_wave_private_lsu<16, 128, 2, 2, 1>(args, s);
    case 74:
        return launch_int8_nn_wave_private_lsu<32, 128, 2, 2, 1>(args, s);
    case 75:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 4, 1>(args, s);
    case 76:
        return launch_int8_nn_wave_private_lsu<16, 64, 1, 4, 1>(args, s);
    case 77:
        return launch_int8_nn_wave_private_lsu<16, 64, 1, 8, 1>(args, s);
    case 78:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 4, 1, true>(args, s);
    case 79:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 2, 1, true>(args, s);
    case 80:
        return launch_int8_nn_wave_private_lsu<16, 64, 1, 4, 1, true>(args, s);
    case 81:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 1, 1, true>(args, s);
    case 82:
        return launch_int8_nn_matrix<32, 64, 1, 2, true, 2, true, false, false, 1, true>(args, s);
    case 83:
        return launch_int8_nn_matrix<32, 64, 1, 2, true, 2, true, false, false, 2, true>(args, s);
    case 84:
        return launch_int8_nn_matrix<32, 64, 1, 2, true, 2, true, false, false, 4, true>(args, s);
    case 85:
        return launch_int8_nn_wave_private_lsu<32, 64, 2, 1, 1, false>(args, s);
    case 86:
        return launch_int8_nn_wave_private_lsu<32, 64, 2, 1, 1, true>(args, s);
    case 87:
        return launch_int8_nn_wave_private_lsu<32, 64, 2, 2, 1, false>(args, s);
    case 88:
        return launch_int8_nn_wave_private_lsu<32, 64, 2, 2, 1, true>(args, s);
    case 89:
        return launch_int8_nn_wave_private_lsu<32, 128, 4, 1, 1, false>(args, s);
    case 90:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 4, 2, false>(args, s);
    case 91:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 4, 4, false>(args, s);
    case 92:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 2, true, false, false, 1, true>(args, s);
    case 93:
        return launch_int8_nn_matrix<64, 128, 2, 2, true, 2, true, false, false, 1, true>(args, s);
    case 94:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 2, false, 2, 0, 5>(args, s);
    case 95:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 4, false, 2, 0, 5>(args, s);
    case 109:
        return launch_int8_nn_decode_matrix64<64, 128, 2, 2, 1, 4>(args, s);
    // Explicit experiments with the same phased main loop and different LDS reductions.
    case 158:
        return launch_int8_nn_wave_private_swap<2, true, 2, 2, 0, true>(args, s);
    case 170:
        return launch_int8_nn_wave_private_swap_phased_reduce32(args, s);
    case 183:
        return launch_int8_nn_scaled_pair_decode(args, s);
    case 184:
        return launch_int8_nn_vector_a_decode<false, true, true, 0>(args, s);
    case 185:
        return launch_int8_nn_vector_a_decode<false, false, false, 1>(args, s);
    case 186:
        return launch_int8_nn_vector_a_decode<false, false, false, 2>(args, s);
    case 187:
        return launch_int8_nn_vector_a_decode<false, false, false, 3>(args, s);
    case 188:
        return launch_int8_nn_vector_a_decode<false, true, false, 1>(args, s);
    case 189:
        return launch_int8_nn_vector_a_decode<false, true, false, 2>(args, s);
    case 190:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 3, false, 0, 2, 11>(args, s);
    case 191:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 4, false, 0, 2, 11>(args, s);
    case 192:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 8, false, 0, 2, 11>(args, s);
    case 193:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 2, false, 0, 2, 13>(args, s);
    case 194:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 4, false, 0, 2, 13>(args, s);
    case 195:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 2, false, 0, 2, 16>(args, s);
    case 196:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 4, false, 0, 2, 16>(args, s);
    case 197:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, -1, false, 0, 2, 11>(args, s);
    case 198:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, -2, false, 0, 2, 11>(args, s);
    case 199:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, -3, false, 0, 2, 11>(args, s);
    case 200:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 2, false, 0, 2, 11>(args, s);
    case 201:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 11>(args, s);
    case 202:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 2, true, false, false, 2, true>(args, s);
    case 203:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 2, true, false, false, 4, true>(args, s);
    case 204:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 2, true, false, false, 8, true>(args, s);
    case 205:
        return launch_int8_nn_matrix<128, 128, 4, 2, true, 2, true, false, false, 1, true>(args, s);
    case 206:
        return launch_int8_nn_matrix<128, 128, 2, 4, true, 2, true, false, false, 1, true>(args, s);
    case 207:
        return launch_int8_nn_matrix<128, 128, 4, 2, true, 2, true, false, false, 2, true>(args, s);
    case 208:
        return launch_int8_nn_matrix<128, 128, 2, 4, true, 2, true, false, false, 2, true>(args, s);
    case 209:
        return launch_int8_nn_matrix<128, 64, 2, 2, true, 2, true, false, false, 1, true>(args, s);
    case 210:
        return launch_int8_nn_matrix<128, 64, 2, 2, true, 2, true, false, false, 2, true>(args, s);
    case 211:
        return launch_int8_nn_matrix<128, 64, 4, 1, true, 2, true, false, false, 1, true>(args, s);
    case 212:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 2, true, false, false, 1, true, 2, 0, 3>(args, s);
    case 213:
        return launch_int8_nn_matrix<128, 128, 2, 2, true, 2, true, false, false, 1, true, 2, 0, 4>(args, s);
    case 215:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 15, 17>(args, s);
    case 216:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 16, 20>(args, s);
    case 217:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 16, 16>(args, s);
    case 218:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 15, 16>(args, s);
    case 219:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, -4, false, 0, 2, 15, 16>(args, s);
    case 220:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 0, 2, 13, 0>(args, s);
    case 221:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 16, 17>(args, s);
    case 222:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, -8, false, 0, 2, 11, 0>(args, s);
    case 223:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 2, false, 0, 2, 16, 17>(args, s);
    case 224:
        return launch_int8_nn_matrix<128, 256, 2, 2, true, 4, true, false, true, 1, false, 0, 2, 15, 0>(args, s);
    case 225:
        return launch_int8_nn_wave_private_lsu<32, 128, 2, 2, 1, false, HalfReductionDirectOptions>(args, s);
    case 226:
        return launch_int8_nn_wave_private_lsu<32, 64, 1, 2, 1, false, HalfReductionDirectOptions>(args, s);
    case 227:
        return launch_int8_nn_wave_private_lsu<32, 256, 4, 1, 1, false>(args, s);
    case 228:
        return launch_int8_nn_wave_private_lsu<16, 256, 4, 1, 1, false>(args, s);
    case 229:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 16, 21>(args, s);
    case 230:
        return launch_int8_nn_matrix<256, 256, 2, 4, true, 4, true, false, true, 1, false, 0, 2, 16, 22>(args, s);
    case 231:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 0, 2, 11, 23>(args, s);
    case 232:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 0, 2, 11, 20>(args, s);
    case 233:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 0, 2, 15, 20>(args, s);
    case 234:
        return launch_int8_nn_matrix<256, 256, 4, 2, true, 4, true, false, true, 1, false, 0, 2, 16, 20>(args, s);
    default:
        return launch_int8_nn_mmac(args, s);
    }

}
} // namespace ck_tile
