// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_ids.hpp"

namespace ck_tile::w4a8_nt_tuning {

using Instance = W4a8NtInstanceKey;

// Dense BF16/FP16 on gfx936 with 80 CUs. Each K bucket contains disjoint
// rectangles in (M, total 128-column tiles). A masked kernel can share
// one row across multiple M values. Unmeasured gaps use the normal selector.
struct DecodeGridRange
{
    int k;
    int min_m;
    int max_m;
    int min_tiles;
    int max_tiles;
    Instance instance;
    int min_n = 0;
    // Retain the tuned short-row kernel below the masked tile's N threshold.
    Instance narrow_instance = Instance::none;
};

inline constexpr DecodeGridRange dense_decode_grids[] = {
    // K = 512
    { 512,   1,  16,  256,  512, Instance::WideB_M16W2_BK256_DirectB_Slc},
    { 512,  16,  16,   64,  255, Instance::WideB_M16W2_N1_BK256_DirectB},
    { 512,  16,  16,  641, 3072, Instance::WideB_M16W2_BK256_P2},
    { 512,  32,  32,  128, 1024, Instance::WideB_M32W4_BK256_P2_Slc},
    { 512,  64,  64,  128,  256, Instance::WideB_M64W8_N1_BK256_DirectB_Slc},
    { 512,  64,  64,  512, 1023, Instance::WideB_M64W4_Ring2_F4},
    { 512,  64,  64, 1024, 1024, Instance::WideB_M64W4_BK256_BO5_SlcC_S4},
    { 512, 128, 128,  128,  128, Instance::WideB_M64W4_BK256_BO1},
    { 512, 128, 128,  256, 1024, Instance::WideB_M64W4_BK256_BO5_Swz},
    // K = 768
    { 768,   1,  16,  256,  512, Instance::WideB_M16W2_BK256_DirectB_Slc},
    { 768,  16,  16,   64,  255, Instance::WideB_M16W2_N1_BK256_DirectB},
    { 768,  32,  32,  128,  384, Instance::WideB_M32W4_BK256_DirectB_Slc},
    { 768,  32,  32,  385, 3072, Instance::WideB_M32W4_BK256_P3},
    { 768,  64,  64,  128,  256, Instance::WideB_M64W8_N1_BK256_DirectB_Slc},
    { 768,  64,  64,  512,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    { 768, 128, 128,  128,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    // K = 1024
    {1024,  16,  16,  128, 4096, Instance::WideB_M16W4_BK512_P2},
    {1024,  64,  64,  512,  512, Instance::WideB_M64W4_BK256_DirectB_F4, 1024,
     Instance::WideB_M64W4_BK256_BO5_Swz},
    {1024,  64,  64,  513, 1919, Instance::WideB_M64W4_BK256_DirectB_F4, 1024,
     Instance::WideB_M64W4_Sub256_BO5_Swz},
    {1024,  64,  64, 2048, 4096, Instance::WideB_M64W4_Sub256_F2, 2048,
     Instance::WideB_M64W4_Sub256_BO5_Swz},
    {1024, 128, 128,  512,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    // K = 1536
    {1536,   1,   1, 1536, 1536, Instance::CompactM2_N2_K256},
    {1536,   1,  15,  128,  384, Instance::WideB_M16W4_N1_Sub256_DirectB_Slc},
    {1536,  16,  16,  128,  640, Instance::WideB_M16W4_BK512_P3_Slc},
    {1536,  16,  16,  641, 3072, Instance::WideB_M16W4_BK512_P3},
    {1536,  32,  32,  128,  256, Instance::WideB_M32W4_N1_DirectB_Slc},
    {1536,  32,  32,  512,  512, Instance::WideB_M32W4_N1_Sub256_Swz},
    {1536,  32,  32, 1024, 1536, Instance::WideB_M32W4_N1_Sub256_Swz},
    {1536,  64,  64,  192,  192, Instance::WideB_M64W4_N1_Ring2_F12},
    {1536,  64,  64,  256,  256, Instance::WideB_M64W4_BK256_BO1},
    {1536,  64,  64,  384,  767, Instance::WideB_M64W4_BO5},
    {1536,  64,  64,  768, 1024, Instance::WideB_M64W4_LdsPair_F3},
    {1536,  64,  64, 1025, 2048, Instance::WideB_M64W4_Sub256_F3},
    {1536, 128, 128,  256,  256, Instance::WaspM128N256ShortFk1536},
    {1536, 128, 128,  384,  512, Instance::WideB_M128W4_Ring2_F12, 3072},
    {1536, 128, 128,  768, 1536, Instance::WideB_M128W8_Ring2_F12, 3072},
    // K = 2048
    {2048,   1,  15,   96,  384, Instance::WideB_M16W4_N1_Sub256_DirectB_Slc},
    {2048,   1,   4,  385,  640, Instance::WideB_M16W2K2_BK512_P2_Slc},
    {2048,   8,   8,  385, 8192, Instance::CompactM8_N2_K256},
    {2048,  16,  16,   48,  384, Instance::WideB_M16W4_BK512_P4_Slc},
    {2048,  16,  16,  385,  608, Instance::WideB_M16W2K2_FullA_P2_Slc},
    {2048,  16,  16,  609,  832, Instance::WideB_M16W2K2_FullA_P2},
    {2048,  16,  16,  896, 8192, Instance::WideB_M16W4_N1_BO1},
    {2048,  32,  32,   64,  256, Instance::WideB_M32W4_N1_DirectB_Slc},
    {2048,  32,  32,  368,  400, Instance::WideB_M32W4_BO1},
    {2048,  32,  32,  416,  448, Instance::WideB_M32W4_OverlapB},
    {2048,  32,  32,  449, 2048, Instance::WideB_M32W4_N1_Sub256_Swz},
    {2048,  32,  32, 8192, 8192, Instance::WideB_M32W4_N1_BO1},
    {2048,  64,  64,   96,   96, Instance::WideB_M32W4_N1_BO1},
    {2048,  64,  64,  256,  256, Instance::WideB_M64W4_BO1_EB2},
    {2048,  64,  64,  384,  384, Instance::WideB_M64W4_BO5},
    {2048,  64,  64,  896, 5376, Instance::WideB_M64W4_Sub256_BO5_Swz, 2048,
     Instance::WideB_M64W4_Sub256_BO5_Swz},
    {2048, 128, 128,  192,  192, Instance::WideB_M64W4_BO5},
    {2048, 128, 128,  384,  384, Instance::WideB_M128W4_BO5_EB2_Swz},
    {2048, 128, 128,  448,  448, Instance::WideB_M128W4_N4_BK256},
    {2048, 128, 128, 2048, 2048, Instance::WideB_M128W4_BO5_EB2_Swz},
    // K = 2304
    {2304,   1,   8,  192,  640, Instance::WideB_M16W2K3_BK256_P3_Slc},
    {2304,   1,   2,  641, 3840, Instance::CompactM2_N2_K256_P9},
    {2304,   4,   4,  641, 3840, Instance::CompactM4_N2_K256_P9},
    {2304,   8,   8, 1920, 3840, Instance::CompactM8_N4_K256_P9},
    // K = 3072
    {3072,   1,   2,  256, 8192, Instance::CompactM2_N2_K512_DirectB},
    {3072,   2,  15,  128,  192, Instance::WideB_M16W4_N1_Sub256_DirectB_Slc},
    {3072,   3,  15,  256,  384, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {3072,   3,   4,  385, 1024, Instance::WaveKParts_M16N2_K3_S2},
    {3072,   4,   4, 1025, 1568, Instance::WaveKParts_M16N2_K3_S2},
    {3072,   8,   8,  385, 6272, Instance::CompactM8_N2_K256_P12},
    {3072,  16,  16,  128,  383, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {3072,  16,  16,  384,  512, Instance::WideB_M16W7_N1_Sub256_Slc, 2048,
     Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {3072,  16,  16,  664,  680, Instance::WideB_M16W7_N1_Sub256, 2048,
     Instance::WideB_M16W4_N1_BO1},
    {3072,  32,  32,   96,  192, Instance::WideB_M32W4_N1_DirectB_Slc},
    {3072,  32,  32,  288,  319, Instance::WideB_M32W4_BO1, 1024},
    {3072,  32,  32,  320,  512, Instance::WideB_M32W4_BO1, 1024,
     Instance::WideB_M32W4_N1_BO1},
    {3072,  32,  32,  672,  672, Instance::WideB_M32W4_BatchXpose},
    {3072,  32,  32,  768,  784, Instance::WideB_M32W4_Sub256_BO1},
    {3072,  32,  32, 1344, 1344, Instance::WideB_M32W4_N1_BO1},
    {3072,  32,  32, 1536, 6272, Instance::WideB_M32W4_Sub256_BO1},
    {3072,  64,  64,  384,  384, Instance::WideB_M64W4_BO5},
    {3072,  64,  64,  672, 1568, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {3072, 128, 128,  768,  784, Instance::WideB_M128W4_BO5_EB2_Swz},
    {3072, 128, 128, 1536, 1536, Instance::WideB_M128W8_BO5_EB2_Swz},
    // K = 3584
    {3584,   1,   2,  256, 8192, Instance::CompactM2_N2_K512_DirectB},
    {3584,   8,   8, 1344, 5376, Instance::CompactM8_N4_K512},
    {3584,  32,  32, 1344, 5376, Instance::WideB_M32W4_Sub256_BO1},
    {3584,  64,  64,  896, 3072, Instance::WideB_M64W4_Sub256_LdsPrefetch},
    {3584, 128, 128, 1344, 1344, Instance::WideB_M128W4_BO5_EB2_Swz},
    // K = 4096
    {4096,   1,   2, 1025, 8192, Instance::CompactM2_N2_K512_DirectB},
    {4096,   1,   8,   96,  191, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {4096,   1,   8,  192, 1024, Instance::WaveKParts_M16N2_K4_S2},
    {4096,   9,  15,   96,  384, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {4096,  16,  16,   96,  384, Instance::WideB_M16W2K2_FullA_P4_Slc},
    {4096,  16,  16,  385, 2048, Instance::WideB_M16W2K2_N1_DirectB},
    {4096,  32,  32,   96,  191, Instance::WideB_M32W4_N1_DirectB_Slc},
    {4096,  32,  32,  192,  240, Instance::WideB_M32W5_N1_Slc},
    {4096,  32,  32,  256,  256, Instance::WideB_M32W4_N1_BO13_E2_SlcC_S1, 4096},
    {4096,  32,  32,  288,  288, Instance::WideB_M32W4_N1_BO13_E2_SlcC_S4, 3072},
    {4096,  32,  32,  336,  384, Instance::WideB_M32W4_LdsB_E2},
    {4096,  32,  32,  512,  512, Instance::WideB_M32W4_BO1_EB2},
    // Keep the previous route between the two measured occupancy bands.
    {4096,  32,  32, 1024, 1040, Instance::WideB_M32W4_LdsB_E2},
    {4096,  32,  32, 1128, 1152, Instance::WideB_M32W4_LdsB_E2},
    {4096,  64,  64,   96,   96, Instance::WideB_M32W4_N1_BO1},
    {4096,  64,  64,  144,  144, Instance::WideB_M64W4_Sub256_BO1},
    {4096,  64,  64,  256,  256, Instance::WideB_M64W8_N2_BO13_Half_SlcC_S3, 4096,
     Instance::WideB_M64W8_OverlapB_Half},
    {4096,  64,  64,  384,  384, Instance::WideB_M64W4_BO5},
    {4096,  64,  64, 1024, 1024, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {4096,  64,  64, 1536, 3072, Instance::WideB_M64W4_Sub256_LdsPrefetch, 2048},
    {4096, 128, 128, 2048, 2048, Instance::WideB_M128W8_Sub256_DirectB},
    // K = 5120
    {5120,   1,   4,  192,  960, Instance::WaveKParts_M16N2_K5_S2},
    {5120,   5,   7,  384,  448, Instance::WaveKParts_M16N2_K5_S2},
    {5120,   8,   8,  384,  431, Instance::WaveKParts_M16N2_K5_S2},
    {5120,   8,   8,  432,  432, Instance::WideB_M16W6_N1_BO1_MaskM_SlcC, 2048,
     Instance::WaveKParts_M16N2_K5_S2},
    {5120,   8,   8,  433,  448, Instance::WaveKParts_M16N2_K5_S2},
    {5120,  16,  16,  432,  432, Instance::WideB_M16W6_N1_BO1_SlcC, 2048},
    {5120,   5,   8,  768,  896, Instance::WideB_M16W2K2_Pair8_Slc},
    {5120,   1,   8, 1728, 3456, Instance::WideB_M16W2K2_Pair8_Slc},
    {5120,  16,  16,  848,  880, Instance::WideB_M16W2K2_Pair16, 2048},
    {5120,  16,  16,  881, 3455, Instance::WideB_M16W2K2_Sub256_BO1},
    {5120,  16,  16, 3456, 3456, Instance::WideB_M16W4_Sub256_BO1},
    // K = 6144
    {6144,   1,   8,  192,  512, Instance::WaveKParts_M16N2_K4_S3},
    {6144,   1,   2,  513, 1024, Instance::WaveKParts_M16N2_K4_S3},
    {6144,   1,   2, 1025, 2048, Instance::WideB_M16W2K2_Pair8_Slc},
    {6144,   4,   4,  513, 2048, Instance::CompactM4_N4_K512},
    {6144,   9,  15,  224,  288, Instance::WideB_M16W2K2_Sub256_Slc},
    {6144,  16,  16,  224,  239, Instance::WideB_M16W2K2_Sub256_Slc},
    {6144,  16,  16,  265,  288, Instance::WideB_M16W2K2_Sub256_Slc},
    {6144,  16,  16,  240,  264, Instance::WideB_M16W7_N1_BO1_SlcC, 2048,
     Instance::WideB_M16W2K2_Sub256_Slc},
    {6144,  16,  16,  496,  520, Instance::WideB_M16W7_N1_Sub256, 2048},
    {6144,  16,  16,  568,  584, Instance::WideB_M16W4_Sub256_BO1, 2048},
    {6144,  32,  32,  256,  256, Instance::WideB_M32W4_N1_BO1_E3_SlcC_S1, 4096},
    {6144,  32,  32,  336,  384, Instance::WideB_M32W4_LdsB_E4},
    {6144,  32,  32,  496,  511, Instance::WideB_M32W7_N2_Sub128, 2048},
    {6144,  32,  32,  512,  512, Instance::WideB_M32W6_N1_BO1_SlcC_S1, 2048},
    {6144,  32,  32,  513,  544, Instance::WideB_M32W4_LdsB_E4, 2048},
    {6144,  32,  32, 1024, 1024, Instance::WideB_M32W4_LdsB_E4},
    {6144,  32,  32, 2048, 2048, Instance::WideB_M32W4_LdsB_E4},
    {6144,  64,  64,  256,  256, Instance::WideB_M64W8_N2_BO13_Half_SlcC_S3, 4096,
     Instance::WideB_M64W8_OverlapB_Half},
    {6144,  64,  64, 1024, 1024, Instance::WideB_M64W4_Sub256_BO1},
    {6144,  64,  64, 1120, 2048, Instance::WideB_M64W4_OverlapB_Half},
    {6144,  64,  64, 2049, 4096, Instance::WideB_M64W8_Sub256_BO5_Swz},
    // K = 7168
    {7168,   1,   1, 1537, 3072, Instance::WideB_M16W2K2_Pair8_Slc},
    {7168,   1,   2,  769, 1536, Instance::WideB_M16W2K2_Pair8_Slc},
    {7168,   1,   4,  417,  479, Instance::WideB_M16W2K2_Pair8_Slc},
    {7168,   1,   8,  480,  608, Instance::WaveKParts_M16N2_K7_S2},
    {7168,   1,   4,  609,  768, Instance::WideB_M16W2K2_Pair8_Slc},
    {7168,   1,   7,  192,  336, Instance::WaveKParts_M16N2_K7_S2},
    {7168,   8,   8,  192,  255, Instance::WaveKParts_M16N2_K7_S2},
    {7168,   8,   8,  256,  256, Instance::WideB_M16W7_N1_BO1_MaskM_SlcC, 2048,
     Instance::WaveKParts_M16N2_K7_S2},
    {7168,   8,   8,  257,  336, Instance::WaveKParts_M16N2_K7_S2},
    {7168,   1,   8,  352,  416, Instance::WideB_M16W2K2_Pair8_Slc},
    {7168,   2,   2, 1537, 4608, Instance::WideB_M16W2K2_Sub256_MaskM},
    {7168,  32,  32,  256,  256, Instance::WideB_M32W8_N2_BO5_Half_SlcC_Rev_S1, 4096},
    {7168,  32,  32,  336,  383, Instance::WideB_M32W4_LdsB_E4},
    {7168,  32,  32,  384,  384, Instance::WideB_M32W5_N1_BO1_SlcC_S1, 2048,
     Instance::WideB_M32W4_LdsB_E4},
    {7168,  16,  16,  240,  264, Instance::WideB_M16W7_N1_BO1_SlcC, 2048},
    {7168,  16,  16,  352,  416, Instance::WideB_M16W2K2_Pair16, 2048},
    {7168,  16,  16,  496,  520, Instance::WideB_M16W7_N1_Sub256, 2048},
    {7168,  16,  16,  568,  584, Instance::WideB_M16W4_Sub256_BO1, 2048},
    {7168,  32,  32,  496,  520, Instance::WideB_M32W7_N2_Sub128, 2048},
    {7168,  32,  32, 1152, 1152, Instance::WideB_M32W4_BatchXpose},
    {7168,  64,  64,  256,  256, Instance::WideB_M64W8_N2_BO5_Half_SlcC_S3, 4096,
     Instance::WideB_M64W8_OverlapB_Half},
    {7168,  64,  64,  336,  384, Instance::WideB_M64W4_OverlapB},
    {7168,  64,  64,  576,  576, Instance::WideB_M64W8_N2_BO5_Half_SlcC_S3, 4096,
     Instance::WideB_M64W8_Sub256_LdsPrefetch},
    {7168,  64,  64, 1024, 1024, Instance::WideB_M64W4_Sub256_BO1},
    {7168,  64,  64, 1120, 1152, Instance::WideB_M64W4_OverlapB_Half},
    {7168,  64,  64, 1153, 1536, Instance::WideB_M64W8_BO1},
    {7168, 128, 128,  576,  768, Instance::WideB_M128W8_Sub256_DirectB},
    {7168, 128, 128, 1024, 1024, Instance::WideB_M128W4_BO5_EB2_Swz},
    {7168, 128, 128, 1536, 3072, Instance::WideB_M128W8_Sub256_DirectB},
    // K = 8192
    {8192,   2,   2, 2048, 4096, Instance::Reg_Tile4_K1024},
    {8192,  32,  32, 2048, 4096, Instance::WideB_M32W4_LdsB_E2},
};

inline constexpr int grid_count = sizeof(dense_decode_grids) / sizeof(dense_decode_grids[0]);

constexpr bool valid_decode_grids()
{
    for(int i = 0; i < grid_count; ++i)
    {
        const auto& r = dense_decode_grids[i];
        if(r.k <= 0 || r.min_m <= 0 || r.min_m > r.max_m || r.min_tiles <= 0 ||
           r.min_tiles > r.max_tiles || r.min_n < 0 || r.instance == Instance::none)
            return false;
        if(i > 0 && dense_decode_grids[i - 1].k > r.k)
            return false;
        for(int j = i - 1; j >= 0 && dense_decode_grids[j].k == r.k; --j)
        {
            const auto& prev = dense_decode_grids[j];
            if(prev.max_m >= r.min_m && prev.min_m <= r.max_m &&
               prev.max_tiles >= r.min_tiles && prev.min_tiles <= r.max_tiles)
                return false;
        }
    }
    return true;
}

static_assert(valid_decode_grids(), "Sort by K and keep M/grid ranges disjoint");

constexpr Instance select_dense_decode_grid(int m, int n, int k, std::int64_t columns)
{
    const auto tiles = columns / 128;
    int first        = 0;
    int end          = grid_count;
    while(first < end)
    {
        const int mid = first + (end - first) / 2;
        if(dense_decode_grids[mid].k < k)
            first = mid + 1;
        else
            end = mid;
    }
    for(int i = first; i < grid_count && dense_decode_grids[i].k == k; ++i)
    {
        const auto& r = dense_decode_grids[i];
        if(m >= r.min_m && m <= r.max_m && tiles >= r.min_tiles && tiles <= r.max_tiles)
            return n >= r.min_n ? r.instance : r.narrow_instance;
    }
    return Instance::none;
}

} // namespace ck_tile::w4a8_nt_tuning
