// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_ids.hpp"

namespace ck_tile::w4a8_nt_tuning {

using Instance = W4a8NtInstanceKey;

// Dense BF16 on gfx936 with 80 CUs. Each K bucket contains disjoint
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
};

inline constexpr DecodeGridRange bf16_decode_grids[] = {
    // K = 512
    { 512,   1,  16,  256,  512, Instance::WideB_M16W2_BK256_DirectB_Slc},
    { 512,  16,  16,   64,  255, Instance::WideB_M16W2_N1_BK256_DirectB},
    { 512,  32,  32,  128,  512, Instance::WideB_M32W4_BK256_DirectB_Slc},
    { 512,  64,  64,  128,  256, Instance::WideB_M64W8_N1_BK256_DirectB_Slc},
    { 512,  64,  64,  512, 1024, Instance::WideB_M64W4_BK256_BO5_Swz},
    { 512, 128, 128,  128,  128, Instance::WideB_M64W4_BK256_BO1},
    { 512, 128, 128,  256, 1024, Instance::WideB_M64W4_BK256_BO5_Swz},
    // K = 768
    { 768,   1,  16,  256,  512, Instance::WideB_M16W2_BK256_DirectB_Slc},
    { 768,  16,  16,   64,  255, Instance::WideB_M16W2_N1_BK256_DirectB},
    { 768,  32,  32,  128,  512, Instance::WideB_M32W4_BK256_DirectB_Slc},
    { 768,  64,  64,  128,  256, Instance::WideB_M64W8_N1_BK256_DirectB_Slc},
    { 768,  64,  64,  512,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    { 768, 128, 128,  128,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    // K = 1024
    {1024,  64,  64,  512,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    {1024,  64,  64, 1024, 1024, Instance::WideB_M64W4_DirectB},
    {1024,  64,  64, 2048, 4096, Instance::WideB_M64W4_BO5_Swz},
    {1024, 128, 128,  512,  512, Instance::WideB_M64W4_BK256_BO5_Swz},
    // K = 1536
    {1536,   1,   1, 1536, 1536, Instance::CompactM2_N2_K256},
    {1536,   1,  16,  128,  384, Instance::WideB_M16W4_N1_Sub256_DirectB_Slc},
    {1536,  16,  16,  385,  768, Instance::WideB_M16W4_N1_Sub256_DirectB},
    {1536,  16,  16, 1024, 1536, Instance::WideB_M16W4_N1_BO1},
    {1536,  32,  32,  128,  256, Instance::WideB_M32W4_N1_DirectB_Slc},
    {1536,  32,  32,  512,  512, Instance::WideB_M32W2_BO5},
    {1536,  32,  32, 1024, 1536, Instance::WideB_M32W4_N1_Sub256_Swz},
    {1536,  64,  64,  192,  192, Instance::WideB_M32W4_BK256_BO1},
    {1536,  64,  64,  256,  256, Instance::WideB_M64W4_BK256_BO1},
    {1536,  64,  64,  384,  767, Instance::WideB_M64W4_BO5},
    {1536,  64,  64,  768, 1024, Instance::WideB_M64W4_BO5_Swz},
    {1536,  64,  64, 1025, 1536, Instance::WideB_M64W4_BO5},
    {1536, 128, 128,  256,  256, Instance::WaspM128N256ShortFk1536},
    {1536, 128, 128,  384,  511, Instance::WideB_M128W4_BO5_EB2_Swz},
    {1536, 128, 128,  512,  512, Instance::WideB_M128W4_BK256_DirectB},
    {1536, 128, 128,  768,  768, Instance::WaspM128N256P4},
    {1536, 128, 128, 1024, 1024, Instance::WideB_M128W4_BO5_EB2_Swz},
    {1536, 128, 128, 1536, 1536, Instance::WideB_M128W4_BK256_DirectB, 4096},
    // K = 2048
    {2048,   1,  16,   96,  384, Instance::WideB_M16W4_N1_Sub256_DirectB_Slc},
    {2048,   8,   8,  385, 8192, Instance::CompactM8_N2_K256},
    {2048,  16,  16,   48,   95, Instance::WideB_M16W4_N1_Sub256_DirectB},
    {2048,  16,  16,  512,  512, Instance::WideB_M16W4_N1_MaskM},
    {2048,  16,  16,  768,  768, Instance::WideB_M16W4_N1_MaskM},
    {2048,  16,  16,  896, 8192, Instance::WideB_M16W4_N1_BO1},
    {2048,  32,  32,   64,  256, Instance::WideB_M32W4_N1_DirectB_Slc},
    {2048,  32,  32,  384,  384, Instance::WideB_M32W4_BO1_EB2},
    {2048,  32,  32,  448, 2048, Instance::WideB_M32W4_N1_Sub256_Swz},
    {2048,  32,  32, 8192, 8192, Instance::WideB_M32W4_BO1_EB2},
    {2048,  64,  64,   96,   96, Instance::WideB_M32W4_N1_BO1},
    {2048,  64,  64,  256,  256, Instance::WideB_M64W4_BO1_EB2},
    {2048,  64,  64,  384,  384, Instance::WideB_M64W4_BO5},
    {2048,  64,  64, 1536, 1536, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {2048,  64,  64, 2688, 2688, Instance::WideB_M64W4_BO5_Swz},
    {2048,  64,  64, 3072, 3072, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {2048,  64,  64, 5376, 5376, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {2048, 128, 128,  192,  192, Instance::WideB_M64W4_BO5},
    {2048, 128, 128,  384,  384, Instance::WideB_M128W4_BO5_EB2_Swz},
    {2048, 128, 128,  448,  448, Instance::WaspM128N256ShortFk2048},
    {2048, 128, 128, 2048, 2048, Instance::WideB_M128W4_BO5},
    // K = 2304
    {2304,   1,   1,  480, 3840, Instance::CompactM2_N2_K256_P9},
    {2304,   2,   2,  480, 3840, Instance::CompactM2_N2_K256_P9},
    {2304,   4,   4,  480, 3840, Instance::CompactM4_N2_K256_P9},
    {2304,   8,   8, 1920, 3840, Instance::CompactM8_N4_K256_P9},
    // K = 3072
    {3072,   1,   2,  256, 8192, Instance::CompactM2_N2_K512_DirectB},
    {3072,   2,  16,  128,  192, Instance::WideB_M16W4_N1_Sub256_DirectB_Slc},
    {3072,   3,  16,  256,  384, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {3072,   4,   4,  385, 1568, Instance::CompactM4_N2_K256_P12},
    {3072,   8,   8,  385, 6272, Instance::CompactM8_N2_K256_P12},
    {3072,  16,  16,  672,  672, Instance::WideB_M16W4_N1_BO1},
    {3072,  32,  32,   96,  192, Instance::WideB_M32W4_N1_DirectB_Slc},
    {3072,  32,  32,  384,  384, Instance::WideB_M32W4_N1_BO1},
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
    {3584,  64,  64, 1344, 1344, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {3584,  64,  64, 1345, 2688, Instance::WideB_M64W4_BO1},
    {3584, 128, 128, 1344, 1344, Instance::WideB_M128W4_BO5_EB2_Swz},
    // K = 4096
    {4096,   1,   2,  256, 8192, Instance::CompactM2_N2_K512_DirectB},
    {4096,   1,   2,   96,  255, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {4096,   3,  16,   96,  384, Instance::WideB_M16W2K2_N1_DirectB_Slc},
    {4096,   8,   8,  385,  768, Instance::WideB_M16W2K2_N1_DirectB},
    {4096,  16,  16,  385, 2048, Instance::WideB_M16W2K2_N1_DirectB},
    {4096,  32,  32,   96,  192, Instance::WideB_M32W4_N1_DirectB_Slc},
    {4096,  32,  32,  384,  384, Instance::WideB_M32W4_BO1},
    {4096,  32,  32,  512,  512, Instance::WideB_M32W4_BO1_EB2},
    {4096,  32,  32, 1024, 1024, Instance::WideB_M32W4_N1_Sub256},
    {4096,  64,  64,   96,   96, Instance::WideB_M32W4_N1_BO1},
    {4096,  64,  64,  144,  144, Instance::WideB_M64W4_Sub256_BO1},
    {4096,  64,  64,  256,  256, Instance::WideB_M64W8_BO3},
    {4096,  64,  64,  384,  384, Instance::WideB_M64W4_BO5},
    {4096,  64,  64, 1024, 1024, Instance::WideB_M64W4_Sub256_BO5_Swz},
    {4096, 128, 128, 2048, 2048, Instance::WideB_M128W8_Sub256_DirectB},
    // K = 5120
    {5120,   1,   8,  384,  448, Instance::WideB_M16W4_Sub256_Slc},
    {5120,   1,   8,  768,  896, Instance::WideB_M16W2K2_Sub256_Slc},
    {5120,   4,   4, 1728, 3456, Instance::Reg_Wide_K512},
    {5120,   8,   8, 3456, 3456, Instance::CompactM8_N4_K512},
    {5120,  16,  16,  864, 3455, Instance::WideB_M16W2K2_Sub256_BO1},
    {5120,  16,  16, 3456, 3456, Instance::WideB_M16W8_Sub256_MaskM},
    // K = 6144
    {6144,   4,   4,  512, 2048, Instance::CompactM4_N4_K512},
    {6144,   4,  16,  224,  288, Instance::WideB_M16W4_Sub256_Slc},
    {6144,  32,  32,  512,  512, Instance::WideB_M32W4_N1_Sub256_Swz},
    {6144,  32,  32, 1024, 1024, Instance::WideB_M32W4_N1_Sub256},
    {6144,  32,  32, 2048, 2048, Instance::WideB_M32W8_Sub256},
    {6144,  64,  64,  256,  256, Instance::WideB_M64W8_Sub256_BO5_Swz},
    {6144,  64,  64, 1024, 1024, Instance::WideB_M64W4_Sub256_BO1},
    {6144,  64,  64, 2048, 4096, Instance::WideB_M64W8_Sub256_BO5_Swz},
    // K = 7168
    {7168,   1,   1, 2048, 2304, Instance::WideB_M16W2K2_Sub256_MaskM},
    {7168,   1,   2,  769, 1536, Instance::WideB_M16W2K2_Sub256_Slc},
    {7168,   1,   4,  417,  768, Instance::WideB_M16W2K2_Sub256_Slc},
    {7168,   1,   8,  224,  288, Instance::WideB_M16W4_Sub256_Slc},
    {7168,   1,   8,  352,  416, Instance::WideB_M16W2K2_Sub256_Slc},
    {7168,   2,   2, 1537, 4608, Instance::WideB_M16W2K2_Sub256_MaskM},
    {7168,  32,  32,  384,  384, Instance::WideB_M32W4_N1_BO1},
    {7168,  32,  32,  512,  512, Instance::WideB_M32W4_N1_Sub256_Swz},
    {7168,  32,  32, 1152, 1152, Instance::WideB_M32W4_BatchXpose},
    {7168,  64,  64,  256,  256, Instance::WideB_M64W8_Sub256_BO5_Swz},
    {7168,  64,  64,  384,  384, Instance::WideB_M64W4_Sub256_BO1},
    {7168,  64,  64,  576,  576, Instance::WideB_M64W8_BO1},
    {7168,  64,  64, 1024, 1024, Instance::WideB_M64W4_Sub256_BO1},
    {7168,  64,  64, 1152, 1536, Instance::WideB_M64W8_BO1},
    {7168, 128, 128,  576,  768, Instance::WideB_M128W8_Sub256_DirectB},
    {7168, 128, 128, 1024, 1024, Instance::WideB_M128W4_BO5_EB2_Swz},
    {7168, 128, 128, 1536, 3072, Instance::WideB_M128W8_Sub256_DirectB},
    // K = 8192
    {8192,   2,   2, 2048, 4096, Instance::Reg_Tile4_K1024},
};

inline constexpr int grid_count = sizeof(bf16_decode_grids) / sizeof(bf16_decode_grids[0]);

constexpr bool valid_decode_grids()
{
    for(int i = 0; i < grid_count; ++i)
    {
        const auto& r = bf16_decode_grids[i];
        if(r.k <= 0 || r.min_m <= 0 || r.min_m > r.max_m || r.min_tiles <= 0 ||
           r.min_tiles > r.max_tiles || r.min_n < 0 || r.instance == Instance::none)
            return false;
        if(i > 0 && bf16_decode_grids[i - 1].k > r.k)
            return false;
        for(int j = i - 1; j >= 0 && bf16_decode_grids[j].k == r.k; --j)
        {
            const auto& prev = bf16_decode_grids[j];
            if(prev.max_m >= r.min_m && prev.min_m <= r.max_m &&
               prev.max_tiles >= r.min_tiles && prev.min_tiles <= r.max_tiles)
                return false;
        }
    }
    return true;
}

static_assert(valid_decode_grids(), "Sort by K and keep M/grid ranges disjoint");

constexpr Instance select_bf16_decode_grid(int m, int n, int k, std::int64_t columns)
{
    const auto tiles = columns / 128;
    int first        = 0;
    int end          = grid_count;
    while(first < end)
    {
        const int mid = first + (end - first) / 2;
        if(bf16_decode_grids[mid].k < k)
            first = mid + 1;
        else
            end = mid;
    }
    for(int i = first; i < grid_count && bf16_decode_grids[i].k == k; ++i)
    {
        const auto& r = bf16_decode_grids[i];
        if(m >= r.min_m && m <= r.max_m && tiles >= r.min_tiles && tiles <= r.max_tiles &&
           n >= r.min_n)
            return r.instance;
    }
    return Instance::none;
}

} // namespace ck_tile::w4a8_nt_tuning
