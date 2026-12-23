// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include <cstdint>
#include <limits>

namespace ck_tile {
namespace w4a16_bf16_nn {

struct Instance
{
    uint32_t id;
    const char* name;
    unsigned block_m;
    unsigned block_n;
    unsigned block_k;
};

inline constexpr Instance instances[] = {
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_K32_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.k32",
     64,
     128,
     32},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N256_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m16n256k32",
     16,
     256,
     32},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N256_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m32n256k32",
     32,
     256,
     32},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N128_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m128n128k16",
     128,
     128,
     16},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M256_N256_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m256n256k16",
     256,
     256,
     16},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N256_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m128n256k16",
     128,
     256,
     16},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N128_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m16n128k32.split2",
     16,
     128,
     32},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N64_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m16n64k32.split4",
     16,
     64,
     32},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N128_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m32n128k32.split2",
     32,
     128,
     32},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N256_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m64n256k16",
     64,
     256,
     16},
    {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N128_V2,
     "ck.gg.gfx936.w4a16.nn.bf16.channel.m64n128k16",
     64,
     128,
     16},
};

inline const Instance* find(uint32_t id)
{
    for(const auto& inst : instances)
        if(inst.id == id)
            return &inst;
    return nullptr;
}

// A 128x256 tile can be divided among four 64x128 waves or eight
// 64x64 waves. Shared by default and explicit launches.
inline bool use_eight_waves(const ck_tile_hcu_grouped_gemm_problem_v2& p)
{
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    if(m % 128 || k < 64)
        return false;

    // At 128 rows BF16 benefits from sharing the expanded B across eight
    // waves, including the masked last block. Keep short grids on four.
    const auto blocks = p.group_count * (m / 128) * ((n + 255) / 256);
    if(m == 128)
        return blocks > 80;
    if(n % 256 || k % 64)
        return false;

    // On narrow, short-K grids paired output stores amortize the epilogue.
    if(m >= 256 && n <= 1024 && k <= 2048 && blocks > 80 &&
       (blocks <= 512 || (n == 256 && k <= 1024)))
        return true;
    return (blocks > 160 && blocks <= 208) || (blocks > 320 && blocks <= 400);
}

// Validate all host-visible constraints before launching. Offsets within a
// group fit signed 32-bit arithmetic. Each group has independent base pointers.
inline const Instance* select(const ck_tile_hcu_grouped_gemm_problem_v2& p, uint32_t requested = 0)
{
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if(p.layout != CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1 ||
       p.quant_mode != CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_B_V2 ||
       p.b_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT4_V2 ||
       p.a_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2 ||
       p.a_data_type != p.c_data_type || p.group_size || p.k_batch != 1 || p.quant_flags ||
       p.problem_flags || p.group_count < 1 || p.group_count > 65535 ||
       p.m.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       p.n.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       p.k.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 || m <= 0 || n <= 0 || k <= 0 ||
       m > 65535 * 64 || n > limit || k > limit || n % 16 || k % 16 || p.max_m != m ||
       p.max_stride_a != k || p.max_stride_b != n || p.max_stride_c != n || m * k > limit ||
       m * n > limit || (k / 2) * n > limit)
        return nullptr;
    // Explicit instances remain available independently of the default rule.
    if(requested)
    {
        const auto* inst = find(requested);
        if(!inst || (inst->block_m < 64 && m > inst->block_m))
            return nullptr;
        if(inst->block_m < 64 && inst->block_n < 256 &&
           (n % inst->block_n || k % (inst->block_n == 128 ? 256 : 512)))
            return nullptr;
        if(inst->block_k == 16 &&
           (inst->block_m == 64 || (inst->block_m == 128 && inst->block_n == 256)))
            return m % inst->block_m == 0 && k >= 64 ? inst : nullptr;
        if(inst->block_m >= 128 && (m % inst->block_m || n % inst->block_n || k % 64))
            return nullptr;
        return inst;
    }

    const auto tile = [&](unsigned bm, unsigned bn, unsigned bk) -> const Instance* {
        for(const auto& inst : instances)
            if(inst.block_m == bm && inst.block_n == bn && inst.block_k == bk)
                return &inst;
        return nullptr;
    };
    const auto blocks = p.group_count * ((n + 255) / 256);

    // Smaller column tiles expose parallelism on short grids. Within the
    // block, waves reduce K in FP32. One group covers 256 or 512 K values.
    if(m <= 32 && n % 256 == 0 && k % 256 == 0)
    {
        const unsigned bm = m <= 16 ? 16 : 32;
        if(bm == 16 && blocks > 160 && blocks <= 256 && n <= 1024 && k >= 1536 && k % 512 == 0)
            return tile(16, 64, 32);
        if(blocks <= 32)
            return tile(bm, 128, 32);
        if(blocks < 64 || (blocks > 80 && blocks <= 112))
        {
            if(bm == 16 && k % 512 == 0 && k >= 1024)
                return tile(bm, 64, 32);
            if(k >= 1024)
                return tile(bm, 128, 32);
        }
        if(blocks <= 80 && (bm == 16 || k >= 1024))
            return tile(bm, 128, 32);
        if(bm == 16 && blocks > 112 && blocks <= 128 && k >= 1024 && k <= 3072 && k % 512 == 0)
            return tile(bm, 64, 32);
        // On narrow matrices, splitting K spreads the concurrent B reads.
        if(blocks > 160 && blocks <= 352 && (blocks % 64 == 0 || blocks >= 320) &&
           (bm == 16 || k >= 1024))
            return tile(bm, 128, 32);
    }

    // Wide K16 variants mask partial N and finish 1..3 extra K16 panels.
    if(k >= 64 && m % 128 == 0 && (n % 128 || k % 64) && blocks * (m / 128) > 64)
        return tile(128, 256, 16);
    if(m == 64 && k >= 64)
    {
        // Narrow K16 tiles trade more blocks for lower LDS and register usage.
        if(blocks == 128 && n % 128 == 0 && k >= 512 && k % 64 == 0)
            return tile(64, 128, 16);
        if(k <= 2048 && k >= 512 && blocks >= 96 && (n > 1024 || blocks <= 160))
            return tile(64, 128, 16);
        if(blocks >= 768 && ((n > 1024 && k <= 3072) || k % 64))
            return tile(64, 256, 16);
    }
    if(use_eight_waves(p))
        return tile(128, 256, 16);

    // Only the full-tile variants omit masks. Each loop covers four K16 panels.
    // Use a common 128x128 tile count to compare the available grid parallelism.
    if(m % 128 == 0 && n % 128 == 0 && k % 64 == 0)
    {
        const auto tiles = p.group_count * (m / 128) * (n / 128);
        // Retain two M blocks for a single column tile on tall matrices.
        const bool square = m % 256 == 0 && n % 256 == 0 && !(n == 256 && m > 256);
        const unsigned bm = square && tiles > 160 ? 256 : 128;
        const unsigned bn = n % 256 || tiles <= 160 ? 128 : 256;
        if(tiles > 64)
            return tile(bm, bn, 16);
    }

    // A 32-row decode tile uses twice as many accumulators as a 16-row tile.
    // On very small grids, the 128-column fallback exposes more parallelism.
    const unsigned preferred = m <= 16 ? 16 : (m <= 32 && blocks > 32 ? 32 : 64);
    return tile(preferred, preferred == 64 ? 128 : 256, 32);
}

} // namespace w4a16_bf16_nn
} // namespace ck_tile
