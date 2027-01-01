// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_decode_tuning.hpp"

namespace ck_tile {

namespace w4a8_tuning_config {
constexpr int GFX936_DEFAULT_NUM_CU = 80;
} // namespace w4a8_tuning_config

struct W4a8NtSelectionDomain
{
    bool uniform_nonempty;
    bool aligned_strides;
    bool dense_operands;
    bool fp16_output = false;
};

constexpr bool is_valid_w4a8_int8_nt_problem(const GroupedGemmProblem& problem)
{
    return problem.arch == GroupedGemmArch::gfx936 && problem.layout == GroupedGemmLayout::nt &&
           problem.group_count > 0 && problem.group_count <= 65535 &&
           problem.n.kind == GroupedGemmDimensionKind::common &&
           problem.k.kind == GroupedGemmDimensionKind::common &&
           problem.n.extent > 0 && problem.k.extent > 0 && problem.k.extent <= 131071 &&
           problem.m.extent > 0 && problem.m.extent <= 16 * 65535;
}

namespace w4a8_selector_detail {

using Instance = W4a8NtInstanceKey;

constexpr std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

struct Selection
{
    int m, n, k, groups;
    int compute_units;
    std::int64_t columns;
    const W4a8NtSelectionDomain& domain;

    constexpr bool has_80_cu() const
    {
        return compute_units == w4a8_tuning_config::GFX936_DEFAULT_NUM_CU;
    }
    constexpr std::int64_t ctas_for_tile(int bm, int bn) const
    {
        return std::int64_t{groups} * ceil_div(m, bm) * ceil_div(n, bn);
    }
};

constexpr Instance select_short_prefill_wasp(int k)
{
    {
        switch(k)
        {
        case 512: return Instance::WaspM128N256ShortFk512;
        case 768: return Instance::WaspM128N256ShortFk768;
        case 1024: return Instance::WaspM128N256ShortFk1024;
        case 1536: return Instance::WaspM128N256ShortFk1536;
        case 2048: return Instance::WaspM128N256ShortFk2048;
        default: break;
        }
    }
    return Instance::WaspM128N256Short;
}

constexpr Instance select_prefill(const Selection& s)
{
    const int cus   = s.compute_units > 0 ? s.compute_units : w4a8_tuning_config::GFX936_DEFAULT_NUM_CU;

    if(s.m >= 2048 && s.m % 256 == 0)

    {

        // On small grids around K=4096, BM=256 BN=256 (1 CTA/CU at 64 KiB LDS) beats BN=384
        // when it significantly cuts idle CUs in the tail round.
        if(s.k == 4096 && s.n >= 768 && s.n % 256 == 0)
        {
            const std::int64_t row_tiles     = std::int64_t{s.groups} * (s.m / 256);
            const std::int64_t wide_blocks   = row_tiles * ceil_div(s.n, 384);
            if(wide_blocks < 4 * cus)
            {
                const std::int64_t compact_blocks = row_tiles * (s.n / 256);
                const std::int64_t wide_rounds    = ceil_div(wide_blocks, cus);
                const std::int64_t compact_rounds = ceil_div(compact_blocks, cus);
                if(8 * compact_blocks * wide_rounds >= 9 * wide_blocks * compact_rounds)
                    return Instance::WaspM256N256;
            }
        }
        if(s.k <= 2048 && s.n % 256 == 0)
            return select_short_prefill_wasp(s.k);
        if(s.n >= 768)
        {
            if(s.k == 2304)
                return Instance::WaspM256N384Fk2304;
            if(s.k == 3072)
                return Instance::WaspM256N384Fk3072;
            return Instance::WaspM256N384;
        }
        return Instance::WaspM256N256Narrow;
    }

    if(s.m == 256 && s.n == 256 && s.k <= 1024 && s.k % 256 == 0 &&
       s.ctas_for_tile(128, 128) >= 3 * cus)
        return Instance::WideB_M64W4_BK256_BO5_Swz;

    if(s.m == 256 && s.n >= 512)
    {
        if(s.k <= 2048)
        {
            if(s.n >= 7168)
                return Instance::WaspM256N384;
            const std::int64_t ctas_sp = 2 * std::int64_t{s.groups} * (s.n / 256);
            if(s.n % 256 == 0 && ctas_sp != 256 && !(s.n == 1536 && s.groups <= 8))
                return select_short_prefill_wasp(s.k);
        }
        else if(s.n >= 768)
        {
            const std::int64_t ctas256   = s.ctas_for_tile(256, 384);
            const std::int64_t rounds256 = ceil_div(ctas256, cus);
            if(ctas256 * 10 >= 9 * rounds256 * cus ||
               (rounds256 == 1 && ctas256 * 5 >= 4 * cus))
                return Instance::WaspM256N384;
            const std::int64_t ctas128   = 2 * ctas256;
            const std::int64_t rounds128 = ceil_div(ctas128, cus);
            if(ctas128 <= 512 && ctas128 * 20 >= 19 * rounds128 * cus)
                return Instance::WaspM128N256P4;
            // Split-M to BM=128 BN=256 when BN=384 underfills CUs on deep K.
            if(s.n % 256 == 0)
            {
                const std::int64_t ctas_p256   = s.ctas_for_tile(128, 256);
                const std::int64_t rounds_p256 = ceil_div(ctas_p256, cus);
                if(s.k == 4096 && s.groups <= 4 && s.n == 3072)
                    return Instance::WaspM128BatchedAFlex5;
                if(s.k == 4096 && ctas_p256 * 10 >= 9 * rounds_p256 * cus)
                    return Instance::WaspM128N256P4;
                if(s.k >= 6144 && s.n >= 4096 && ctas_p256 >= 2 * cus)
                    return Instance::WaspM128N256Plain;
            }
        }
    }
    return Instance::none;
}

constexpr Instance select_small_m_decode(const Selection& s)
{
    if(s.m == 1)
    {
        if(s.k % 32 == 0)
        {
            if(s.k == 1024 && s.n % 128 == 0 && s.columns >= 524288)
                return Instance::CompactM2_N2_K256;
            if((s.k == 2048 || s.k == 2304) && s.n % 128 == 0 && s.columns >= 32768)
                return Instance::Reg_Narrow_K256;
            if(s.k % 512 == 0 && (s.k >= 5120 || (s.k == 3584 && s.columns >= 65536)) &&
               s.n % 128 == 0 &&
               s.columns >= 32768)
                return s.k == 8192 ? Instance::Reg_Tile4_K1024
                                   : (s.has_80_cu() && s.domain.dense_operands && s.domain.uniform_nonempty && s.k <= 6144 ? Instance::CompactM2_N2_K512_DirectB
                                                            : Instance::CompactM2_N2_K512);
            if(s.k <= 768)
                return Instance::OneRow_K8W2;
            if(s.k <= 1024)
                return Instance::OneRow_K16W4;
            if(s.k <= 2048)
                return Instance::OneRow_K16W2;
            return Instance::OneRow_K16W2;
        }
        if(s.k >= 1024 && s.k <= 2048)
            return Instance::OneRowStep16_K16W2U4;
        return s.k <= 2048 ? Instance::Dot_M1_K16 : Instance::Dot_M1_K32;
    }

    // Unmasked register loads require complete K tiles. The aligned
    // selector guarantees multiples of 128, not of 256 or 512.
    if(s.k % 256 != 0)
        return Instance::Reg_Tile4_K128;
    if(s.k >= 3072 && s.k % 512 != 0)
        return Instance::Reg_Tile4_K256;

    // M in {2, 4, 8}
    const bool n128 = (s.n % 128 == 0);
    if(s.m == 2)
    {
        if(n128 && s.k >= 3072 && s.columns >= 32768)
            return (s.k >= 6144 && s.groups >= 64)
                       ? Instance::WideB_M16W2K2_Sub256_Slc
                       : (s.has_80_cu() && s.domain.dense_operands && s.domain.uniform_nonempty && s.k <= 6144 ? Instance::CompactM2_N2_K512_DirectB
                                                : Instance::CompactM2_N2_K512);
        if(n128 && s.k == 2048 && s.columns >= 32768)
            return Instance::Reg_Narrow_K256;
        if(n128 && s.k == 1536 && s.columns >= 65536)
            return Instance::CompactM2_N2_K256;
        if(s.k < 1024)
            return Instance::Reg_Tile4_K128;
        if(s.k <= 2048)
            return Instance::Reg_Tile4_K256;
        return Instance::Reg_Narrow_K256;
    }

    if(s.m == 4)
    {
        if(n128 && s.k >= 5120 && s.k % 512 == 0 && s.n >= 4096 && s.columns >= 49152)
            return Instance::WideB_M16W2K2_Sub256_MaskM;
        if(n128 && s.k >= 3072)
        {
            if(s.columns >= 65536)
                return Instance::CompactM4_N4_K512;
            if(s.columns >= 24576)
                return Instance::CompactM4_N4_K512;
        }
        if(n128 && s.k == 2304)
            return s.columns >= 49152 ? Instance::CompactM4_N2_K256 : Instance::Reg_Narrow_K256;
        if(n128 && s.k == 2048 && s.columns >= 32768)
            return s.columns >= 65536 ? Instance::Reg_N64_K512 : Instance::Reg_Narrow_K256;
        if(n128 && s.k == 1536 && s.columns >= 32768)
            return Instance::CompactM4_N2_K256;
        if(s.k < 1024)
            return Instance::Reg_Tile4_K128;
        if(s.k >= 1024 && s.k <= 2048)
            return Instance::Reg_Tile4_K256;
        return s.k % 256 == 0 ? Instance::Reg_Narrow_K256 : Instance::Reg_Tile4_K128;
    }

    // M == 8
    const int cus = s.compute_units > 0 ? s.compute_units : w4a8_tuning_config::GFX936_DEFAULT_NUM_CU;
    if(n128 && s.k >= 4096 && s.k % 512 == 0 && s.n >= 2048)
    {
        if(s.k >= 5120 && (s.k >= 6144 || s.columns >= 65536))
            return Instance::WideB_M16W2K2_Sub256_MaskM;
        if(s.k == 4096 && s.columns >= 65536)
            return Instance::CompactM8_N4_K512;
        if(s.ctas_for_tile(16, 128) <= cus && s.n < 4096)
            return Instance::CompactM8_N4_K512;
        if(s.ctas_for_tile(16, 128) <= 3 * cus && s.n < 4096)
            return Instance::WideB_M16W2K2_Sub256_MaskM;
        if(s.columns >= 32768 || s.n >= 4096)
            return Instance::WideB_M16W2K2_Sub256_MaskM;
    }
    if(n128 && s.k >= 3072)
    {
        if(s.k == 3584 && s.columns >= 131072)
            return Instance::WideB_M16W4_Sub256_MaskM;
        if(s.k == 3072)
        {
            if(s.columns >= 98304 && s.n < 7168)
                return Instance::WideB_M16W2K2_Sub256_MaskM;
            return (s.n >= 7168 || s.columns >= 49152) ? Instance::CompactM8_N2_K256
                                                       : Instance::CompactM8_N2_K256;
        }
        if(s.columns >= 65536)
            return Instance::WideB_M16W2K2_Sub256_Slc;
        if(s.columns >= 24576)
            return Instance::CompactM8_N4_K512;
    }
    if(n128 && (s.k == 2048 || s.k == 2304) && s.columns >= 32768)
        return Instance::Reg_Narrow_K256;
    if(n128 && s.k == 1536 && s.columns >= 32768)
        return Instance::CompactM8_N2_K256;
    return (s.k % 256 == 0 && s.k >= 1024) ? Instance::Reg_Tile4_K256 : Instance::Reg_Tile4_K128;
}

constexpr Instance select_unaligned_decode(const Selection& s)
{
    if(s.domain.dense_operands && s.has_80_cu() && s.groups >= 128)
    {
        if(s.n >= 128 && s.n % 32 == 16 && s.k >= 1024 && s.k % 512 == 0)
        {
            if(s.m <= 2)
                return Instance::CompactM2_N2_K256_NTail;
            if(s.m <= 4)
                return Instance::CompactM4_N2_K256_NTail;
            if(s.m <= 8)
                return Instance::CompactM8_N2_K256_NTail;
            if(s.m == 32)
                return Instance::WideB_M32W4_NTail;
            if(s.m == 64)
                return Instance::WideB_M64_NTail;
            if(s.m == 128)
                return s.k == 1536 ? Instance::WideB_M128_NTail_F3 : Instance::WideB_M128_NTail;
        }
    }

    const bool k_non128_tail = (s.n >= 128 && s.n % 32 == 0 && s.k >= 1024 && s.k % 128 != 0 &&
                                s.k % 16 == 0);
    if(k_non128_tail && s.k <= 2048 && s.groups >= 128)
    {
        if(s.n % 128 == 0)
        {
            // The two-round path covers ten 128-element fragments. For
            // multiple rows, prefer it only with at least half of the last
            // fragment occupied. M=1 also benefits from the shorter tails.
            constexpr int two_round_k = 2 * 5 * 128;
            if(s.k <= two_round_k && (s.m == 1 || s.k >= two_round_k - 64) &&
               s.domain.dense_operands && s.has_80_cu())
            {
                if(s.m <= 8)
                    return Instance::WaveKParts_M16N2_K5_TailS2;
                if(s.m == 16)
                    return s.n % 48 == 0 ? Instance::WaveKParts_M16N3_K3_DirectTailS2
                                         : Instance::WaveKParts_M16N4_K3_TailS2;
            }
            if(s.m >= 2 && s.m <= 8 && s.domain.dense_operands &&
               s.has_80_cu())
                return Instance::WaveKParts_M16N2_K4_Tail;
            if(s.m == 2)
                return Instance::WaveKParts_M16N2_K4_Tail;
            if(s.m == 4 || s.m == 8)
                return Instance::WaveKParts_M16N2_K4_Tail;
            if(s.m == 16)
                return Instance::WaveKParts_M16N4_K4_BK128;
            if(s.m == 128 && s.n % 256 == 0 && s.k > 9 * 128 && s.k <= two_round_k)
                return Instance::WaspM128KTail_A4B3;

            const bool five_stages = s.k > 4 * 256 && s.k <= 5 * 256;
            if(s.m == 32)
            {
                if(s.k % 32 != 16 || !s.domain.dense_operands || !s.has_80_cu())
                    return Instance::WaveKParts_M32N4_K2_BK256;
                return five_stages ? Instance::WideB_M32_KTail_Ring5
                                   : Instance::WideB_M32_KTail_Ring4;
            }
            if(s.m == 64)
            {
                if(s.k % 32 != 16)
                    return Instance::WideB_M64_KTail;
                return five_stages ? Instance::WideB_M64_KTail_A2B5 : Instance::WideB_M64_KTail8B;
            }
        }
        if(s.m == 32)
            return Instance::WaspM32KTailW2;
        if(s.m == 64)
            return Instance::WaspM64KTail;
        if(s.m >= 128)
            return Instance::WaspM128KTail;
    }

    if(s.n >= 128 && s.k >= 1024 && s.n % 16 == 0 && s.k % 16 == 0 &&
       (s.n % 32 != 0 || s.k % 128 != 0))
    {
        if(s.m == 2 || s.m == 4 || s.m == 8)
        {
            if((s.m == 2 || s.m == 4) && s.n % 32 != 0 && s.k == 1536 && s.groups >= 128)
                return Instance::WaspM16MaskedNTail;
            if(s.n % 32 != 0 && s.k % 512 == 0 && s.k <= 2048 && s.groups >= 128)
                return Instance::WaspM16MaskedNTail;
            return Instance::Reg_Tile4_K128_Safe;
        }
        if(s.m == 16)
            return (s.n % 32 != 0 && s.k % 512 == 0 && s.groups >= 128)
                       ? Instance::WideB_M16W4_NTail
                       : Instance::WaspM16MaskedNTail;
        if(s.m == 32)
        {
            if(s.n % 32 != 0 && s.k % 512 == 0 && s.groups >= 128)
                return Instance::WideB_M32W4_NTail;
            return s.k % 128 != 0 ? Instance::WaspM32KTailW2 : Instance::WaspM32MaskedNTail;
        }
        if(s.m == 64)
        {
            if(s.n % 32 != 0 && s.groups >= 128 && s.k >= 1536)
                return s.k % 512 == 0 ? Instance::WaspM64MaskedNTail : Instance::WideB_M64_NTail;
            return s.k % 128 != 0 ? Instance::WaspM64KTail : Instance::WaspM64MaskedNTail;
        }
        if(s.m >= 128)
            return s.k % 128 != 0 ? Instance::WaspM128KTail : Instance::WaspM128MaskedNTail;
    }

    if(s.m == 1)
        return select_small_m_decode(s);
    if(s.m <= 4 && s.k >= 1024 && s.k % 16 == 0)
        return Instance::Dot_M4_K8;
    if(s.k % 32 != 0)
        return Instance::Fallback_Elem;
    if(s.m <= 16)
        return s.ctas_for_tile(16, 32) >= 128 ? Instance::Tiled_1x2W4 : Instance::Tiled_1x2W4;
    if(s.k % 128 == 0 && s.m >= 32 && s.n >= 128)
        return (s.m >= 128 && s.n % 256 == 0 && s.ctas_for_tile(64, 256) >= 256)
                   ? Instance::Tiled_2x4W2
                   : Instance::Tiled_2x4W2;
    return Instance::Tiled_2x4W2;
}

constexpr Instance select_m16_decode(const Selection& s)
{
    const int cus              = s.compute_units > 0 ? s.compute_units : w4a8_tuning_config::GFX936_DEFAULT_NUM_CU;
    const std::int64_t tiles16 = s.ctas_for_tile(16, 128);
    if(s.k <= 1024)
    {
        if(s.k == 1024 && s.n >= 4096 && s.columns >= 65536 &&
           s.columns <= 131072)
            return Instance::WideB_M16W4_Sub256_BO1;
        if(s.k == 1024 && tiles16 >= 2048)
            return Instance::WideB_M16W4_Sub256_BO1;
        if(s.k == 1024 && tiles16 >= 1024)
            return Instance::Reg_Tile4_K256;
        return Instance::WideB_M16W4_Sub256_BO1;
    }
    if(s.k == 1536)
    {
        if(s.n >= 4096 && s.columns >= 65536 && s.columns < 131072)
            return Instance::WideB_M16W4_N1_BO1;
        if(s.columns >= 32768)
            return Instance::WideB_M16W4_Sub256_BO1;
        return s.n >= 1536 ? Instance::WideB_M16W4_Sub256_BO1 : Instance::WideB_M16W4_Sub256_BO1;
    }
    if(s.k == 2048)
    {
        if(s.columns < 32768)
            return Instance::Reg_Narrow_K256;
        if(s.n >= 4096 && s.columns >= 49152 && s.columns <= 65536)
            return Instance::WideB_M16W4_N1_BO1;
        if(s.columns >= 65536 && s.n >= 2048)
            return Instance::WideB_M16W4_Sub256_BO1;
        return Instance::WideB_M16W4_Sub256_BO1;
    }
    if(s.k % 512 == 0)
    {
        if(s.k >= 6144 && (s.columns >= 49152 || s.groups >= 16))
            return Instance::WideB_M16W2K2_Sub256_BO1;
        if(tiles16 < 3 * cus && s.n < 4096)
            return Instance::WideB_M16W4_N1_BO1;
        if(s.k == 4096 && s.columns >= 65536 && s.groups <= 16)
            return Instance::WideB_M16W4_Sub256_BO1;
        if(s.k >= 4096 || s.columns >= 32768)
            return Instance::WideB_M16W4_Sub256_BO1;
        return s.columns < 24576 ? Instance::WideB_M16W4_N1_BO1 : Instance::WideB_M16W4_Sub256_BO1;
    }
    if(s.k == 2304)
        return Instance::WideB_M16W4_KTail_MaskM;
    // Four teams require a multiple of 512, already handled above.
    return s.k % 256 == 0 ? Instance::WideB_M16W4_Sub256_BO1 : Instance::WideB_M16W4_Sub256_BO1;
}

constexpr Instance select_m32_decode(const Selection& s)
{
    if(s.k <= 1024)
    {
        if((s.k == 512 || s.k == 1024) && s.columns >= 65536)
            return Instance::WideB_M32W4_Sub256_BO5;
        if(s.columns >= 65536)
            return Instance::WideB_M32W4_BK256_DirectB_Slc;
        if(s.columns == 32768)
            return Instance::WideB_M32W4_BO1;
        return Instance::WaspM32KTailW2;
    }
    if(s.k == 1536)
    {
        if(s.columns < 32768)
            return Instance::WideB_M32W4_BO1;
        return s.columns >= 49152 ? Instance::WideB_M32W4_BO1 : Instance::WideB_M32W4_BO1;
    }
    if(s.k == 2048)
    {
        if(s.columns < 32768)
            return Instance::WideB_M32W4_N1_DirectB_Slc;
        if(s.n >= 6144 && s.groups <= 16)
            return Instance::WideB_M32W4_Sub256_BO5;
        if(s.n >= 4096 && s.columns <= 98304)
            return Instance::WideB_M32W4_Sub256_BO5;
        if(s.columns >= 49152)
            return Instance::WideB_M32W4_BO1;
        return Instance::WideB_M32W4_BO1;
    }
    if(s.k % 512 == 0)
    {
        if(s.k >= 6144 && s.columns >= 98304)
            return Instance::WideB_M32W4_Sub256_BO1_X18;
        if(s.k == 3584 && s.columns >= 131072)
            return Instance::WideB_M32W4_Sub256_BO1_X18;
        if(s.k >= 4096)
            return s.columns < 32768 ? Instance::WideB_M32W4_N1_BO1
                                     : Instance::WideB_M32W4_Sub256_BO1;
        return s.columns < 32768 ? Instance::WideB_M32W4_N1_BO1 : Instance::WideB_M32W4_BO1;
    }
    return s.k % 256 == 0 ? Instance::WideB_M32W4_BO1 : Instance::WideB_M32W4_BO1;
}

constexpr Instance select_m64_decode(const Selection& s)
{
    if(s.k <= 1024)
    {
        if(s.k == 1024 && s.columns >= 262144)
            return Instance::WideB_M64W4_BO5;
        if(s.groups <= 8 || s.columns >= 262144 || (s.k == 512 && s.groups >= 64))
            return s.k == 512 ? Instance::WideB_M64W4_BK256_BO5_Swz : Instance::WideB_M64W8_N1_BK256_DirectB_Slc;
        if(s.k == 512)
            return Instance::WideB_M64W4_BK256_BO5_Swz;
        return s.k == 1024 ? Instance::WideB_M64W4_Sub256_BO5_Swz : Instance::WideB_M64W4_Sub256_BO5_Swz;
    }
    if(s.k == 1536)
    {
        if(s.n >= 3072 && s.columns >= 49152 && s.groups < 32)
            return Instance::WideB_M64W4_BO5;
        if(s.columns == 98304 && s.n >= 3072)
            return Instance::WideB_M64W8_Sub256_BO5_Swz;
        if(s.columns >= 65536)
            return Instance::WideB_M64W4_Sub256_BO5_Swz;
        return Instance::WaspM64P4W4Fk1536;
    }
    if(s.k == 2048)
    {
        if(s.n >= 6144 && s.groups <= 16)
            return Instance::WideB_M64W4_BO5;
        if(s.n >= 4096 && s.groups <= 8)
            return Instance::WideB_M64W8_Sub256_BO5_Swz;
        if(s.n >= 1536 && s.columns >= 32768)
            return Instance::WideB_M64W4_BO1_EB2;
        if(s.columns < 16384)
            return Instance::WaspM64SplitK2W4;
        return s.columns < 49152 ? Instance::WideB_M64W4_BK256_BO1 : Instance::WideB_M64W4_BO1_EB2;
    }
    if(s.k == 3072)
        return s.columns >= 32768 ? Instance::WideB_M64W4_BO1_EB2 : Instance::WideB_M64W4_Sub256_BO5_Swz;
    // Deep K >= 3584
    if(s.groups <= 8 && s.n >= 4096)
        return (s.k == 4096 || s.k == 7168) ? Instance::WideB_M64W8_Sub256_BO5_Swz
                                            : Instance::WideB_M64W8_Sub256_BO5_Swz;
    if(s.columns >= 24576)
        return (s.k >= 6144 && s.groups >= 64 && s.n >= 4096) ? Instance::WideB_M64W4_Sub256_BO1
                                                               : Instance::WideB_M64W4_BO1_EB2;
    return Instance::WideB_M64W4_Sub256_BO5_Swz;
}

constexpr Instance select_m128_decode(const Selection& s)
{
    const int cus = s.compute_units > 0 ? s.compute_units : w4a8_tuning_config::GFX936_DEFAULT_NUM_CU;
    if(s.k <= 1024)
    {
        if(s.n >= 512 && s.groups >= 64)
            return s.k == 512 ? Instance::WideB_M64W4_BK256_BO5_Swz : Instance::WideB_M64W8_N1_BK256_DirectB_Slc;
        return Instance::WaspM128N128Wide;
    }
    if(s.k == 1536)
    {
        if(s.n >= 3072 && s.n % 256 == 0 && s.ctas_for_tile(128, 256) >= 2 * cus)
            return Instance::WaspM128N256P4;
        return Instance::WaspM128N128Wide;
    }
    if(s.k == 2048)
    {
        if((s.n >= 6144 || s.columns >= 131072 ||
                                     (s.n <= 1024 && s.columns >= 65536)))
            return Instance::WideB_M128W4_BO5_EB2_Swz;
        if(s.n % 256 == 0 && s.columns >= 131072)
            return s.groups >= 48 ? Instance::WaspM128N256P4
                                  : Instance::WaspM128N256P4;
        if(s.n % 256 == 0 && s.columns >= 32768)
            return Instance::WaspM128N256ShortFk2048;
        return Instance::WaspM128N128Wide;
    }
    if(s.k == 3072 || s.k == 3584)
    {
        if(s.n >= 3072 && s.k == 3072 &&
           (s.groups <= 16 || s.n >= 7168))
            return Instance::WideB_M128W4_BO5_EB2_Swz;
        if(s.n % 256 == 0)
        {
            if(s.groups >= 32)
                return Instance::WaspM128N256P4;
            return s.k == 3072 ? Instance::WaspM128N256P4 : Instance::WaspM128N256P4;
        }
        return Instance::WaspM128N256P4;
    }
    // Twelve or more BK=512 stages favor streaming the packed B and C tiles.
    const Instance wide = s.k >= 6144 ? Instance::WideB_M128W8_PingPongA_Slc
                                      : Instance::WideB_M128W8_PrefetchStage;
    const std::int64_t ctas_w256 = s.ctas_for_tile(128, 256);
    if(s.k == 4096 && ctas_w256 <= 64 && s.n < 4096)
        return Instance::WaspM128N128Plain;
    if(s.k % 512 == 0 && s.n >= 2048)
    {
        if(s.n < 4096 && ctas_w256 < 2 * cus)
            return Instance::WideB_M128W4_BO5_EB2_Swz;
        // Wider BN=256 (WavesN=8) amortizes A loads when CTAs stay compact or at deep K >= 6144
        // with high groups where HBM A reuse dominates.
        if(ctas_w256 <= 2 * cus || (s.k >= 7168 && s.groups >= 24) ||
           (s.k >= 6144 && s.n >= 4096 && s.groups >= 64))
            return wide;
        if(s.n >= 3072 && s.k <= 7168)
            return Instance::WideB_M128W4_BO5_EB2_Swz;
    }
    if(s.n % 256 == 0 && s.groups >= 16)
        return wide;
    return Instance::WideB_M128W4_BK256_DirectB;
}

constexpr Instance select_optimized_instance(const GroupedGemmProblem& problem,
                                             int max_m,
                                             int compute_units,
                                             const W4a8NtSelectionDomain& domain)
{
    if(!domain.uniform_nonempty || !domain.aligned_strides || max_m <= 0 || problem.n.extent <= 0 ||
       problem.k.extent <= 0 || problem.group_count <= 0)
        return Instance::none;

    const int m = max_m;
    const int n = static_cast<int>(problem.n.extent);
    const int k = static_cast<int>(problem.k.extent);
    const int g = problem.group_count;
    const Selection s{m, n, k, g, compute_units, std::int64_t{g} * n, domain};

    if(m >= 256 && m % 256 == 0 && n >= 256 && n % 32 == 0 && k % 128 == 0)
    {
        const Instance prefill = select_prefill(s);
        if(prefill != Instance::none)
            return prefill;
    }
    if(k % 128 != 0 || n % 128 != 0 || n < 128)
        return select_unaligned_decode(s);

    if(domain.dense_operands && s.has_80_cu() && m <= 128 && n % 256 == 0)
    {
        const Instance tuned = w4a8_nt_tuning::select_dense_decode_grid(m, n, k, s.columns);
        if(tuned != Instance::none)
            return tuned;
    }

    if(m <= 8)
        return select_small_m_decode(s);
    if(m == 16)
        return select_m16_decode(s);
    if(m == 32)
        return select_m32_decode(s);
    if(m == 64)
        return select_m64_decode(s);
    if(m == 128 || m == 256)
        return select_m128_decode(s);

    return n >= 768 ? Instance::WaspM256N384 : Instance::WaspM256N256;
}

} // namespace w4a8_selector_detail

constexpr W4a8NtInstanceKey select_w4a8_nt_base_instance(const GroupedGemmProblem& problem,
                                                         int max_m,
                                                         const W4a8NtSelectionDomain& domain)
{
    using Instance = W4a8NtInstanceKey;
    const int n    = static_cast<int>(problem.n.extent);
    const int k    = static_cast<int>(problem.k.extent);
    if(domain.aligned_strides && k >= 128 && n >= 128 && max_m >= 64)
        return Instance::WaspRaggedMaskedFallback;
    if(k % 16 != 0)
        return Instance::Fallback_Elem;
    if(max_m <= 4)
        return Instance::Dot_M4_K8;
    if(max_m <= 16)
        return Instance::Tiled_1x2W4;
    return Instance::Tiled_2x4W2;
}

inline std::uint32_t select_w4a8_nt_instance(const GroupedGemmProblem& problem,
                                             int max_m,
                                             int compute_units,
                                             const W4a8NtSelectionDomain& domain)
{
    const auto optimized =
        w4a8_selector_detail::select_optimized_instance(problem, max_m, compute_units, domain);
    const auto selected = optimized == W4a8NtInstanceKey::none
                              ? select_w4a8_nt_base_instance(problem, max_m, domain)
                              : optimized;
    return w4a8_nt_public_id(selected, domain.fp16_output);
}

} // namespace ck_tile
