// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"
#include <cstdint>

namespace ck_tile {
namespace group_gemm_bf16_bits {

constexpr uint32_t DiscardedBits          = 16U;
constexpr uint32_t RoundToNearestEvenBias = 0x7fffU;
constexpr uint32_t Fp32MagnitudeMask      = 0x7fffffffU;
constexpr uint32_t Fp32Infinity           = 0x7f800000U;
constexpr uint32_t Fp32HighHalfMask       = 0xffff0000U;
constexpr uint32_t Fp32QuietNanBit        = 0x00400000U;
constexpr uint32_t Bf16QuietNanBit        = 0x40U;

} // namespace group_gemm_bf16_bits

// Inline-asm RNE rounding returning shifted-unaligned 32-bit value (caller reads >> 16).
CK_TILE_DEVICE uint32_t f32_to_bf16_bits_rne_asm(float value)
{
    const uint32_t bits = bit_cast<uint32_t>(value);
#if defined(__gfx936__)
    uint32_t lsb, rounded;
    asm volatile("v_bfe_u32 %[lsb], %[bits], 16, 1\n\t"
                 "v_add3_u32 %[rounded], %[bits], %[bias], %[lsb]"
                 : [lsb] "=&v"(lsb), [rounded] "=&v"(rounded)
                 : [bits] "v"(bits), [bias] "s"(group_gemm_bf16_bits::RoundToNearestEvenBias));
    return rounded;
#else
    return bits + group_gemm_bf16_bits::RoundToNearestEvenBias + ((bits >> 16) & 1U);
#endif
}

CK_TILE_DEVICE uint16_t f32_to_bf16_rne(float value)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    const uint32_t bits    = bit_cast<uint32_t>(value);
    const uint32_t rounded = bits + group_gemm_bf16_bits::RoundToNearestEvenBias + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(rounded >> group_gemm_bf16_bits::DiscardedBits);
#else
    return bit_cast<uint16_t>(type_convert<bf16_t>(value));
#endif
}

// Keep the BF16 result in the high half for v_perm_b32 and d16_hi stores.
// The low 16 bits are unspecified.
CK_TILE_DEVICE uint32_t f32_to_bf16_rne_safe_hi(float value)
{
    const uint32_t bits = bit_cast<uint32_t>(value);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    using namespace group_gemm_bf16_bits;
    const uint32_t rounded = bits + RoundToNearestEvenBias + ((bits >> DiscardedBits) & 1U);
    const uint32_t quiet   = bits | Fp32QuietNanBit;
    // Class mask 3 selects both signaling and quiet NaNs. Keep the sign and upper payload.
    uint64_t nan_mask;
    uint32_t result;
    asm("v_cmp_class_f32 %0, %2, 3\n\t"
        "v_cndmask_b32 %1, %3, %4, %0"
        : "=&s"(nan_mask), "=v"(result)
        : "v"(value), "v"(rounded), "v"(quiet));
    return result;
#else
    if((bits & group_gemm_bf16_bits::Fp32MagnitudeMask) > group_gemm_bf16_bits::Fp32Infinity)
        return bits | group_gemm_bf16_bits::Fp32QuietNanBit;
    return f32_to_bf16_bits_rne_asm(value);
#endif
}

CK_TILE_DEVICE uint16_t f32_to_bf16_rne_safe(float value)
{
    return static_cast<uint16_t>(f32_to_bf16_rne_safe_hi(value) >>
                                 group_gemm_bf16_bits::DiscardedBits);
}

CK_TILE_DEVICE uint32_t f32x2_to_bf16x2_rne_safe(float first, float second)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    // Bytes 2,3 of first form the low BF16. Bytes 2,3 of second form the high BF16.
    return __builtin_amdgcn_perm(
        f32_to_bf16_rne_safe_hi(second), f32_to_bf16_rne_safe_hi(first), 0x07060302);
#else
    return static_cast<uint32_t>(f32_to_bf16_rne_safe(first)) |
           (static_cast<uint32_t>(f32_to_bf16_rne_safe(second)) << 16U);
#endif
}

CK_TILE_DEVICE uint32_t f32x2_to_bf16x2_rne(float v0, float v1)
{
    return static_cast<uint32_t>(f32_to_bf16_rne(v0)) |
           (static_cast<uint32_t>(f32_to_bf16_rne(v1)) << 16U);
}

} // namespace ck_tile
