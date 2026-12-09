// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <cstdint>
#include <cstring>

inline uint16_t grouped_gemm_float_to_half_bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp        = (bits >> 23) & 0xffu;
    uint32_t mant       = bits & 0x7fffffu;

    if(exp == 0xffu)
    {
        return static_cast<uint16_t>(sign | (mant == 0 ? 0x7c00u : 0x7e00u));
    }

    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if(half_exp >= 0x1f)
    {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if(half_exp <= 0)
    {
        if(half_exp < -10)
        {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
        uint32_t half_mant   = mant >> shift;
        const uint32_t round = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if(round > halfway || (round == halfway && (half_mant & 1u) != 0))
        {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    uint32_t half = sign | (static_cast<uint32_t>(half_exp) << 10) | (mant >> 13);
    const uint32_t round = mant & 0x1fffu;
    if(round > 0x1000u || (round == 0x1000u && (half & 1u) != 0))
    {
        ++half;
    }
    return static_cast<uint16_t>(half);
}
