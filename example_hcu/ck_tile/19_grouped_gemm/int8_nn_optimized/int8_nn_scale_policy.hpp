// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_types.hpp"

namespace ck_tile {

// 1. Scalar scale multiply & fast conversion to OutDataType (raw uint16_t bit pattern)
template <typename OutDataType>
CK_TILE_DEVICE uint16_t scale_elem_to_u16(int32_t acc, float sa, float sb)
{
    const float f = static_cast<float>(acc) * (sa * sb);
    return bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
}

// 2. 2-element 16-bit output packed to uint32 (4 bytes)
CK_TILE_DEVICE uint32_t pack_2x_u16(uint16_t b0, uint16_t b1)
{
    return (static_cast<uint32_t>(b1) << 16) | static_cast<uint32_t>(b0);
}

// 3. 4-element 16-bit output packed to uint64 (8 bytes)
CK_TILE_DEVICE uint64_t pack_4x_u16(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3)
{
    const uint32_t p0 = pack_2x_u16(b0, b1);
    const uint32_t p1 = pack_2x_u16(b2, b3);
    return (static_cast<uint64_t>(p1) << 32) | static_cast<uint64_t>(p0);
}

// 4. Vectorized 4-element scale multiply and pack to uint64 (64-bit store)
template <typename OutDataType, typename V4Type>
CK_TILE_DEVICE uint64_t scale_vec4_to_u16x4_packed(
    const V4Type& v, float sa, const ext_vector_t<float, 4>& sb4)
{
    const float c0 = sa * sb4[0];
    const float c1 = sa * sb4[1];
    const float c2 = sa * sb4[2];
    const float c3 = sa * sb4[3];

    const float f0 = static_cast<float>(v[0]) * c0;
    const float f1 = static_cast<float>(v[1]) * c1;
    const float f2 = static_cast<float>(v[2]) * c2;
    const float f3 = static_cast<float>(v[3]) * c3;

    if constexpr (std::is_same_v<OutDataType, bf16_t>)
    {
        uint32_t b0 = bit_cast<uint32_t>(f0);
        uint32_t b1 = bit_cast<uint32_t>(f1);
        uint32_t b2 = bit_cast<uint32_t>(f2);
        uint32_t b3 = bit_cast<uint32_t>(f3);

        b0 += 0x7fffU + ((b0 >> 16) & 1U);
        b1 += 0x7fffU + ((b1 >> 16) & 1U);
        b2 += 0x7fffU + ((b2 >> 16) & 1U);
        b3 += 0x7fffU + ((b3 >> 16) & 1U);

        const uint32_t p0 = (b1 & 0xffff0000U) | (b0 >> 16);
        const uint32_t p1 = (b3 & 0xffff0000U) | (b2 >> 16);

        return (static_cast<uint64_t>(p1) << 32) | static_cast<uint64_t>(p0);
    }
    else
    {
        const uint16_t u0 = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f0));
        const uint16_t u1 = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f1));
        const uint16_t u2 = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f2));
        const uint16_t u3 = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f3));
        return pack_4x_u16(u0, u1, u2, u3);
    }
}

// 5. Sliced Scale Tile Policy using CK-Tile Repeat dimension and vector loading
template <int VectorSize = 4>
struct SlicedScaleTilePolicy
{
    using FVector = ext_vector_t<float, VectorSize>;

    // Vectorized load of col scale (scale_b) slice with boundary check
    CK_TILE_DEVICE static FVector load_scale_b_vector(const float* base, int start_idx, int max_len)
    {
        FVector result{};
        if (start_idx + VectorSize <= max_len)
        {
            __builtin_memcpy(&result, base + start_idx, sizeof(FVector));
        }
        else
        {
#pragma unroll
            for (int i = 0; i < VectorSize; ++i)
            {
                result[i] = (start_idx + i < max_len) ? base[start_idx + i] : 0.0f;
            }
        }
        return result;
    }

    // Scalar load of row scale (scale_a) with boundary check
    CK_TILE_DEVICE static float load_scale_a_elem(const float* base, int idx, int max_len)
    {
        return (idx < max_len) ? base[idx] : 0.0f;
    }
};

} // namespace ck_tile
