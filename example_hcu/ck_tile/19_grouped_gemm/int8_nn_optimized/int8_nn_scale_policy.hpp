// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_types.hpp"

namespace ck_tile {

// 1. Scalar scale multiply & conversion to BF16 (raw uint16_t bit pattern)
CK_TILE_DEVICE uint16_t scale_elem_to_bf16(int32_t acc, float sa, float sb)
{
    const float f = static_cast<float>(acc) * (sa * sb);
    return bit_cast<uint16_t>(int8_nn_scale_bf16(f));
}

// 2. 2-element BF16 packed to uint32 (4 bytes)
CK_TILE_DEVICE uint32_t pack_2x_bf16(uint16_t b0, uint16_t b1)
{
    return (static_cast<uint32_t>(b1) << 16) | static_cast<uint32_t>(b0);
}

// 3. 4-element BF16 packed to uint64 (8 bytes)
CK_TILE_DEVICE uint64_t pack_4x_bf16(uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3)
{
    const uint32_t p0 = pack_2x_bf16(b0, b1);
    const uint32_t p1 = pack_2x_bf16(b2, b3);
    return (static_cast<uint64_t>(p1) << 32) | static_cast<uint64_t>(p0);
}

// 4. Vectorized 4-element scale multiply and pack to uint64 (64-bit store)
template <typename V4Type>
CK_TILE_DEVICE uint64_t scale_vec4_to_bf16x4_packed(
    const V4Type& v, float sa, const ext_vector_t<float, 4>& sb4)
{
    const uint16_t b0 = scale_elem_to_bf16(v[0], sa, sb4[0]);
    const uint16_t b1 = scale_elem_to_bf16(v[1], sa, sb4[1]);
    const uint16_t b2 = scale_elem_to_bf16(v[2], sa, sb4[2]);
    const uint16_t b3 = scale_elem_to_bf16(v[3], sa, sb4[3]);
    return pack_4x_bf16(b0, b1, b2, b3);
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
