// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
namespace ck_int8_nn_test_input {
// Shared only by optional validation and benchmark code; never GEMM arithmetic.
// Indices are local to each group; seeds are 0x11939+g (A), 0x23872+g (B).
__host__ __device__ inline std::int8_t value(std::uint64_t index, std::uint32_t seed)
{
    std::uint32_t v = static_cast<std::uint32_t>(index) ^ seed;
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    v ^= v >> 16;
    return static_cast<std::int8_t>(static_cast<int>(v % 41) - 20);
}
} // namespace ck_int8_nn_test_input
