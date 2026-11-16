// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_test_input.hpp"
// Optional test reference. Never used to compute the timed CK result.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <iomanip>

namespace int8_nn_reference {
inline void hip_check(hipError_t status)
{
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}
inline void blas_check(hipblasStatus_t status)
{
    if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hipBLASLt reference error " +
                                 std::to_string(static_cast<int>(status)));
}
static __global__ void fill_input(std::int8_t* data, std::uint64_t count, std::uint32_t seed)
{
    for (std::uint64_t x = blockIdx.x * blockDim.x + threadIdx.x; x < count;
         x += gridDim.x * blockDim.x)
    {
        data[x] = ck_int8_nn_test_input::value(x, seed);
    }
}
inline void initialize(void* data, std::uint64_t count, std::uint32_t seed)
{
    hipLaunchKernelGGL(fill_input,
                       dim3(2048),
                       dim3(256),
                       0,
                       nullptr,
                       static_cast<std::int8_t*>(data),
                       count,
                       seed);
    hip_check(hipGetLastError());
}
} // namespace int8_nn_reference
