// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include <cstdint>

namespace ck_tile {
namespace grouped_gemm_reference {

// Each sampled output is independently reduced from raw bytes. Sample the first
// and last element of each expert, then use disjoint strata for interior points.
struct W4A16Shape
{
    int g, m, n, k;
    size_t c_stride, guard;
    CK_TILE_HOST_DEVICE size_t index(size_t t, size_t count) const
    {
        const size_t mn = static_cast<size_t>(m) * n;
        if(count == mn * g)
            return t;
        if(count < 2u * g)
            return t * (mn * g - 1) / (count > 1 ? count - 1 : 1);
        const size_t group  = t % g;
        const size_t local  = t / g;
        const size_t points = count / g + (group < count % g);
        return group * mn + local * (mn - 1) / (points - 1);
    }
};

template <class T>
__global__ void gpu_check_w4a16_bf16_nn(const T* a,
                                        const uint8_t* b,
                                        const T* scales,
                                        const T* c,
                                        W4A16Shape shape,
                                        size_t checks,
                                        unsigned long long* failures)
{
    __shared__ float partial[256];
    const auto lane = threadIdx.x;
    const size_t n = shape.n, k = shape.k;
    for(size_t t = blockIdx.x; t < checks; t += gridDim.x)
    {
        const auto idx   = shape.index(t, checks);
        const auto group = idx / (shape.m * n);
        const auto col   = idx % n;
        float sum        = 0;
        for(size_t j = lane; j < k; j += blockDim.x)
        {
            const uint8_t packed = b[(group * (k / 2) + j / 2) * n + col];
            const int q          = (j & 1) ? packed >> 4 : packed & 15;
            sum += type_convert<float>(a[(idx / n) * k + j]) * static_cast<float>(q - 8);
        }
        partial[lane] = sum;
        __syncthreads();
        for(unsigned i = blockDim.x / 2; i; i /= 2)
        {
            if(lane < i)
                partial[lane] += partial[lane + i];
            __syncthreads();
        }
        if(lane == 0)
        {
            const float scaled = partial[0] * type_convert<float>(scales[group * n + col]);
            const float ref    = type_convert<float>(type_convert<T>(scaled));
            const float got =
                type_convert<float>(c[group * shape.c_stride + shape.guard + idx % (shape.m * n)]);
            if(!__builtin_isfinite(got) || !__builtin_isfinite(ref) ||
               fabsf(got - ref) > fmaxf(0.01f, 0.02f * fabsf(ref)))
                atomicAdd(failures, 1ull);
        }
        __syncthreads();
    }
}
} // namespace grouped_gemm_reference
} // namespace ck_tile
