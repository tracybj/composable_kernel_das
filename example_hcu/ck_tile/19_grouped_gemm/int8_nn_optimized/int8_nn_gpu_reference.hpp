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
static __global__ void compare_output(const std::int32_t* out,
                                      const std::int32_t* ref,
                                      std::uint64_t M,
                                      std::uint64_t N,
                                      std::uint64_t stride,
                                      unsigned long long offset,
                                      unsigned long long* stats)
{
    for (std::uint64_t x = blockIdx.x * blockDim.x + threadIdx.x; x < M * N;
         x += gridDim.x * blockDim.x)
    {
        const auto p          = (x / N) * stride + x % N;
        const long long delta = static_cast<long long>(out[p]) - ref[p];
        if (delta != 0)
        {
            if (offset + x == 0)
                printf("FIRST_MISMATCH out=%d (0x%08x) ref=%d delta=%lld\n", out[p], static_cast<unsigned int>(out[p]), ref[p], delta);
            atomicAdd(stats, 1ULL);
            atomicMin(stats + 1, offset + static_cast<unsigned long long>(x));
            atomicMax(stats + 2, static_cast<unsigned long long>(delta < 0 ? -delta : delta));
        }
    }
}
static __global__ void corrupt_one(std::int32_t* data)
{
    if (threadIdx.x == 0)
        data[0] ^= 1;
}

template <typename Desc>
bool check_all(const std::vector<Desc>& descs)
{
    hipblasLtHandle_t handle               = nullptr;
    hipblasLtMatmulDesc_t operation        = nullptr;
    hipblasLtMatmulPreference_t preference = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    blas_check(hipblasLtCreate(&handle));
    blas_check(hipblasLtMatmulDescCreate(&operation, HIPBLAS_COMPUTE_32I, HIP_R_32I));
    hipblasOperation_t op = HIPBLAS_OP_N;
    blas_check(
        hipblasLtMatmulDescSetAttribute(operation, HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
    blas_check(
        hipblasLtMatmulDescSetAttribute(operation, HIPBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)));
    blas_check(hipblasLtMatmulPreferenceCreate(&preference));
    const std::size_t workspace_bytes = 256ULL << 20;
    blas_check(hipblasLtMatmulPreferenceSetAttribute(preference,
                                                     HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &workspace_bytes,
                                                     sizeof(workspace_bytes)));
    void* workspace           = nullptr;
    void* reference           = nullptr;
    unsigned long long* stats = nullptr;
    hip_check(hipMalloc(&workspace, workspace_bytes));
    hip_check(hipMalloc(&stats, 3 * sizeof(unsigned long long)));
    unsigned long long result[3] = {0, ~0ULL, 0};
    hip_check(hipMemcpy(stats, result, sizeof(result), hipMemcpyHostToDevice));
    std::size_t allocated = 0;
    std::tuple<int, int, int, int, int, int> previous{-1, -1, -1, -1, -1, -1};
    hipblasLtMatmulHeuristicResult_t algorithm{};
    const std::int32_t alpha = 1, beta = 0;
    unsigned long long checked = 0;
    for (std::size_t i = 0; i < descs.size(); ++i)
    {
        const auto& d  = descs[i];
        const auto key = std::make_tuple(d.M, d.N, d.K, d.stride_A, d.stride_B, d.stride_C);
        if (key != previous)
        {
            if (la)
                blas_check(hipblasLtMatrixLayoutDestroy(la));
            if (lb)
                blas_check(hipblasLtMatrixLayoutDestroy(lb));
            if (lc)
                blas_check(hipblasLtMatrixLayoutDestroy(lc));
            // C^T[N,M] = B^T[N,K] A^T[K,M], both operand views column-major.
            blas_check(hipblasLtMatrixLayoutCreate(&la, HIP_R_8I, d.N, d.K, d.stride_B));
            blas_check(hipblasLtMatrixLayoutCreate(&lb, HIP_R_8I, d.K, d.M, d.stride_A));
            blas_check(hipblasLtMatrixLayoutCreate(&lc, HIP_R_32I, d.N, d.M, d.stride_C));
            int count = 0;
            blas_check(hipblasLtMatmulAlgoGetHeuristic(
                handle, operation, la, lb, lc, lc, preference, 1, &algorithm, &count));
            if (count == 0)
                throw std::runtime_error("No hipBLASLt INT8 reference algorithm");
            previous = key;
        }
        const auto bytes = static_cast<std::size_t>(d.M) * d.stride_C * sizeof(std::int32_t);
        if (bytes > allocated)
        {
            if (reference)
                hip_check(hipFree(reference));
            hip_check(hipMalloc(&reference, bytes));
            allocated = bytes;
        }
        hip_check(hipMemset(reference, 0, bytes));
        blas_check(hipblasLtMatmul(handle,
                                   operation,
                                   &alpha,
                                   d.b_ptr,
                                   la,
                                   d.a_ptr,
                                   lb,
                                   &beta,
                                   reference,
                                   lc,
                                   reference,
                                   lc,
                                   &algorithm.algo,
                                   workspace,
                                   workspace_bytes,
                                   nullptr));
        if (i == 0 && std::getenv("CK_INT8_GPU_INJECT_ERROR"))
            hipLaunchKernelGGL(
                corrupt_one, dim3(1), dim3(1), 0, nullptr, static_cast<std::int32_t*>(d.c_ptr));
        hipLaunchKernelGGL(compare_output,
                           dim3(4096),
                           dim3(256),
                           0,
                           nullptr,
                           static_cast<const std::int32_t*>(d.c_ptr),
                           static_cast<const std::int32_t*>(reference),
                           static_cast<std::uint64_t>(d.M),
                           static_cast<std::uint64_t>(d.N),
                           static_cast<std::uint64_t>(d.stride_C),
                           checked,
                           stats);
        hip_check(hipGetLastError());
        checked += static_cast<unsigned long long>(d.M) * d.N;
    }
    hip_check(hipDeviceSynchronize());
    hip_check(hipMemcpy(result, stats, sizeof(result), hipMemcpyDeviceToHost));
    std::cout << "GPU_VERIFY groups=" << descs.size() << " checked=" << checked
              << " mismatches=" << result[0] << " max_abs=" << result[2]
              << " first_bad=" << result[1] << " reference=hipBLASLt_INT32" << std::endl;
    hip_check(hipFree(reference));
    hip_check(hipFree(workspace));
    hip_check(hipFree(stats));
    if (la)
        blas_check(hipblasLtMatrixLayoutDestroy(la));
    if (lb)
        blas_check(hipblasLtMatrixLayoutDestroy(lb));
    if (lc)
        blas_check(hipblasLtMatrixLayoutDestroy(lc));
    blas_check(hipblasLtMatmulPreferenceDestroy(preference));
    blas_check(hipblasLtMatmulDescDestroy(operation));
    blas_check(hipblasLtDestroy(handle));
    return result[0] == 0;
}
// Explicit test mode: reuse input allocations across alternating measurements.
// Every timed route still receives a complete INT32 reference comparison.
template <typename Desc, typename Launch>
bool screen_all(const char* requested, const std::vector<Desc>& descs, Launch launch)
{
    std::vector<std::string> routes;
    std::stringstream input(requested);
    std::string route;
    while (std::getline(input, route, ','))
    {
        if (route.empty() ||
            route.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
                std::string::npos)
            throw std::runtime_error("Invalid INT8 screen route");
        routes.push_back(route);
    }
    if (routes.empty())
        throw std::runtime_error("Empty INT8 screen");
    const char* original         = std::getenv("CK_INT8_NN_EXPERIMENT");
    const bool had_original      = original != nullptr;
    const std::string saved      = original ? original : "";
    const char* requested_trials = std::getenv("CK_INT8_NN_SCREEN_TRIALS");
    const int trials             = requested_trials ? std::atoi(requested_trials) : 3;
    if (trials < 1 || trials > 20)
        throw std::runtime_error("INT8 screen trials out of range");
    bool pass = true;
    for (int trial = 0; trial < trials && pass; ++trial)
    {
        for (std::size_t j = 0; j < routes.size(); ++j)
        {
            const auto& name = routes[trial % 2 ? routes.size() - 1 - j : j];
            if (name == "baseline")
                unsetenv("CK_INT8_NN_EXPERIMENT");
            else
                setenv("CK_INT8_NN_EXPERIMENT", name.c_str(), 1);
            // A fresh sentinel prevents a previous route's correct C from
            // masking a route that omits stores. Repeat a single untimed
            // correctness launch after timing for the same reason.
            const auto poison = [&]() {
                for (const auto& d : descs)
                    hip_check(hipMemset(d.c_ptr,
                                        0xa5,
                                        static_cast<std::size_t>(d.M) * d.stride_C *
                                            sizeof(std::int32_t)));
            };
            poison();
            const float ms = launch(true);
            poison();
            launch(false);
            pass = std::isfinite(ms) && ms > 0 && check_all(descs);
            std::cout << "INT8_SCREEN trial=" << trial << " route=" << name
                      << " ms=" << std::setprecision(9) << ms << " passed=" << pass << std::endl;
            if (!pass)
                break;
        }
    }
    if (had_original)
        setenv("CK_INT8_NN_EXPERIMENT", saved.c_str(), 1);
    else
        unsetenv("CK_INT8_NN_EXPERIMENT");
    return pass;
}
} // namespace int8_nn_reference
