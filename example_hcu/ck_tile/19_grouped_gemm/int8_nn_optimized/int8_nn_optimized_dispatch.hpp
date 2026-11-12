// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_mmac_pipeline.hpp"
#include "int8_nn_matrix_pipeline.hpp"
#include "int8_nn_prefetch_pipeline.hpp"
#include "int8_nn_splitk_pipeline.hpp"
#include "int8_nn_tuning.hpp"
#include "int8_nn_tuned_config.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace ck_tile {

inline bool int8_nn_optimized_shape(int g, int m, int n, int k)
{
    return select_int8_nn_variant(g, m, n, k, 0) >= 0;
}

template <class Args>
bool try_int8_nn_optimized(const Args& args, const stream_config& s, float& ms)
{
    if (args.empty() || std::getenv("CK_INT8_NN_OPT_DISABLE"))
        return false;
    const auto& f = args[0];
    const int g = static_cast<int>(args.size());
    const char* requested = std::getenv("CK_INT8_NN_EXPERIMENT");

    int variant = select_int8_nn_variant(g, f.M, f.N, f.K, f.scale_mode);
    if (variant < 0 && !requested)
        return false;

    for (const auto& d : args)
    {
        if (d.M != f.M || d.N != f.N || d.K != f.K || d.k_batch != 1 || d.stride_A != d.K ||
            d.stride_B != d.N || d.stride_E != d.N ||
            reinterpret_cast<std::uintptr_t>(d.a_ptr) % 4 ||
            reinterpret_cast<std::uintptr_t>(d.b_ptr) % 4)
            return false;
    }
    int device = 0;
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDevice(&device));
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx936", 6) != 0)
        return false;

    std::vector<Int8NNDecodeArgs> packed;
    packed.reserve(args.size());
    for (const auto& d : args)
        packed.push_back({static_cast<const signed char*>(d.a_ptr),
                          static_cast<const signed char*>(d.b_ptr),
                          d.e_ptr,
                          static_cast<const float*>(d.scale_a_ptr),
                          static_cast<const float*>(d.scale_b_ptr),
                          d.scale_mode,
                          d.M,
                          d.N,
                          d.K,
                          d.stride_A,
                          d.stride_B,
                          d.stride_E});

    if (requested)
    {
        for (int id = 0; id < kInt8NNVariantCount; ++id)
        {
            const char* name = int8_nn_variant_name(id);
            if (std::strcmp(name, "invalid") != 0 && std::strcmp(requested, name) == 0)
            {
                std::cout << "INT8_NN_EXPERIMENT " << name << std::endl;
                ms = launch_int8_nn_variant(id, packed, s);
                return true;
            }
        }
        // Unknown/retired requests never silently benchmark a different candidate.
        throw std::invalid_argument("Unsupported INT8 NN configuration");
    }

    if (s.log_level_ > 0 || std::getenv("CK_INT8_NN_TRACE_ROUTE"))
        std::cout << "INT8_NN_OPT route=" << int8_nn_variant_name(variant) << " variant=" << variant
                  << std::endl;
    ms = launch_int8_nn_variant(variant, packed, s);
    return true;
}

} // namespace ck_tile
