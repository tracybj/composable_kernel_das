// SPDX-License-Identifier: MIT
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/int8_nn_kernel.hpp"

namespace ck_tile {

// View the unchanged public GEMM argument array directly in the compute kernel.
// No conversion kernel, staging allocation, descriptor upload or CPU readback.
struct Int8NNDeviceArgsView
{
    const GemmTransKernelArg* groups;
    const ck_tile_hcu_grouped_gemm_scales_v2* scales;
    CK_TILE_DEVICE Int8NNDecodeArgs operator[](unsigned group) const
    {
        const auto& d     = groups[group].group_karg;
        const auto& scale = scales[group];
        return {static_cast<const signed char*>(d.as_ptr[0]),
                static_cast<const signed char*>(d.bs_ptr[0]),
                d.e_ptr,
                scale.scale_a,
                scale.scale_b,
                d.M,
                d.N,
                d.K,
                d.stride_As[0],
                d.stride_Bs[0],
                d.stride_E};
    }
};

template <class Pipeline>
struct Int8NNDeviceArgsKernel
{
    CK_TILE_DEVICE void operator()(Int8NNDeviceArgsView args) const { Pipeline{}(args); }
};

} // namespace ck_tile
