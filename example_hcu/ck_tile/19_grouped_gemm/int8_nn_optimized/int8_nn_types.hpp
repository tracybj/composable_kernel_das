// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include <hip/hip_runtime.h>
#include <vector>
namespace ck_tile {
struct Int8NNDecodeArgs
{
    const signed char* a;
    const signed char* b;
    int* c;
    int m, n, k, sa, sb, sc;
};
} // namespace ck_tile

// Shared host descriptor upload and homogeneous grid launch.
namespace ck_tile {
template <int BM, int BN, int Threads, class Pipeline>
inline float launch_int8_nn_grid(const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    DeviceMem workspace(args.size() * sizeof(Int8NNDecodeArgs));
    HIP_CHECK_ERROR(hipMemcpyAsync(workspace.GetDeviceBuffer(),
                                   args.data(),
                                   args.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    const dim3 grid{static_cast<unsigned>((args[0].n + BN - 1) / BN),
                    static_cast<unsigned>((args[0].m + BM - 1) / BM),
                    static_cast<unsigned>(args.size())};
    return launch_kernel(
        s,
        make_kernel<Threads, 1>(Pipeline{},
                                grid,
                                dim3{Threads},
                                0,
                                static_cast<const Int8NNDecodeArgs*>(workspace.GetDeviceBuffer())));
}
} // namespace ck_tile
