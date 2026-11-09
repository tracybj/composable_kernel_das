// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include <hip/hip_runtime.h>
#include <vector>
namespace ck_tile {
// Preserve STANDARD BF16 RNE, including NaN sign/payload/sticky bits, without
// splitting and restoring EXEC for each runtime output element.
CK_TILE_DEVICE bf16_t int8_nn_scale_bf16(float value)
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__)) && \
    CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT == CK_TILE_FLOAT_TO_BFLOAT16_STANDARD
    uint32_t bits = bit_cast<uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return bit_cast<bf16_t>(static_cast<uint16_t>(bits >> 16));
#else
    return type_convert<bf16_t>(value);
#endif
}

struct Int8NNDecodeArgs
{
    const signed char* a;
    const signed char* b;
    void* c;
    const float* scale_a;
    const float* scale_b;
    int scale_mode;
    int m, n, k, sa, sb, sc;
};
} // namespace ck_tile

#include "int8_nn_scale_policy.hpp"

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
