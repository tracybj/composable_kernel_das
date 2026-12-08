// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"

namespace ck_tile_provider_detail {

template <typename InDataType>
inline ck_tile::Int8NNDeviceLaunchT<InDataType> w8a8_nn_common_launch(int g, int m, int n, int k)
{
    ck_tile::Int8NNDeviceLaunchT<InDataType> args;
    args.groups     = g;
    args.summary.m  = m;
    args.summary.n  = n;
    args.summary.k  = k;
    args.summary.sa = k;
    args.summary.sb = n;
    args.summary.sc = n;
    return args;
}

template <typename InDataType>
inline int w8a8_nn_resolve_variant_impl(ck_tile::GroupedGemmArch arch, int g, int m, int n, int k)
{
    ck_tile::Int8NNInspectLaunchT<InDataType> args;
    static_cast<ck_tile::Int8NNDeviceLaunchT<InDataType>&>(args) =
        w8a8_nn_common_launch<InDataType>(g, m, n, k);
    args.requested = ck_tile::select_w8a8_nn_instance(arch, g, m, n, k);
    const float status = ck_tile::launch_w8a8_nn_instance<ck_tile::bf16_t, InDataType>(
        args.requested, args, ck_tile::stream_config{});
    return static_cast<int>(status < 0 ? ck_tile::Int8NNInstanceId::fallback : args.resolved);
}

template <typename InDataType>
inline int w8a8_nn_probe_variant_impl(int variant, int g, int m, int n, int k)
{
    const auto* inst = ck_tile::find_int8_nn_instance(static_cast<std::uint32_t>(variant));
    if(inst == nullptr)
        return 0;
    ck_tile::Int8NNInspectLaunchT<InDataType> args;
    static_cast<ck_tile::Int8NNDeviceLaunchT<InDataType>&>(args) =
        w8a8_nn_common_launch<InDataType>(g, m, n, k);
    args.requested = inst->id;
    const float status = ck_tile::launch_w8a8_nn_instance<ck_tile::bf16_t, InDataType>(
        args.requested, args, ck_tile::stream_config{});
    if(status < 0)
        return 0;
    if(args.requested == ck_tile::Int8NNInstanceId::fallback)
        return (k >= 64) ? 1 : 0;
    return args.resolved == args.requested ? 1 : 0;
}

template <typename InDataType>
inline int w8a8_nn_run_device_args_impl(int output_type,
                                        int variant,
                                        const void* device_args,
                                        const ck_tile_hcu_grouped_gemm_scales_v2* device_scales,
                                        int groups,
                                        int m,
                                        int n,
                                        int k,
                                        void* stream)
{
    auto args = w8a8_nn_common_launch<InDataType>(groups, m, n, k);
    args.view = {static_cast<const ck_tile::GemmTransKernelArg*>(device_args), device_scales};
    const ck_tile::stream_config config{static_cast<hipStream_t>(stream)};
    const auto instance = static_cast<ck_tile::Int8NNInstanceId>(variant);
    float status;
    if(output_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1)
        status = ck_tile::launch_w8a8_nn_instance<ck_tile::bf16_t, InDataType>(
            instance, args, config);
    else
        status = ck_tile::launch_w8a8_nn_instance<ck_tile::fp16_t, InDataType>(
            instance, args, config);
    return status < 0 ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1 : 0;
}

} // namespace ck_tile_provider_detail
