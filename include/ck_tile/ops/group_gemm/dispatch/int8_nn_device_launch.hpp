// SPDX-License-Identifier: MIT
#pragma once
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.hpp"
#include "ck_tile/ops/group_gemm/kernel/int8_nn_device_args_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/int8_nn_mmac_pipeline.hpp"

namespace ck_tile {

// Shape guards inspect only this host-visible common summary. Tensor pointers
// are not dereferenced here. Alignment/strides are declared by the v2 contract.
struct Int8NNDeviceLaunch
{
    Int8NNDecodeArgs summary{};
    int groups = 0;
    Int8NNDeviceArgsView view{};
    bool empty() const { return groups == 0; }
    int size() const { return groups; }
    const Int8NNDecodeArgs& operator[](int) const { return summary; }
    const Int8NNDecodeArgs* begin() const { return &summary; }
    const Int8NNDecodeArgs* end() const { return &summary + 1; }
};

struct Int8NNInspectLaunch : Int8NNDeviceLaunch
{
    mutable Int8NNInstanceId resolved = Int8NNInstanceId::fallback;
    Int8NNInstanceId requested        = Int8NNInstanceId::fallback;
};

// Resolve the existing configuration guards without launching a kernel.
template <class Pipeline>
inline float launch_int8_nn_grid(const Int8NNInspectLaunch& args, const stream_config&)
{
    using Fallback = Int8NNMmacPipeline<
        Int8NNProblem<Int8NNTileShape<64, 64, 64, 2, 2>, typename Pipeline::OutDataType, void>>;
    args.resolved =
        std::is_same_v<Pipeline, Fallback> ? Int8NNInstanceId::fallback : args.requested;
    return 0;
}

template <class P, class = void>
struct Int8NNMinBlocksPerCu
{
    static constexpr int value = 1;
};
template <class P>
struct Int8NNMinBlocksPerCu<P, std::void_t<decltype(P::kMinBlocksPerCu)>>
{
    static constexpr int value = P::kMinBlocksPerCu;
};

template <class Pipeline>
inline float launch_int8_nn_grid(const Int8NNDeviceLaunch& args, const stream_config& stream)
{
    using Grid = Int8NNGemmKernel<Pipeline>;
    return launch_kernel(stream,
                         make_kernel<Grid::kBlockSize, Int8NNMinBlocksPerCu<Pipeline>::value>(
                             Int8NNDeviceArgsKernel<Pipeline>{},
                             Grid::GridSize(args.groups, args.summary.m, args.summary.n),
                             Grid::BlockSize(),
                             0,
                             args.view));
}

} // namespace ck_tile
