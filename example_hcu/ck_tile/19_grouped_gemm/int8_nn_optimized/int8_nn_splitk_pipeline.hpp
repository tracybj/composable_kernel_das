// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_prefetch_pipeline.hpp"

namespace ck_tile {
// Low-CTA-count experiment: partition K, then exactly reduce INT32 partials.
// Both GPU kernels are included in every timed iteration. Allocations and
// descriptor transfers use the same outside-timing contract as the base path.
template <int Split>
struct Int8NNSplitKReduce
{
    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args, const int* partial) const
    {
        const auto d       = args[blockIdx.z];
        const long long mn = static_cast<long long>(d.m) * d.n;
        const long long i  = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < mn)
        {
            int sum = 0;
#pragma unroll
            for (int s = 0; s < Split; ++s)
                sum += partial[(static_cast<long long>(blockIdx.z) * Split + s) * mn + i];
            const int r = i / d.n;
        const int c = i % d.n;
        if (d.scale_mode == 0)
            static_cast<int*>(d.c)[r * d.sc + c] = sum;
        else
        {
            const float sa = d.scale_a[r];
            const float sb = d.scale_b[c];
            static_cast<bf16_t*>(d.c)[r * d.sc + c] =
                bit_cast<bf16_t>(scale_elem_to_bf16(sum, sa, sb));
        }
        }
    }
};
template <int Split, bool Compact = false, int CompactM = 16>
inline float launch_int8_nn_splitk(const std::vector<Int8NNDecodeArgs>& args,
                                   const stream_config& s)
{
    static_assert(Split == 2 || Split == 4 || Split == 8);
    const auto& d = args[0];
    if (args.size() > 32 || d.m > 64 || d.k < 512 || d.k % (64 * Split) != 0)
        return launch_int8_nn_mmac(args, s);
    const std::size_t mn = static_cast<std::size_t>(d.m) * d.n;
    DeviceMem partial(args.size() * Split * mn * sizeof(int));
    std::vector<Int8NNDecodeArgs> segments;
    segments.reserve(args.size() * Split);
    for (std::size_t g = 0; g < args.size(); ++g)
    {
        for (int split = 0; split < Split; ++split)
        {
            auto v           = args[g];
            const int offset = split * (v.k / Split);
            v.a += offset;
            v.b += static_cast<long long>(offset) * v.sb;
            v.k /= Split;
            v.c  = static_cast<int*>(partial.GetDeviceBuffer()) + (g * Split + split) * mn;
            v.sc = v.n;
            // Partial sums must stay INT32; apply scale only after reduction.
            v.scale_mode = 0;
            segments.push_back(v);
        }
    }
    DeviceMem split_args(segments.size() * sizeof(Int8NNDecodeArgs)),
        original(args.size() * sizeof(Int8NNDecodeArgs));
    HIP_CHECK_ERROR(hipMemcpyAsync(split_args.GetDeviceBuffer(),
                                   segments.data(),
                                   segments.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    HIP_CHECK_ERROR(hipMemcpyAsync(original.GetDeviceBuffer(),
                                   args.data(),
                                   args.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    constexpr int bm = Compact ? CompactM : 64, threads = Compact ? 128 : 256;
    using Compute = Int8NNScalarPrefetchPipeline<bm, 64, Compact ? 1 : 2, 2, 64>;
    const dim3 grid{static_cast<unsigned>((d.n + 63) / 64),
                    static_cast<unsigned>((d.m + bm - 1) / bm),
                    static_cast<unsigned>(segments.size())};
    const dim3 reduce_grid{
        static_cast<unsigned>((mn + 255) / 256), 1, static_cast<unsigned>(args.size())};
    return launch_kernel(
        s,
        make_kernel<threads, 1>(Compute{},
                                grid,
                                dim3{threads},
                                0,
                                static_cast<const Int8NNDecodeArgs*>(split_args.GetDeviceBuffer())),
        make_kernel<256, 1>(Int8NNSplitKReduce<Split>{},
                            reduce_grid,
                            dim3{256},
                            0,
                            static_cast<const Int8NNDecodeArgs*>(original.GetDeviceBuffer()),
                            static_cast<const int*>(partial.GetDeviceBuffer())));
}
template <int Split, int BM = 16, int BN = 64, int WM = 1, int WN = 4, int BK = 64>
inline float launch_int8_nn_splitk_vector(const std::vector<Int8NNDecodeArgs>& args,
                                          const stream_config& s)
{
    static_assert(Split == 2 || Split == 4 || Split == 8);
    const auto& d = args[0];
    if (args.size() > 32 || d.m > 64 || d.k < 512 || d.k % (BK * Split) != 0)
        return launch_int8_nn_mmac(args, s);
    for (const auto& v : args)
    {
        if (reinterpret_cast<std::uintptr_t>(v.a) % 16 ||
            reinterpret_cast<std::uintptr_t>(v.b) % 16 || v.k % 16 || v.n % 16)
            return launch_int8_nn_mmac(args, s);
    }
    const std::size_t mn = static_cast<std::size_t>(d.m) * d.n;
    DeviceMem partial(args.size() * Split * mn * sizeof(int));
    std::vector<Int8NNDecodeArgs> segments;
    segments.reserve(args.size() * Split);
    for (std::size_t g = 0; g < args.size(); ++g)
    {
        for (int split = 0; split < Split; ++split)
        {
            auto v           = args[g];
            const int offset = split * (v.k / Split);
            v.a += offset;
            v.b += static_cast<long long>(offset) * v.sb;
            v.k /= Split;
            v.c  = static_cast<int*>(partial.GetDeviceBuffer()) + (g * Split + split) * mn;
            v.sc = v.n;
            // Partial sums must stay INT32; apply scale only after reduction.
            v.scale_mode = 0;
            segments.push_back(v);
        }
    }
    DeviceMem split_args(segments.size() * sizeof(Int8NNDecodeArgs)),
        original(args.size() * sizeof(Int8NNDecodeArgs));
    HIP_CHECK_ERROR(hipMemcpyAsync(split_args.GetDeviceBuffer(),
                                   segments.data(),
                                   segments.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    HIP_CHECK_ERROR(hipMemcpyAsync(original.GetDeviceBuffer(),
                                   args.data(),
                                   args.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    constexpr int threads = WM * WN * 64;
    using Compute         = Int8NNVectorPrefetchPipeline<BM, BN, WM, WN, BK>;
    const dim3 grid{static_cast<unsigned>((d.n + BN - 1) / BN),
                    static_cast<unsigned>((d.m + BM - 1) / BM),
                    static_cast<unsigned>(segments.size())};
    const dim3 reduce_grid{
        static_cast<unsigned>((mn + 255) / 256), 1, static_cast<unsigned>(args.size())};
    return launch_kernel(
        s,
        make_kernel<threads, 1>(Compute{},
                                grid,
                                dim3{threads},
                                0,
                                static_cast<const Int8NNDecodeArgs*>(split_args.GetDeviceBuffer())),
        make_kernel<256, 1>(Int8NNSplitKReduce<Split>{},
                            reduce_grid,
                            dim3{256},
                            0,
                            static_cast<const Int8NNDecodeArgs*>(original.GetDeviceBuffer()),
                            static_cast<const int*>(partial.GetDeviceBuffer())));
}
} // namespace ck_tile
