// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"

namespace ck_tile::fp16_nn_stream {
// A and B share one CTA-local ring. Depth 3 and 4 keep the same 32x128x32
// geometry, wave mapping, cached B requests, arithmetic and output code.
template <int Depth, int FixedK>
struct Cooperative32
{
    using Geometry = decode_nn_cooperative::Geometry<2, 32, Depth, 4>;
    static constexpr int BlockSize = 256;
    static constexpr int LdsBytes = Geometry::LdsBytes;
    static constexpr int MinBlocks = LdsBytes <= 32768 ? 2 : 1;

    template <bool Packed>
    CK_TILE_DEVICE static void compute(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args)
    {
        const auto* desc = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& group = desc[blockIdx.y].group_karg;
        const int m0 = static_cast<int>(blockIdx.z) * 32;
        const int rows = group.M - m0 < 32 ? group.M - m0 : 32;
        decode_nn_mainline::Params data{
            static_cast<const uint16_t*>(group.as_ptr[0]) + static_cast<int64_t>(m0) * group.stride_As[0],
            static_cast<const uint16_t*>(group.bs_ptr[0]),
            static_cast<uint16_t*>(group.e_ptr) + static_cast<int64_t>(m0) * group.stride_E,
            rows, group.N, group.K, group.stride_As[0], group.stride_Bs[0], group.stride_E,
            static_cast<int>(blockIdx.x) * 128};
        decode_nn_cooperative::run<2, 32, Depth, false, true, 4, false, FixedK / 32,
                                   FixedK, 0, half_t, Packed>(data);
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        compute<false>(args);
    }
};

template <int Depth, int FixedK>
struct PackedCooperative32 : Cooperative32<Depth, FixedK>
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        Cooperative32<Depth, FixedK>::template compute<true>(args);
    }
};

template <class Kernel>
CK_TILE_HOST int launch_cooperative_kernel(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto k = make_kernel<Kernel::BlockSize, Kernel::MinBlocks>(
        Kernel{}, dim3(static_cast<unsigned>(p.n.extent / 128), static_cast<unsigned>(p.group_count),
                       static_cast<unsigned>((p.m.extent + 31) / 32)),
        dim3(Kernel::BlockSize), Kernel::LdsBytes, cast_pointer_to_constant_address_space(args));
    launch_kernel(stream_config{stream}, k);
    return 0;
}

template <int Depth, int FixedK>
CK_TILE_HOST int launch_cooperative(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    return launch_cooperative_kernel<Cooperative32<Depth, FixedK>>(p, args, stream);
}
} // namespace ck_tile::fp16_nn_stream
