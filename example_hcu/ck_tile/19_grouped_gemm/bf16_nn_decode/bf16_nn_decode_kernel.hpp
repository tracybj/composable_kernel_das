// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include <cstdint>

namespace ck_tile {

// Compile-time block/warp/pipeline tile geometry for BF16 NN Decode, mirroring Int8NNTileShape.
template <int BM_,
          int BN_,
          int BK_,
          int WM_,
          int WN_,
          int WK_    = 1,
          int Depth_ = 4>
struct Bf16NNDecodeTileShape
{
    static constexpr int kM       = BM_;
    static constexpr int kN       = BN_;
    static constexpr int kK       = BK_;
    static constexpr int kWM      = WM_;
    static constexpr int kWN      = WN_;
    static constexpr int kWK      = WK_;
    static constexpr int kDepth   = Depth_;
    static constexpr int WaveSize = 64;
    static constexpr int NumWarps = kWM * kWN * kWK;
    static constexpr int Threads  = NumWarps * WaveSize;
};

// Compile-time scheduling/cache options for BF16 NN Decode pipelines.
template <bool SlcA_ = true, bool SlcB_ = false, bool VectorA_ = false, bool SlcC_ = false>
struct Bf16NNDecodeOptions
{
    static constexpr bool SlcA    = SlcA_;
    static constexpr bool SlcB    = SlcB_;
    static constexpr bool VectorA = VectorA_;
    static constexpr bool SlcC    = SlcC_;
};

template <class Shape, class Config = Bf16NNDecodeOptions<>>
struct Bf16NNDecodeProblem
{
    using Tile    = Shape;
    using Options = Config;
};

// Generic 1D grouped-GEMM kernel wrapper mirroring Int8NNGemmKernel<Pipeline>.
template <class Pipeline, int FixedTilesPerGroup = 0>
struct Bf16NNDecodeGridKernel
{
    static constexpr int kBlockSize   = Pipeline::kBlockSize;
    static constexpr int kMinOccupancy = Pipeline::kMinOccupancy;

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args,
                                   int groups,
                                   int tiles_per_group) const
    {
        const uint32_t block = static_cast<uint32_t>(get_block_1d_id());
        int tpg;
        int group;
        int tile;
        if constexpr(FixedTilesPerGroup > 0)
        {
            tpg   = FixedTilesPerGroup;
            group = static_cast<int>(block / static_cast<uint32_t>(FixedTilesPerGroup));
            tile  = static_cast<int>(block % static_cast<uint32_t>(FixedTilesPerGroup));
        }
        else
        {
            tpg   = tiles_per_group;
            group = static_cast<int>(block) / tiles_per_group;
            tile  = static_cast<int>(block) - group * tiles_per_group;
            if(group >= groups)
                return;
        }
        const auto* descriptors = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& d = descriptors[group].group_karg;
        Pipeline::run_tile(d, tile, tpg);
    }
};

template <class Pipeline, int FixedTilesPerGroup = 0>
CK_TILE_HOST int launch_bf16_nn_decode_grid(void* args,
                                            int groups,
                                            hipStream_t stream,
                                            uint64_t tiles,
                                            int tiles_per_group)
{
    using Kernel = Bf16NNDecodeGridKernel<Pipeline, FixedTilesPerGroup>;
    const auto kernel = make_kernel<Kernel::kBlockSize, Kernel::kMinOccupancy>(
        Kernel{},
        dim3(static_cast<unsigned>(tiles)),
        dim3(Kernel::kBlockSize),
        Pipeline::kLdsBytes,
        cast_pointer_to_constant_address_space(args),
        groups,
        tiles_per_group);
    launch_kernel(stream_config{stream}, kernel);
    return 0;
}

} // namespace ck_tile
