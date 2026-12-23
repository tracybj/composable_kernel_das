// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_k32_pipeline.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w4a16_bf16_nn_epilogue.hpp"

namespace ck_tile {

template <class T,
          class Pipeline = W4A16NNK32Pipeline<T>,
          class Epilogue = W4A16NNEpilogue<T, typename Pipeline::G>>
struct W4A16NNKernel
{
    using G = typename Pipeline::G;
    CK_TILE_DEVICE void operator()(const GemmTransKernelArg* groups,
                                   const ck_tile_hcu_grouped_gemm_w4a16_scale_v2* scales) const
    {
        const auto& d = groups[blockIdx.z].group_karg;
        const V7UniformTileParams p{d.as_ptr[0],
                                    d.bs_ptr[0],
                                    d.e_ptr,
                                    d.M,
                                    d.N,
                                    d.K,
                                    d.stride_As[0],
                                    d.stride_Bs[0],
                                    d.stride_E,
                                    static_cast<int>(blockIdx.y) * G::kBlockM,
                                    static_cast<int>(blockIdx.x) * G::kBlockN};
        typename Pipeline::AccTile acc{};
        Pipeline::run_tile(p, acc);
        Epilogue::store_tile(p, static_cast<const T*>(scales[blockIdx.z].scale_b), acc);
    }
};
} // namespace ck_tile
