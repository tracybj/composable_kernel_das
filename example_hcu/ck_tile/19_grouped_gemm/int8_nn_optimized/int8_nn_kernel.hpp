// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include <hip/hip_runtime.h>
#include <vector>

namespace ck_tile {

// Host-to-device kernel descriptor for uniform-shape scaled INT8 NN grouped GEMM.
struct Int8NNDecodeArgs
{
    const signed char* a;
    const signed char* b;
    void* c;
    const float* scale_a;
    const float* scale_b;
    int m, n, k, sa, sb, sc;
};

using Int8NNKernelArgs = Int8NNDecodeArgs;

// Kernel wrapper mirroring ck_tile::GroupedGemmKernel: defines GridSize/BlockSize and invokes Pipeline.
template <int BM, int BN, int Threads, class Pipeline>
struct Int8NNGemmKernel
{
    static constexpr int kBlockSize = Threads;

    CK_TILE_HOST static dim3 GridSize(int g, int m, int n)
    {
        return dim3{static_cast<unsigned>((n + BN - 1) / BN),
                    static_cast<unsigned>((m + BM - 1) / BM),
                    static_cast<unsigned>(g)};
    }

    CK_TILE_HOST static dim3 BlockSize() { return dim3{kBlockSize}; }

    CK_TILE_DEVICE void operator()(const Int8NNDecodeArgs* args) const { Pipeline{}(args); }
};

} // namespace ck_tile
