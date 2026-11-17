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

template <int BM, int BN, int Threads, class Pipeline>
inline float launch_int8_nn_grid(const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    using Kernel = Int8NNGemmKernel<BM, BN, Threads, Pipeline>;
    DeviceMem workspace(args.size() * sizeof(Int8NNDecodeArgs));
    HIP_CHECK_ERROR(hipMemcpyAsync(workspace.GetDeviceBuffer(),
                                   args.data(),
                                   args.size() * sizeof(Int8NNDecodeArgs),
                                   hipMemcpyHostToDevice,
                                   s.stream_id_));
    const dim3 grid = Kernel::GridSize(static_cast<int>(args.size()), args[0].m, args[0].n);
    return launch_kernel(
        s,
        make_kernel<Threads, 1>(Kernel{},
                                grid,
                                Kernel::BlockSize(),
                                0,
                                static_cast<const Int8NNDecodeArgs*>(workspace.GetDeviceBuffer())));
}

} // namespace ck_tile

#include "int8_nn_mmac_pipeline.hpp"
#include "int8_nn_prefetch_pipeline.hpp"
#include "int8_nn_matrix_pipeline.hpp"
#include "int8_nn_decode64_pipeline.hpp"
#include "int8_nn_wave_private_pipeline.hpp"

namespace ck_tile {

template <typename OutDataType = bf16_t>
using Int8NNScaledPairDecode =
    Int8NNWavePrivateLsuPipeline<32, 64, 1, 4, 1, true, ScaledPairDecodeOptions, OutDataType>;

template <typename OutDataType = bf16_t>
inline float launch_int8_nn_scaled_pair_decode(
    const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.m != 32 || d.n % 64 || d.k < 512 || d.k % 256 ||
            d.sa != d.k || d.sb != d.n || d.sc != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 16 || reinterpret_cast<uintptr_t>(d.b) % 16 ||
            reinterpret_cast<uintptr_t>(d.c) % 8)
            return launch_int8_nn_grid<32, 64, 256,
                Int8NNWavePrivateLsuPipeline<32, 64, 1, 4, 1, true, DefaultWavePrivateOptions, OutDataType>>(args, s);
    return launch_int8_nn_grid<32, 64, 256, Int8NNScaledPairDecode<OutDataType>>(args, s);
}

template <bool SlcB = false, bool VectorA = true, bool PairK = false, int EpilogueMode = 0, typename OutDataType = bf16_t>
using Int8NNVectorADecode =
    Int8NNWavePrivateLsuPipeline<32, 64, 1, 4, 1, SlcB, VectorADecodeOptions<VectorA, PairK, EpilogueMode>, OutDataType>;

template <typename OutDataType = bf16_t, bool SlcB = false, bool VectorA = true, bool PairK = false, int EpilogueMode = 0>
inline float launch_int8_nn_vector_a_decode(
    const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.m != 32 || d.k < 512 || d.k % 256 ||
            d.sa != d.k || d.sb != d.n || d.sc != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 16 || reinterpret_cast<uintptr_t>(d.b) % 16 ||
            reinterpret_cast<uintptr_t>(d.c) % 4)
            return launch_int8_nn_grid<32, 64, 256,
                Int8NNWavePrivateLsuPipeline<32, 64, 1, 4, 1, SlcB, DefaultWavePrivateOptions, OutDataType>>(args, s);
    return launch_int8_nn_grid<32, 64, 256, Int8NNVectorADecode<SlcB, VectorA, PairK, EpilogueMode, OutDataType>>(args, s);
}

template <int BReadMode, bool PairStages = false, int DppMode = 0, int PrefetchMode = 0, int LayoutMode = 0, bool PhasedWait = false, typename OutDataType = bf16_t>
using Int8NNWavePrivateSwap32x128 =
    Int8NNWavePrivateLsuPipeline<32, 128, 2, 2, 1, false, WavePrivateSwapOptions<BReadMode, PairStages, DppMode, PrefetchMode, LayoutMode, PhasedWait>, OutDataType>;

template <typename OutDataType = bf16_t, int BReadMode = 0, bool PairStages = false, int DppMode = 0, int PrefetchMode = 0, int LayoutMode = 0, bool PhasedWait = false>
inline float launch_int8_nn_wave_private_swap(const std::vector<Int8NNDecodeArgs>& args,
                                              const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.m != 32 || d.n % 128 || d.k < (PairStages ? 128 : 64) || d.k % (PairStages ? 128 : 64) ||
            d.sa != d.k || d.sb != d.n || reinterpret_cast<uintptr_t>(d.a) % 16 ||
            reinterpret_cast<uintptr_t>(d.b) % 16)
            return -1;
    return launch_int8_nn_grid<32, 128, 256, Int8NNWavePrivateSwap32x128<BReadMode, PairStages, DppMode, PrefetchMode, LayoutMode, PhasedWait, OutDataType>>(args, s);
}

template <typename OutDataType = bf16_t>
using Int8NNWavePrivateSwapPhasedReduce32 =
    Int8NNWavePrivateLsuPipeline<32, 128, 2, 2, 1, false, WavePrivateSwapPhasedReduce32Options, OutDataType>;

template <typename OutDataType = bf16_t>
inline float launch_int8_nn_wave_private_swap_phased_reduce32(
    const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.m != 32 || d.n % 128 || d.k < 128 || d.k % 128 ||
            d.sa != d.k || d.sb != d.n || reinterpret_cast<uintptr_t>(d.a) % 16 ||
            reinterpret_cast<uintptr_t>(d.b) % 16)
            return -1;
    return launch_int8_nn_grid<32, 128, 256, Int8NNWavePrivateSwapPhasedReduce32<OutDataType>>(args, s);
}

template <typename OutDataType = bf16_t,
          int BM            = 256,
          int BN            = 128,
          int WM            = 4,
          int WN            = 2,
          bool Direct       = false,
          int Slots         = 2,
          bool Swizzle      = false,
          bool OperandAhead = false,
          bool V7Schedule   = false,
          int Band          = 1,
          bool Pad          = false,
          int EpiTiles      = 2,
          int EpiSwizzle    = 0,
          int LongKPolicy   = 0>
inline float launch_int8_nn_matrix(const std::vector<Int8NNDecodeArgs>& args,
                                   const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < (Pad ? 16 : 32) || d.k % (Pad ? 16 : 32) || d.n % (Pad ? 16 : BN) ||
            d.sa != d.k || d.sb != d.n || reinterpret_cast<uintptr_t>(d.a) % 16 ||
            reinterpret_cast<uintptr_t>(d.b) % 16)
            return -1;
    if constexpr (LongKPolicy >= 10)
    {
        if (args[0].m % BM || args[0].k < 256 || args[0].k % 128)
            return launch_int8_nn_mmac<OutDataType>(args, s);
    }
    else if constexpr (V7Schedule)
    {
        if (args[0].m % BM || args[0].k < 256)
            return launch_int8_nn_matrix<OutDataType,
                                         BM,
                                         BN,
                                         WM,
                                         WN,
                                         Direct,
                                         2,
                                         Swizzle,
                                         false,
                                         false,
                                         (Band < 0 ? 1 : Band),
                                         Pad,
                                         EpiTiles,
                                         EpiSwizzle,
                                         LongKPolicy>(args, s);
    }
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNMatrixPipeline<BM,
                                                    BN,
                                                    WM,
                                                    WN,
                                                    Direct,
                                                    Slots,
                                                    Swizzle,
                                                    OperandAhead,
                                                    V7Schedule,
                                                    Band,
                                                    Pad,
                                                    EpiTiles,
                                                    EpiSwizzle,
                                                    LongKPolicy,
                                                    OutDataType>>(args, s);
}

template <typename OutDataType = bf16_t, int BM = 64, int BN = 128, int WM = 2, int WN = 2, int Band = 1, int StoreColumns = 0>
inline float launch_int8_nn_decode_matrix64(const std::vector<Int8NNDecodeArgs>& args,
                                            const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < 512 || d.k % 64 != 0 || d.n % BN != 0 || d.sa != d.k || d.sb != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 16 || reinterpret_cast<uintptr_t>(d.b) % 16)
            return launch_int8_nn_mmac<OutDataType>(args, s);
    if constexpr (StoreColumns == 4)
        for (const auto& d : args)
            if (d.sc % 4 || reinterpret_cast<uintptr_t>(d.c) % 8)
                return launch_int8_nn_decode_matrix64<OutDataType, BM, BN, WM, WN, Band, 0>(args, s);

    using Pipeline = Int8NNDecodeMatrix64Pipeline<BM, BN, WM, WN, Band, StoreColumns, OutDataType>;
    return launch_int8_nn_grid<BM, BN, WM * WN * 64, Pipeline>(args, s);
}

template <typename OutDataType = bf16_t,
          int BM = 32,
          int BN = 64,
          int WN = 1,
          int LSU = 1,
          int Band      = 1,
          bool SlcB     = false,
          class Options = DefaultWavePrivateOptions>
inline float launch_int8_nn_wave_private_lsu(const std::vector<Int8NNDecodeArgs>& args,
                                             const stream_config& s)
{
    if (args.empty())
        return -1;
    for (const auto& d : args)
        if (d.k < 64 || d.k % 16 != 0 || d.n % 16 != 0 || d.sa != d.k || d.sb != d.n ||
            reinterpret_cast<uintptr_t>(d.a) % 8 || reinterpret_cast<uintptr_t>(d.b) % 16)
            return launch_int8_nn_mmac<OutDataType>(args, s);
    return launch_int8_nn_grid<
        BM,
        BN,
        WN * LSU * 64,
        Int8NNWavePrivateLsuPipeline<BM, BN, WN, LSU, Band, SlcB, Options, OutDataType>>(args, s);
}

} // namespace ck_tile
