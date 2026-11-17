// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_kernel.hpp"
#include "int8_nn_mmac_pipeline.hpp"
#include "int8_nn_prefetch_pipeline.hpp"
#include "int8_nn_matrix_pipeline.hpp"
#include "int8_nn_wave_private_pipeline.hpp"

namespace ck_tile {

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


template <typename OutDataType = bf16_t, int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
inline float launch_int8_nn_mmac_tile(const std::vector<Int8NNDecodeArgs>& args,
                                      const stream_config& s)
{
    return launch_int8_nn_grid<BM, BN, 256, Int8NNMmacPipeline<BM, BN, WM, WN, KB, OutDataType>>(args, s);
}
#ifndef CK_INT8_NN_BM
#define CK_INT8_NN_BM 64
#define CK_INT8_NN_BN 64
#define CK_INT8_NN_WM 2
#define CK_INT8_NN_WN 2
#endif
#ifndef CK_INT8_NN_BK
#define CK_INT8_NN_BK 64
#endif
template <typename OutDataType = bf16_t>
inline float launch_int8_nn_mmac(const std::vector<Int8NNDecodeArgs>& args, const stream_config& s)
{
    return launch_int8_nn_mmac_tile<OutDataType,
                                    CK_INT8_NN_BM,
                                    CK_INT8_NN_BN,
                                    CK_INT8_NN_WM,
                                    CK_INT8_NN_WN,
                                    CK_INT8_NN_BK>(args, s);
}

template <typename OutDataType = bf16_t, int BM = 64, int BN = 64, int WM = 2, int WN = 2, int BK = 64>
inline float launch_int8_nn_vector_prefetch(const std::vector<Int8NNDecodeArgs>& args,
                                            const stream_config& s)
{
    for (const auto& d : args)
    {
        if (reinterpret_cast<std::uintptr_t>(d.a) % 16 ||
            reinterpret_cast<std::uintptr_t>(d.b) % 16 || d.k % 16 || d.n % 16)
            return launch_int8_nn_mmac<OutDataType>(args, s);
    }
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNVectorPrefetchPipeline<BM, BN, WM, WN, BK, OutDataType>>(args, s);
}


template <typename OutDataType = bf16_t, int BM = 64, int BN = 64, int WM = 2, int WN = 2, int KB = 64>
inline float launch_int8_nn_scalar_prefetch_tile(const std::vector<Int8NNDecodeArgs>& args,
                                                 const stream_config& s)
{
    return launch_int8_nn_grid<BM,
                               BN,
                               WM * WN * 64,
                               Int8NNScalarPrefetchPipeline<BM, BN, WM, WN, KB, OutDataType>>(args, s);
}
#ifndef CK_INT8_NN_BM
#define CK_INT8_NN_BM 64
#define CK_INT8_NN_BN 64
#define CK_INT8_NN_WM 2
#define CK_INT8_NN_WN 2
#endif
#ifndef CK_INT8_NN_BK
#define CK_INT8_NN_BK 64
#endif
template <typename OutDataType = bf16_t>
inline float launch_int8_nn_scalar_prefetch(const std::vector<Int8NNDecodeArgs>& args,
                                            const stream_config& s)
{
    return launch_int8_nn_scalar_prefetch_tile<OutDataType,
                                               CK_INT8_NN_BM,
                                               CK_INT8_NN_BN,
                                               CK_INT8_NN_WM,
                                               CK_INT8_NN_WN,
                                               CK_INT8_NN_BK>(args, s);
}
} // namespace ck_tile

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

#include "int8_nn_tuning.hpp"
#include "int8_nn_tuned_config.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace ck_tile {

inline bool int8_nn_optimized_shape(int g, int m, int n, int k)
{
    return select_int8_nn_variant(g, m, n, k) >= 0;
}

template <class OutDataType, class Args>
bool try_int8_nn_optimized(const Args& args, const stream_config& s, float& ms)
{
    if (args.empty() || std::getenv("CK_INT8_NN_OPT_DISABLE"))
        return false;
    const auto& f = args[0];
    const int g = static_cast<int>(args.size());
    const char* requested = std::getenv("CK_INT8_NN_EXPERIMENT");

    int variant = select_int8_nn_variant(g, f.M, f.N, f.K);
    if (variant < 0 && !requested)
        return false;

    for (const auto& d : args)
    {
        if (d.M != f.M || d.N != f.N || d.K != f.K || d.k_batch != 1 || d.stride_A != d.K ||
            d.stride_B != d.N || d.stride_E != d.N || !d.scale_a_ptr || !d.scale_b_ptr ||
            reinterpret_cast<std::uintptr_t>(d.a_ptr) % 4 ||
            reinterpret_cast<std::uintptr_t>(d.b_ptr) % 4)
            return false;
    }
    int device = 0;
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDevice(&device));
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    if (std::strncmp(props.gcnArchName, "gfx936", 6) != 0)
        return false;

    std::vector<Int8NNDecodeArgs> packed;
    packed.reserve(args.size());
    for (const auto& d : args)
        packed.push_back({static_cast<const signed char*>(d.a_ptr),
                          static_cast<const signed char*>(d.b_ptr),
                          d.e_ptr,
                          static_cast<const float*>(d.scale_a_ptr),
                          static_cast<const float*>(d.scale_b_ptr),
                          d.M,
                          d.N,
                          d.K,
                          d.stride_A,
                          d.stride_B,
                          d.stride_E});

    if (requested)
    {
        for (int id = 0; id < kInt8NNVariantCount; ++id)
        {
            const char* name = int8_nn_variant_name(id);
            if (std::strcmp(name, "invalid") != 0 && std::strcmp(requested, name) == 0)
            {
                std::cout << "INT8_NN_EXPERIMENT " << name << std::endl;
                ms = launch_int8_nn_variant<OutDataType>(id, packed, s);
                return true;
            }
        }
        // Unknown/retired requests never silently benchmark a different candidate.
        throw std::invalid_argument("Unsupported INT8 NN configuration");
    }

    if (s.log_level_ > 0 || std::getenv("CK_INT8_NN_TRACE_ROUTE"))
        std::cout << "INT8_NN_OPT route=" << int8_nn_variant_name(variant) << " variant=" << variant
                  << std::endl;
    ms = launch_int8_nn_variant<OutDataType>(variant, packed, s);
    return true;
}

} // namespace ck_tile
