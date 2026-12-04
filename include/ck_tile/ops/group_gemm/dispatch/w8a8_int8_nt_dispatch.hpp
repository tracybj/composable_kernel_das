// SPDX-License-Identifier: MIT
#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wswitch-enum"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

#if !defined(CK_TILE_W8A8_INT8_NT_ROUTES_ONLY)
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_wasp_kernel.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_k_parallel_kernel.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w8a8_int8_nt_epilogue.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_policy.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_pipeline.hpp"
#endif

namespace ck_tile {

enum class W8A8Int8NtLegacyId : unsigned
{
    none                               = 0,
    int8_nt_direct_m16                 = 6004,
    int8_nt_m32                        = 6005,
    int8_nt_m64                        = 6006,
    int8_nt_m128                       = 6007,
    int8_nt_m128_n256                  = 6008,
    int8_nt_m128_aligned               = 6035,
    int8_nt_m256_n256_aligned          = 6041,
    int8_nt_m128_n256_aligned          = 6042,
    int8_nt_m256_n256_padded           = 6043,
    int8_nt_m128_padded                = 6044,
    int8_nt_m256_n256_ngroup           = 6048,
    int8_nt_m128_mgroup8               = 6049,
    int8_nt_m128_padded_mgroup8        = 6050,
    int8_nt_m16_n256_aligned           = 6061,
    int8_nt_small_m_n64_k128           = 6401,
    int8_nt_small_m_n64_k256           = 6403,
    int8_nt_small_m_n128_k256          = 6404,
    int8_nt_small_g_n32_k512           = 6505,
    int8_nt_m32_n64_k128               = 7501,
    int8_nt_m32_n64_k256               = 7502,
    int8_nt_m32_n128_k256              = 7504,
    int8_nt_m64_n128_k128              = 7603,
    int8_nt_m64_n128_k256              = 7604,
    int8_nt_small_m_n32_k512_direct    = 8734,
    int8_nt_wasp_a4_transposed         = 19001,
    int8_nt_wasp_a8_transposed         = 19002,
    int8_nt_wasp_a4                    = 19003,
    int8_nt_wasp_record1024_a4         = 19004,
    int8_nt_wasp_record1024_a4_transposed = 19005,
    int8_nt_wasp_m128_a2               = 19006,
    int8_nt_wasp_m128_record1024_a2    = 19007,
};

namespace int8_routes {

enum class RouteCode : unsigned
{
    LEGACY_RAW                       = 0,
    LINEAR_RAW                       = 1,
    LINEAR_RAW_RECORD1024            = 2,
    LINEAR_TRANSPOSED_RAW            = 3,
    LINEAR_TRANSPOSED_RAW_RECORD1024 = 4,
    PACKED_WEIGHT                    = 5,
    PACKED_M128_N256_A2              = 6,
    PACKED_M128_N128_A4              = 7,
    PACKED_M64_N256_A2               = 8,
    PACKED_M64_N64_A2                = 9,
    PACKED_M32_N256_A2               = 10,
    PACKED_M32_N64_A1                = 11,
    PACKED_M256_N384_A2              = 12,
    PACKED_M256_N384_MASKED_M4       = 22,
    PACKED_M256_N384_MASKED_M8       = 23,
    PACKED_M16_N64_K256              = 24,
    RAW_K_PARALLEL_M1_M2             = 25,
    PAIRED_M256_N256                 = 26,
    PAIRED_M256_N384                 = 27,
    PAIRED_M256_N384_MASKED_M4       = 28,
    PAIRED_M256_N384_MASKED_M8       = 29,
    PAIRED_M128_N256                 = 30,
    RAW_ALIGNED_M16_N32_K512         = 31,
    RAW_M32_N64_K256_W4              = 32,
    PACKED_M256_N384_MASKED_M16      = 33,
    PAIRED_M256_N384_MASKED_M16      = 34,
    PAIRED_M256_N384_MASKED_M4_LDS   = 35,
};

// Route 0 resolves its launch kind through the legacy instance table.
constexpr unsigned LegacyRaw = static_cast<unsigned>(RouteCode::LEGACY_RAW);

enum class Pipeline
{
    Unknown,
    Cooperative,
    Wasp,
    KParallel,
};

struct RouteInfo
{
    Pipeline pipeline;
};

#define CK_INT8_ROUTE(id, abi, kind, ...)     constexpr unsigned id = static_cast<unsigned>(RouteCode::abi);
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_routes.inc"
#undef CK_INT8_ROUTE

constexpr RouteInfo route_info(unsigned route)
{
    switch(route)
    {
#define CK_INT8_PIPELINE_WASP Pipeline::Wasp
#define CK_INT8_PIPELINE_PAIRED_WASP Pipeline::Wasp
#define CK_INT8_PIPELINE_COOPERATIVE Pipeline::Cooperative
#define CK_INT8_PIPELINE_K_PARALLEL Pipeline::KParallel
#define CK_INT8_ROUTE(id, abi, kind, ...)     case id: return {CK_INT8_PIPELINE_##kind};
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_routes.inc"
#undef CK_INT8_ROUTE
#undef CK_INT8_PIPELINE_K_PARALLEL
#undef CK_INT8_PIPELINE_COOPERATIVE
#undef CK_INT8_PIPELINE_PAIRED_WASP
#undef CK_INT8_PIPELINE_WASP
    default: return {Pipeline::Unknown};
    }
}

} // namespace int8_routes

namespace int8_instance_ids {
// The key portion of the published ID also identifies the provider entry.
constexpr unsigned RouteBit   = 0x00010000;
constexpr unsigned TwoRowsBit = 0x00020000;
constexpr unsigned Mask       = 0x0000ffff | RouteBit | TwoRowsBit;

constexpr unsigned from_route(unsigned route, int m = 1)
{
    const unsigned row_flag = route == int8_routes::KParallelDecode && m == 2 ? TwoRowsBit : 0;
    return RouteBit | route | row_flag;
}

constexpr unsigned route_for(unsigned instance)
{
    return (instance & RouteBit) ? instance & 0x0000ffff : int8_routes::LegacyRaw;
}
} // namespace int8_instance_ids

namespace int8_tuning_config {
constexpr int GFX936_DEFAULT_NUM_CU               = 80;
constexpr unsigned WAVE_EFFICIENCY_RATIO_PCT      = 147u;
constexpr unsigned WAVE_HIGH_OCCUPANCY_RATIO_PCT  = 144u;
constexpr unsigned BATCH_EFFICIENCY_RATIO_PCT     = 146u;
constexpr unsigned HIGH_WAVE_COUNT_THRESHOLD      = 24u;
constexpr unsigned HIGH_BATCH_COUNT_THRESHOLD     = 20u;
} // namespace int8_tuning_config

namespace int8_output_types {
constexpr unsigned Bf16 = 1u;
constexpr unsigned Fp16 = 2u;
} // namespace int8_output_types

} // namespace ck_tile

// SPDX-License-Identifier: MIT


#if !defined(CK_TILE_W8A8_INT8_NT_ROUTES_ONLY)

namespace ck_tile::int8_nt_instances {

template <class T, bool DirectEpilogue = false>
struct TypeTag
{
    using type                              = T;
    static constexpr bool UseDirectEpilogue = DirectEpilogue;
};

// -----------------------------------------------------------------------------
// 1. Cached & Scaled Route Problem Instances
// -----------------------------------------------------------------------------
using RawAlignedM16N32K512 = GroupedInt8NtTileProblem<
    /* BlockM = */ 16,
    /* BlockN = */ 32,
    /* BlockK = */ 512,
    /* WavesM = */ 1,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ true,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;
using RawM32N64K256W4 = GroupedInt8NtTileProblem<
    /* BlockM = */ 32,
    /* BlockN = */ 64,
    /* BlockK = */ 256,
    /* WavesM = */ 2,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ true,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;
// Stable route handles identify precompiled geometry/policy, never workload IDs.
using RawTransposeM256N256 = GroupedInt8NtWaspCachedProblem<
    /* Transpose = */ true,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset>;
using RawTransposeM256N256Record1024 = GroupedInt8NtWaspCachedProblem<
    /* Transpose = */ true,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 1024,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset>;
// Original NT weights with byte-offset addressing and cache swizzle.
using RawM256N256 = GroupedInt8NtWaspCachedProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset>;

using RawM128N256 = GroupedInt8NtWaspSplitMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 4,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 8>;

using RawM128N128 = GroupedInt8NtWaspSplitMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 4,
    /* MGroup = */ 1,
    /* AReadBatch = */ 4,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 4>;

using RawM64N256 = GroupedInt8NtWaspSmallMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 1,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 8>;

using RawM64N64 = GroupedInt8NtWaspSmallMProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 2,
    /* MGroup = */ 1,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 2>;

using RawM32N256 = GroupedInt8NtWaspM32Problem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 8,
    /* MGroup = */ 1,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 8>;

using RawM32N64 = GroupedInt8NtWaspM32Problem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 2,
    /* MGroup = */ 1,
    /* AReadBatch = */ 1,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 2>;

using RawM256N384 = GroupedInt8NtWaspPublicWideNProblem<
    /* Transpose = */ false,
    /* ConsumerSplit = */ 12,
    /* MGroup = */ 4,
    /* AReadBatch = */ 2,
    /* APrefetch = */ true,
    /* OneBarrier = */ true,
    /* RecordCap = */ 0,
    /* EarlyB = */ false,
    /* BAddress = */ int8_nt_b_address::ByteOffset,
    /* ConsumerWaves = */ 12>;

template <bool BFloat>
using RawPairedM256N384Problem =
    std::conditional_t<BFloat,
                       GroupedInt8NtWaspRawMaskedPrefetchProblem<2, false, false, false>,
                       RawM256N384>;

using ScaledRawM256N384MaskedM4 = GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false>;
using ScaledRawM256N384MaskedM4Lds = GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false, true>;
using ScaledRawM256N384MaskedM8 = GroupedInt8NtWaspRawMaskedPrefetchProblem<8, true, true>;
using ScaledRawM256N384MaskedM16 = GroupedInt8NtWaspRawMaskedPrefetchProblem<8, false, false, true>;

// -----------------------------------------------------------------------------
// 2. Shared tile instance definitions
// -----------------------------------------------------------------------------
using DefaultFallbackTileProblem = GroupedInt8NtTileProblem<
    /* BlockM = */ 16,
    /* BlockN = */ 64,
    /* BlockK = */ 128,
    /* WavesM = */ 1,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ false,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;
using DirectSmallMTileProblem = GroupedInt8NtTileProblem<
    /* BlockM = */ 16,
    /* BlockN = */ 32,
    /* BlockK = */ 512,
    /* WavesM = */ 1,
    /* WavesN = */ 2,
    /* MFirst = */ false,
    /* Aligned = */ false,
    /* PeelKLoop = */ true,
    /* BatchedEpilogue = */ true,
    /* MinBlocks = */ 2,
    /* CopyArgs = */ true>;

template <class OnTile, class OnWasp, class OnDirectM16, class OnDefault>
int dispatch_grouped_int8_nt_instance(W8A8Int8NtLegacyId id,
                                      OnTile&& on_tile,
                                      OnWasp&& on_wasp,
                                      OnDirectM16&& on_direct_m16,
                                      OnDefault&& on_default)
{
    using Instance = W8A8Int8NtLegacyId;
    switch(id)
    {
#define CK_INT8_LEGACY_TILE(id, ...) \
    case Instance::id: return on_tile(TypeTag<__VA_ARGS__>{});
#define CK_INT8_LEGACY_WASP(id, ...) \
    case Instance::id: return on_wasp(TypeTag<__VA_ARGS__>{});
#define CK_INT8_LEGACY_DIRECT(id) \
    case Instance::id: return on_direct_m16();
#define CK_INT8_LEGACY_DIRECT_EPI(id, ...) \
    case Instance::id: return on_tile(TypeTag<__VA_ARGS__, true>{});
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_legacy_instances.inc"
#undef CK_INT8_LEGACY_DIRECT_EPI
#undef CK_INT8_LEGACY_DIRECT
#undef CK_INT8_LEGACY_WASP
#undef CK_INT8_LEGACY_TILE
    default: return on_default();
    }
}

} // namespace ck_tile::int8_nt_instances

// SPDX-License-Identifier: MIT


namespace ck_tile {

template <bool BF, class P, class Epi = GroupedInt8NtScaledWaspEpilogue<P, BF>>
int launch_w8a8_int8_nt_wasp(
    const void* args, const void* scales, int g, int m, int n, hipStream_t stream)
{
    const int mm = P::Transpose ? n : m, nn = P::Transpose ? m : n;
    const int mt = (mm + P::BM - 1) / P::BM, nt = (nn + P::BN - 1) / P::BN;
    const dim3 grid(mt * nt, 1, g);
    // MaskedM16's tuned kernel uses the FP16 scalar fallback. New LDS routes
    // keep the requested output format in their scalar fallback.
    constexpr bool fallback_bf =
        BF && !std::is_same_v<P, int8_nt_instances::ScaledRawM256N384MaskedM16>;
    using Kernel = GroupedInt8NtScaledWaspKernel<P, fallback_bf, Epi>;
    launch_kernel(stream_config{stream, false},
                  make_kernel<P::Threads, 1>(Kernel{},
                                             grid,
                                             dim3(P::Threads),
                                             0,
                                             static_cast<const GemmTransKernelArg*>(args),
                                             static_cast<const Int8NtScaleArgs*>(scales)));
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, class P>
int launch_w8a8_int8_nt_cooperative(
    const void* args, const void* scales, int groups, int m, int n, hipStream_t stream)
{
    using Kernel = GroupedInt8NtScaledTileKernel<P, BF>;
    dim3 grid(P::MFirst ? (m + P::BM - 1) / P::BM : (n + P::BN - 1) / P::BN,
              P::MFirst ? (n + P::BN - 1) / P::BN : (m + P::BM - 1) / P::BM,
              groups);
    if constexpr(P::MGroup > 0)
    {
        const int mt = (m + P::BM - 1) / P::BM, nt = (n + P::BN - 1) / P::BN;
        grid = dim3(((mt + P::MGroup - 1) / P::MGroup) * P::MGroup * nt, 1, groups);
    }
    launch_kernel(stream_config{stream, false},
                  make_kernel<P::Threads, P::MinBlocks>(
                      Kernel{},
                      grid,
                      dim3(P::Threads),
                      0,
                      static_cast<const GemmTransKernelArg*>(args),
                      static_cast<const Int8NtScaleArgs*>(scales)));
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <bool BF, int Rows>
int launch_w8a8_int8_nt_k_parallel(
    const void* args, const void* scales, int g, int n, hipStream_t stream)
{
    using K = GroupedInt8NtScaledKParallelKernel<Rows, BF>;
    const stream_config config{stream, false};
    const dim3 grid((n + 3) / 4, 1, g);
    const dim3 threads(512);
    launch_kernel(config,
                  make_kernel<512, 1>(K{},
                                      grid,
                                      threads,
                                      0,
                                      static_cast<const GemmTransKernelArg*>(args),
                                      static_cast<const Int8NtScaleArgs*>(scales)));
    return hipGetLastError() == hipSuccess ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
                                           : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}



template <bool BF>
int dispatch_w8a8_int8_nt_instance(unsigned instance,
                                   const void* args,
                                   const void* scales,
                                   int g,
                                   int m,
                                   int n,
                                   hipStream_t stream)
{
    using namespace ck_tile::int8_nt_instances;
    switch(instance)
    {
#define CK_INT8_LEGACY_TILE(id, ...)                     \
    case static_cast<unsigned>(W8A8Int8NtLegacyId::id):  \
        return launch_w8a8_int8_nt_cooperative<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_LEGACY_WASP(id, ...)                     \
    case static_cast<unsigned>(W8A8Int8NtLegacyId::id):  \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_LEGACY_DIRECT(id) CK_INT8_LEGACY_TILE(id, DefaultFallbackTileProblem)
#define CK_INT8_LEGACY_DIRECT_EPI(id, ...) CK_INT8_LEGACY_TILE(id, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_legacy_instances.inc"
#undef CK_INT8_LEGACY_DIRECT_EPI
#undef CK_INT8_LEGACY_DIRECT
#undef CK_INT8_LEGACY_WASP
#undef CK_INT8_LEGACY_TILE
#define CK_INT8_SCALED_COOPERATIVE(id, ...)              \
    case int8_instance_ids::from_route(int8_routes::id): \
        return launch_w8a8_int8_nt_cooperative<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_SCALED_WASP(id, ...)                     \
    case int8_instance_ids::from_route(int8_routes::id): \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_SCALED_PAIRED_WASP(id, ...)                                                      \
    case int8_instance_ids::from_route(int8_routes::id):                                         \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__, GroupedInt8NtPairedStoreEpilogue<__VA_ARGS__, BF>>( \
            args, scales, g, m, n, stream);
#define CK_INT8_SCALED_K_PARALLEL(id, ...)                                   \
    case int8_instance_ids::from_route(int8_routes::id, 1):                  \
        return launch_w8a8_int8_nt_k_parallel<BF, 1>(args, scales, g, n, stream); \
    case int8_instance_ids::from_route(int8_routes::id, 2):                  \
        return launch_w8a8_int8_nt_k_parallel<BF, 2>(args, scales, g, n, stream);
#define CK_INT8_ROUTE(id, abi, kind, ...) CK_INT8_SCALED_##kind(id, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_routes.inc"
#undef CK_INT8_ROUTE
#undef CK_INT8_SCALED_K_PARALLEL
#undef CK_INT8_SCALED_PAIRED_WASP
#undef CK_INT8_SCALED_WASP
#undef CK_INT8_SCALED_COOPERATIVE
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
}

} // namespace ck_tile

#endif // !CK_TILE_W8A8_INT8_NT_ROUTES_ONLY

#pragma clang diagnostic pop
