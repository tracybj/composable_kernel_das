// SPDX-License-Identifier: MIT
#pragma once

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
    TRANS_M384_N256                  = 36,
    TRANS_M384_N256_SNAKE            = 37,
    PAIRED_M256_N384_MASKED_M4_NOSNAKE = 38,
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
