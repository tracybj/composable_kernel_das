// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_device_launch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instances.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_routes.hpp"

namespace ck_tile {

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
