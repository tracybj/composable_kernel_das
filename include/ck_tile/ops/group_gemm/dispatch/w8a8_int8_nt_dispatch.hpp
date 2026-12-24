// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_device_launch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instances.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"

namespace ck_tile {

template <typename InDataType, bool BF>
int dispatch_w8a8_nt_instance(unsigned instance,
                              const void* args,
                              const void* scales,
                              int g,
                              int m,
                              int n,
                              hipStream_t stream)
{
    using Inst = W8a8NtInstances<InDataType>;
    switch(static_cast<Int8NtInstanceKey>(instance))
    {
#define CK_NT_TYPE(name) typename Inst::name
#define CK_NT_TMPL(...) typename Inst::template __VA_ARGS__
#define CK_INT8_NT_LAUNCH_COOPERATIVE(name, ...)                       \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_cooperative<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_NT_LAUNCH_WASP(name, ...)                              \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__>(args, scales, g, m, n, stream);
#define CK_INT8_NT_LAUNCH_PAIRED_WASP(name, ...)                       \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_wasp<BF, __VA_ARGS__, GroupedInt8NtPairedStoreEpilogue<__VA_ARGS__, BF>>( \
            args, scales, g, m, n, stream);
#define CK_INT8_NT_LAUNCH_K_PARALLEL(name, rows)                       \
    case Int8NtInstanceKey::name:                                       \
        return launch_w8a8_int8_nt_k_parallel<BF, rows, InDataType>(args, scales, g, n, stream);
#define CK_INT8_NT_LAUNCH_E4M3_PAIRED_WASP(name, ...)                                             \
    case Int8NtInstanceKey::name:                                                                 \
        if constexpr(BF && std::is_same_v<InDataType, fp8_t>)                                     \
            return launch_w8a8_int8_nt_wasp<                                                      \
                BF, __VA_ARGS__, GroupedInt8NtPairedStoreEpilogue<__VA_ARGS__, BF>>(              \
                args, scales, g, m, n, stream);                                                   \
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
#define CK_INT8_NT_LAUNCH_E4M3_SMALL(name, ...)                                                   \
    case Int8NtInstanceKey::name:                                                                 \
        if constexpr(BF && std::is_same_v<InDataType, fp8_t>)                                     \
        {                                                                                         \
            using Kernel = __VA_ARGS__;                                                           \
            return launch_w8a8_int8_nt_cooperative<BF, typename Kernel::Problem, Kernel>(         \
                args, scales, g, m, n, stream);                                                   \
        }                                                                                         \
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
#define CK_INT8_NT_LAUNCH_E4M3_WASP(name, ...)                                                    \
    case Int8NtInstanceKey::name:                                                                 \
        if constexpr(BF && std::is_same_v<InDataType, fp8_t>)                                     \
            return launch_w8a8_int8_nt_wasp<                                                      \
                BF, __VA_ARGS__, GroupedFp8NtPrefetchedEpilogue<__VA_ARGS__>>(                    \
                args, scales, g, m, n, stream);                                                   \
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
#define CK_INT8_NT_INSTANCE(name, value, kind, ...) CK_INT8_NT_LAUNCH_##kind(name, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_list.inc"
#undef CK_INT8_NT_INSTANCE
#undef CK_INT8_NT_LAUNCH_E4M3_PAIRED_WASP
#undef CK_INT8_NT_LAUNCH_E4M3_SMALL
#undef CK_INT8_NT_LAUNCH_E4M3_WASP
#undef CK_INT8_NT_LAUNCH_K_PARALLEL
#undef CK_INT8_NT_LAUNCH_PAIRED_WASP
#undef CK_INT8_NT_LAUNCH_WASP
#undef CK_INT8_NT_LAUNCH_COOPERATIVE
#undef CK_NT_TMPL
#undef CK_NT_TYPE
    case Int8NtInstanceKey::none:
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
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
    return dispatch_w8a8_nt_instance<int8_t, BF>(instance, args, scales, g, m, n, stream);
}

} // namespace ck_tile
