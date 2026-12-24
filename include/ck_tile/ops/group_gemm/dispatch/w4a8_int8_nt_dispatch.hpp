// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_device_launch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_ids.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instances.hpp"

namespace ck_tile {

template <bool BF>
int dispatch_w4a8_int8_nt_wasp_instance(unsigned instance,
                                        const void* args,
                                        const void* scales,
                                        int g,
                                        int m,
                                        int n,
                                        int k,
                                        hipStream_t stream)
{
    using namespace w4a8_nt_instances;
    switch(static_cast<W4a8NtInstanceKey>(instance))
    {
#define CK_W4A8_NT_DISPATCH_WASP(name, ...) \
    case W4a8NtInstanceKey::name: return launch_w4a8_wasp_instance<BF, __VA_ARGS__>(args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_DISPATCH_WIDEB(name, ...)
#define CK_W4A8_NT_DISPATCH_WAVE_KPART(name, ...)
#define CK_W4A8_NT_DISPATCH_DECODE(name, ...)
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) CK_W4A8_NT_DISPATCH_##kind(name, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
#undef CK_W4A8_NT_DISPATCH_DECODE
#undef CK_W4A8_NT_DISPATCH_WAVE_KPART
#undef CK_W4A8_NT_DISPATCH_WIDEB
#undef CK_W4A8_NT_DISPATCH_WASP
    case W4a8NtInstanceKey::none:
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
}

template <bool BF>
int dispatch_w4a8_int8_nt_wideb_instance(unsigned instance,
                                         const void* args,
                                         const void* scales,
                                         int g,
                                         int m,
                                         int n,
                                         int k,
                                         hipStream_t stream)
{
    switch(static_cast<W4a8NtInstanceKey>(instance))
    {
#define CK_W4A8_NT_DISPATCH_WASP(name, ...)
#define CK_W4A8_NT_DISPATCH_WIDEB(name, ...) \
    case W4a8NtInstanceKey::name: return launch_w4a8_wideb_instance<BF, __VA_ARGS__>(args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_DISPATCH_WAVE_KPART(name, ...)
#define CK_W4A8_NT_DISPATCH_DECODE(name, ...)
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) CK_W4A8_NT_DISPATCH_##kind(name, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
#undef CK_W4A8_NT_DISPATCH_DECODE
#undef CK_W4A8_NT_DISPATCH_WAVE_KPART
#undef CK_W4A8_NT_DISPATCH_WIDEB
#undef CK_W4A8_NT_DISPATCH_WASP
    case W4a8NtInstanceKey::none:
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
}

template <bool BF>
int dispatch_w4a8_int8_nt_decode_instance(unsigned instance,
                                          const void* args,
                                          const void* scales,
                                          int g,
                                          int m,
                                          int n,
                                          int k,
                                          hipStream_t stream)
{
    switch(static_cast<W4a8NtInstanceKey>(instance))
    {
#define CK_W4A8_NT_DISPATCH_WASP(name, ...)
#define CK_W4A8_NT_DISPATCH_WIDEB(name, ...)
#define CK_W4A8_NT_DISPATCH_WAVE_KPART(name, ...) \
    case W4a8NtInstanceKey::name: return launch_w4a8_wave_kparts_instance<BF, __VA_ARGS__>(args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_DISPATCH_DECODE(name, ...) \
    case W4a8NtInstanceKey::name: return __VA_ARGS__(args, scales, g, m, n, k, stream);
#define CK_W4A8_NT_INSTANCE(name, value, kind, ...) CK_W4A8_NT_DISPATCH_##kind(name, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_instance_list.inc"
#undef CK_W4A8_NT_INSTANCE
#undef CK_W4A8_NT_DISPATCH_DECODE
#undef CK_W4A8_NT_DISPATCH_WAVE_KPART
#undef CK_W4A8_NT_DISPATCH_WIDEB
#undef CK_W4A8_NT_DISPATCH_WASP
    case W4a8NtInstanceKey::none:
    default: return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }
}

} // namespace ck_tile
