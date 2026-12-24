// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_dispatch.hpp"

extern "C" int ck_tile_w4a8_int8_nt_launch_wideb_private(unsigned output,
                                                         unsigned instance,
                                                         const void* args,
                                                         const void* scales,
                                                         int g,
                                                         int m,
                                                         int n,
                                                         int k,
                                                         hipStream_t stream)
{
    return output == ck_tile::w4a8_output_types::Fp16
               ? ck_tile::dispatch_w4a8_int8_nt_wideb_instance<false>(
                     instance, args, scales, g, m, n, k, stream)
               : ck_tile::dispatch_w4a8_int8_nt_wideb_instance<true>(
                     instance, args, scales, g, m, n, k, stream);
}
#endif
