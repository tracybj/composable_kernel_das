// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__) || defined(__gfx946__)
#include "providers/grouped_gemm_w8a8_nt_provider_impl.hpp"

extern "C" int ck_tile_w8a8_fp8_e5m2_nt_launch_private(unsigned output,
                                       unsigned instance,
                                       const void* args,
                                       const void* scales,
                                       int g,
                                       int m,
                                       int n,
                                       hipStream_t stream)
{
    return ck_tile_provider_detail::w8a8_nt_launch_private_impl<ck_tile::bf8_t>(
        output, instance, args, scales, g, m, n, stream);
}

extern "C" int ck_tile_w8a8_fp8_e5m2_nt_probe_private(unsigned instance,
                                      int g,
                                      int m,
                                      int n,
                                      int k,
                                      int max_stride_a,
                                      int max_stride_b,
                                      int max_stride_c,
                                      int uniform,
                                      int dense)
{
    return ck_tile_provider_detail::w8a8_nt_probe_private_impl<ck_tile::bf8_t>(
        instance, g, m, n, k, max_stride_a, max_stride_b, max_stride_c, uniform, dense);
}

#endif
