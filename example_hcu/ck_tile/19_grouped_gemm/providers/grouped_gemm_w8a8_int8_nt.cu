// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_dispatch.hpp"

#include <cstddef>

extern "C" std::size_t ck_tile_w8a8_int8_nt_device_args_size_private()
{
    return sizeof(ck_tile::GemmTransKernelArg);
}

extern "C" int ck_tile_w8a8_int8_nt_launch_private(unsigned output,
                                                   unsigned instance,
                                                   const void* args,
                                                   const void* scales,
                                                   int g,
                                                   int m,
                                                   int n,
                                                   hipStream_t stream)
{
    return output == ck_tile::int8_output_types::Bf16
               ? ck_tile::dispatch_w8a8_int8_nt_instance<true>(
                     instance, args, scales, g, m, n, stream)
               : ck_tile::dispatch_w8a8_int8_nt_instance<false>(
                     instance, args, scales, g, m, n, stream);
}
#endif
