// SPDX-License-Identifier: MIT
// CK-owned W8A8 NN device-argument provider. No host descriptor staging.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__) || defined(__gfx946__)
#include "providers/grouped_gemm_w8a8_nn_provider_impl.hpp"

extern "C" int ck_tile_hcu_grouped_gemm_fp8_e4m3_nn_resolve_variant(int g, int m, int n, int k)
{
    return ck_tile_provider_detail::w8a8_nn_resolve_variant_impl<ck_tile::fp8_t>(
        ck_tile::GroupedGemmArch::gfx938, g, m, n, k);
}

extern "C" int ck_tile_hcu_grouped_gemm_fp8_e4m3_nn_probe_variant(int variant, int g, int m, int n, int k)
{
    return ck_tile_provider_detail::w8a8_nn_probe_variant_impl<ck_tile::fp8_t>(variant, g, m, n, k);
}

extern "C" int ck_tile_hcu_grouped_gemm_fp8_e4m3_nn_run_device_args(
    int output_type,
    int variant,
    const void* device_args,
    const ck_tile_hcu_grouped_gemm_scales_v2* device_scales,
    int groups,
    int m,
    int n,
    int k,
    void* stream)
{
    return ck_tile_provider_detail::w8a8_nn_run_device_args_impl<ck_tile::fp8_t>(
        output_type, variant, device_args, device_scales, groups, m, n, k, stream);
}
#endif
