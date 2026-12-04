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

#include <algorithm>
#include <limits>

namespace {

template <class P>
int probe_nt_cooperative(int g, int m, int n, int k, int uniform, int dense_or_contig)
{
    if(g <= 0 || g > 65535 || m <= 0 || n <= 0 || n % 4 != 0 || k < 256 || k > 131056 || k % 16 != 0)
        return 0;
    if constexpr(P::Aligned)
    {
        if(!uniform || !dense_or_contig || m % P::BM != 0 || n % P::BN != 0 || k < P::BK || k % P::BK != 0)
            return 0;
    }
    return 1;
}

template <class P>
int probe_nt_wasp(int g, int m, int n, int k, int max_stride_a, int max_stride_b, int uniform)
{
    if(!uniform || g <= 0 || g > 65535 || m <= 0 || n <= 0 || k < 128 || k % 128 != 0 || k >= 16384)
        return 0;
    const int mm           = P::Transpose ? n : m;
    const int nn           = P::Transpose ? m : n;
    const int stride_a_eff = P::Transpose ? max_stride_b : max_stride_a;
    const int stride_b_eff = P::Transpose ? max_stride_a : max_stride_b;
    constexpr int m_align  = (P::Transpose && P::Pipeline::MasksInactiveN) ? 16 : P::BM;
    constexpr int n_align  = (P::BN == 384 || P::Pipeline::MasksInactiveN) ? 32 : P::BN;
    if(mm % m_align != 0 || nn % n_align != 0 || stride_b_eff <= 0)
        return 0;
    if constexpr(P::Pipeline::BAddressMode == 0)
    {
        if(stride_b_eff >= 16384)
            return 0;
    }
    const long long min_m_span = static_cast<long long>(std::min<int>(P::BM, mm)) * stride_a_eff;
    const long long n_span     = static_cast<long long>(nn) * stride_b_eff;
    if(min_m_span > 0x7fffffffLL || n_span > 0x7fffffffLL)
        return 0;
    return 1;
}

template <int Rows>
int probe_nt_k_parallel(int g, int m, int n, int k, int uniform, int dense)
{
    if(!uniform || !dense || g <= 0 || g > 65535 || m != Rows || n <= 0 || n % 4 != 0 || k < 128 ||
       k % 16 != 0)
        return 0;
    return 1;
}

} // namespace

extern "C" int ck_tile_w8a8_int8_nt_probe_private(unsigned instance,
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
    (void)max_stride_c;
    const int dense_or_contig =
        (dense || (max_stride_a == k && max_stride_b == k && max_stride_c == n)) ? 1 : 0;
    constexpr bool BF = true;
    using namespace ck_tile::int8_nt_instances;
    using namespace ck_tile;
    switch(instance)
    {
#define CK_INT8_LEGACY_TILE(id, ...)     case static_cast<unsigned>(W8A8Int8NtLegacyId::id):         return probe_nt_cooperative<__VA_ARGS__>(g, m, n, k, uniform, dense_or_contig);
#define CK_INT8_LEGACY_WASP(id, ...)     case static_cast<unsigned>(W8A8Int8NtLegacyId::id):         return probe_nt_wasp<__VA_ARGS__>(g, m, n, k, max_stride_a, max_stride_b, uniform);
#define CK_INT8_LEGACY_DIRECT(id) CK_INT8_LEGACY_TILE(id, DefaultFallbackTileProblem)
#define CK_INT8_LEGACY_DIRECT_EPI(id, ...) CK_INT8_LEGACY_TILE(id, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_legacy_instances.inc"
#undef CK_INT8_LEGACY_DIRECT_EPI
#undef CK_INT8_LEGACY_DIRECT
#undef CK_INT8_LEGACY_WASP
#undef CK_INT8_LEGACY_TILE
#define CK_INT8_SCALED_COOPERATIVE(id, ...)     case int8_instance_ids::from_route(int8_routes::id):         return probe_nt_cooperative<__VA_ARGS__>(g, m, n, k, uniform, dense_or_contig);
#define CK_INT8_SCALED_WASP(id, ...)     case int8_instance_ids::from_route(int8_routes::id):         return probe_nt_wasp<__VA_ARGS__>(g, m, n, k, max_stride_a, max_stride_b, uniform);
#define CK_INT8_SCALED_PAIRED_WASP(id, ...) CK_INT8_SCALED_WASP(id, __VA_ARGS__)
#define CK_INT8_SCALED_K_PARALLEL(id, ...)     case int8_instance_ids::from_route(int8_routes::id, 1):         return probe_nt_k_parallel<1>(g, m, n, k, uniform, dense_or_contig);     case int8_instance_ids::from_route(int8_routes::id, 2):         return probe_nt_k_parallel<2>(g, m, n, k, uniform, dense_or_contig);
#define CK_INT8_ROUTE(id, abi, kind, ...) CK_INT8_SCALED_##kind(id, __VA_ARGS__)
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_routes.inc"
#undef CK_INT8_ROUTE
#undef CK_INT8_SCALED_K_PARALLEL
#undef CK_INT8_SCALED_PAIRED_WASP
#undef CK_INT8_SCALED_WASP
#undef CK_INT8_SCALED_COOPERATIVE
    default: return 0;
    }
}

#endif
