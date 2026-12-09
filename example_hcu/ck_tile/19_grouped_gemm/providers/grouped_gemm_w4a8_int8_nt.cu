// SPDX-License-Identifier: MIT
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"

#include <climits>
#include <cstdint>

namespace {

using Mmac = ck_tile::WarpGemmAttributeMmacImplI8I8I32M16N16K32;
using Args = ck_tile::GemmTransKernelArg;
using Scales = ck_tile_hcu_grouped_gemm_int8_scale_v2;

constexpr int WaveSize = 64;
constexpr int WavesPerBlock = 4;
constexpr int BlockN = WavesPerBlock * Mmac::kN;

__device__ uint32_t unpack_two_bytes(uint32_t packed)
{
    // Put each nibble in the sign position of a byte, as in Moe's INT8 MMAC path.
    return (packed & 0x00f0u) | ((packed & 0x000fu) << 12) |
           ((packed & 0xf000u) << 8) | ((packed & 0x0f00u) << 20);
}

template <typename C>
__global__ void grouped_w4a8_nt(const Args* args, const Scales* scales, int common_n, int common_k)
{
    const auto& arg = args[blockIdx.z].group_karg;
    const int tile_m = blockIdx.y * Mmac::kM;
    if(tile_m >= arg.M || arg.N != common_n || arg.K != common_k)
        return;

    const int lane = threadIdx.x % WaveSize;
    const int wave = threadIdx.x / WaveSize;
    const int tile_n = blockIdx.x * BlockN + wave * Mmac::kN;
    if(tile_n >= common_n)
        return;

    const int m = tile_m + lane % Mmac::kAMLane;
    const int load_n = tile_n + lane % Mmac::kBNLane;
    const int lane_k = lane / Mmac::kAMLane * Mmac::kABKPerLane;
    const auto* a = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const auto* a_row = m < arg.M ? a + int64_t{m} * arg.stride_As[0] : nullptr;
    const auto* b_row = load_n < common_n ? b + int64_t{load_n} * arg.stride_Bs[0] : nullptr;

    Mmac::CVecType acc{};
    for(int k_tile = 0; k_tile < common_k; k_tile += Mmac::kK)
    {
        const int k = k_tile + lane_k;
        Mmac::AInt8VecType a_values{};
        uint32_t b_packed = 0;
        if(k + Mmac::kABKPerLane <= common_k)
        {
            if(a_row)
                __builtin_memcpy(&a_values, a_row + k, sizeof(a_values));
            if(b_row)
                __builtin_memcpy(&b_packed, b_row + k / 2, sizeof(b_packed));
        }
        else
        {
            #pragma unroll
            for(int i = 0; i < Mmac::kABKPerLane; ++i)
                if(a_row && k + i < common_k)
                    a_values[i] = a_row[k + i];

            #pragma unroll
            for(int i = 0; i < Mmac::kABKPerLane / 2; ++i)
                if(b_row && k + 2 * i < common_k)
                    b_packed |= uint32_t{b_row[k / 2 + i]} << (8 * i);
        }

        const ck_tile::ext_vector_t<uint32_t, 2> b_values{
            unpack_two_bytes(b_packed), unpack_two_bytes(b_packed >> 16)};
        Mmac{}(acc, ck_tile::bit_cast<Mmac::AVecType>(a_values),
               ck_tile::bit_cast<Mmac::BVecType>(b_values));
    }

    if(m >= arg.M)
        return;

    const Scales& scale = scales[blockIdx.z];
    const float sa = scale.a ? scale.a[int64_t{m} * scale.a_stride] : 1.0f;
    auto* c_row = static_cast<C*>(arg.e_ptr) + int64_t{m} * arg.stride_E;
    #pragma unroll
    for(int i = 0; i < Mmac::kCN0PerLane; ++i)
    {
        const int n = tile_n + lane / Mmac::kCMLane + i * Mmac::kCNLane;
        if(n < common_n)
        {
            const float sb = scale.b ? scale.b[int64_t{n} * scale.b_stride] : 1.0f;
            // Every product is a multiple of 16. Remove the nibble-position factor
            // exactly before converting to FP32, so callers supply the original scale.
            c_row[n] = ck_tile::type_convert<C>((static_cast<float>(acc[i] / 16) * sa) * sb);
        }
    }
}

} // namespace

extern "C" int ck_tile_w4a8_int8_nt_launch_private(bool fp16,
                                                  const void* args,
                                                  const Scales* scales,
                                                  int groups,
                                                  int max_m,
                                                  int n,
                                                  int k,
                                                  hipStream_t stream)
{
    const dim3 grid((n - 1) / BlockN + 1, (max_m - 1) / Mmac::kM + 1, groups);
    const dim3 block(WavesPerBlock * WaveSize);
    if(fp16)
        grouped_w4a8_nt<ck_tile::half_t><<<grid, block, 0, stream>>>(
            static_cast<const Args*>(args), scales, n, k);
    else
        grouped_w4a8_nt<ck_tile::bf16_t><<<grid, block, 0, stream>>>(
            static_cast<const Args*>(args), scales, n, k);
    return hipPeekAtLastError() == hipSuccess ? 0 : -1;
}
#endif
