// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/kernel/w4a16_bf16_nn_kernel.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using BF = ck_tile::bf16_t;

// Independent of the production bias-add conversion. NaNs retain the sign
// and representable payload and are always quiet, including tiny sNaNs.
CK_TILE_HOST_DEVICE uint16_t expected(uint32_t bits)
{
    const uint32_t hi = bits >> 16;
    const uint32_t lo = bits & 0xffffu;
    if((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>(hi | 0x40u);
    return static_cast<uint16_t>(hi + (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))));
}

// Each lane visits a disjoint residue class modulo 2^18. Avoid arithmetic
// on the input float so that sNaNs reach the converter unchanged.
constexpr unsigned lane_bits = 18;
constexpr unsigned threads   = 1u << lane_bits;
__global__ void check_conversion(uint2* failures)
{
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 count{};
#pragma unroll 1
    for(unsigned i = 0; i < (1u << (32 - lane_bits)); ++i)
    {
        const uint32_t bits = (i << lane_bits) | lane;
        const auto value    = ck_tile::bit_cast<float>(bits);
        const BF got        = ck_tile::v7u_epi_detail::fp32_to<BF>(value);
        count.x += ck_tile::bit_cast<uint16_t>(got) != expected(bits);

        // The XOR permutes all encodings and puts NaNs next to non-NaNs.
        // Validate both halfwords independently, including the fast path.
        const uint32_t other = bits ^ 0x80800001u;
        const auto second    = ck_tile::bit_cast<float>(other);
        struct
        {
            ck_tile::v7u::vec4_fp32 v[1];
        } tile{{{value, second, 0.f, 0.f}}};
        const uint32_t packed = ck_tile::bf16_wave_has_nan<1>(tile)
                                    ? ck_tile::f32x2_to_bf16x2_rne_safe(value, second)
                                    : ck_tile::f32x2_to_bf16x2_rne_no_nan(value, second);
        count.y += packed != (uint32_t{expected(bits)} | (uint32_t{expected(other)} << 16));
    }
    failures[lane] = count;
}

bool test_conversion()
{
    std::vector<uint2> counts(threads);
    ck_tile::DeviceMem errors(threads * sizeof(uint2));
    check_conversion<<<threads / 256, 256>>>(static_cast<uint2*>(errors.GetDeviceBuffer()));
    HIP_CHECK_ERROR(hipGetLastError());
    errors.FromDevice(counts.data());
    uint64_t scalar = 0, pairs = 0;
    for(const auto& x : counts)
    {
        scalar += x.x;
        pairs += x.y;
    }
    std::cout << "FP32 to BF16 checked=" << (uint64_t{1} << 32) << " scalar_failed=" << scalar
              << " pair_failed=" << pairs << '\n';
    return scalar == 0 && pairs == 0;
}

struct Case
{
    uint32_t id;
    int groups, m, n, k;
};

// Exercise actual grouped kernels with two nonzero K positions in different
// panels. Rows include both RNE tie directions, zero, infinity and NaN.
// Neighboring columns have independent scales (including NaN and infinity).
bool test_kernel(const Case& shape)
{
    const auto [id, g, m, n, k] = shape;
    constexpr std::array<uint16_t, 8> first{
        0, 0x3f80, 0x3f80, 0x3f80, 0xbf80, 0x7f80, 0x7f81, 0xffff};
    constexpr std::array<uint16_t, 8> last{0, 0, 0x3b80, 0x3c40, 0xbb80, 0, 0, 0};
    constexpr std::array<uint16_t, 16> scales{0x3f80,
                                              0xbf80,
                                              0x7f80,
                                              0xff80,
                                              0,
                                              0x8000,
                                              0x7f81,
                                              0xff81,
                                              0x7fff,
                                              0xffff,
                                              0x7fc0,
                                              0xffc1,
                                              0x3f00,
                                              0x4000,
                                              0xbf00,
                                              0xc000};
    constexpr int guard         = 64;
    constexpr uint16_t sentinel = 0x5a5a;
    const size_t stride         = static_cast<size_t>(m) * n + 2 * guard;
    std::vector<uint16_t> a(static_cast<size_t>(g) * m * k, 0), s(static_cast<size_t>(g) * n),
        c(g * stride, sentinel);
    std::vector<uint8_t> b(static_cast<size_t>(g) * (k / 2) * n, 0x88);
    using Arg   = ck_tile::GemmTransKernelArg;
    using Scale = ck_tile_hcu_grouped_gemm_w4a16_scale_v2;
    std::vector<Arg> args;
    std::vector<Scale> factors;
    ck_tile::DeviceMem da(a.size() * 2), db(b.size()), ds(s.size() * 2), dc(c.size() * 2),
        dargs(g * sizeof(Arg)), df(g * sizeof(Scale));
    auto* ap = static_cast<BF*>(da.GetDeviceBuffer());
    auto* bp = static_cast<uint8_t*>(db.GetDeviceBuffer());
    auto* sp = static_cast<BF*>(ds.GetDeviceBuffer());
    auto* cp = static_cast<BF*>(dc.GetDeviceBuffer());
    // Expert 0 mixes specials. Expert 1 is finite. In later experts only
    // the last column can generate NaNs, and only after scaling a zero.
    const auto row_code = [](int i, int row) { return i == 0 ? row % 8 : row % 5; };
    for(int i = 0; i < g; ++i)
    {
        for(int row = 0; row < m; ++row)
        {
            const auto pattern = row_code(i, row);
            const auto offset  = (i * m + row) * k;
            a[offset]          = first[pattern];
            a[offset + k - 1]  = last[pattern];
        }
        for(int col = 0; col < n; ++col)
        {
            s[i * n + col]                       = i == 0 ? scales[col % 16]
                                                          : (i > 1 && col == n - 1 ? uint16_t{0x7f80} : scales[col % 2]);
            b[i * (k / 2) * n + col]             = 0x89;
            b[((i + 1) * (k / 2) - 1) * n + col] = 0x98;
        }
        args.emplace_back(ck_tile::UniversalGemmKernelArgs<1, 1, 0>{{ap + i * m * k},
                                                                    {bp + i * (k / 2) * n},
                                                                    {},
                                                                    cp + i * stride + guard,
                                                                    m,
                                                                    n,
                                                                    k,
                                                                    {k},
                                                                    {n},
                                                                    {},
                                                                    n,
                                                                    1});
        factors.push_back({sp + i * n});
    }
    da.ToDevice(a.data());
    db.ToDevice(b.data());
    ds.ToDevice(s.data());
    dc.ToDevice(c.data());
    dargs.ToDevice(args.data());
    df.ToDevice(factors.data());
    ck_tile_hcu_grouped_gemm_problem_v2 p{};
    p.struct_size = sizeof(p);
    p.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    p.a_data_type = p.c_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
    p.b_data_type                 = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT4_V2;
    p.layout                      = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    p.quant_mode                  = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_B_V2;
    p.group_count                 = g;
    p.k_batch                     = 1;
    p.m.extent = p.max_m = m;
    p.n.extent = p.max_stride_b = p.max_stride_c = n;
    p.k.extent = p.max_stride_a = k;
    ck_tile_hcu_grouped_gemm_launch_v2 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = p.abi_version;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.device_scales        = df.GetDeviceBuffer();
    launch.expected_instance_id = id;
    const int rc = ck_tile_hcu_grouped_gemm_run_instance_v2(&p, id, &launch, nullptr);
    if(rc != 0)
    {
        std::cerr << "launch failed id=" << id << " rc=" << rc << '\n';
        return false;
    }
    dc.FromDevice(c.data());
    size_t failed = 0, nans = 0;
    const auto as_float = [](uint16_t x) { return ck_tile::bit_cast<float>(uint32_t{x} << 16); };
    for(int i = 0; i < g; ++i)
    {
        const auto* out = c.data() + i * stride;
        for(int j = 0; j < guard; ++j)
            failed += out[j] != sentinel || out[stride - 1 - j] != sentinel;
        for(int row = 0; row < m; ++row)
        {
            const auto pattern = row_code(i, row);
            const float acc    = as_float(first[pattern]) + as_float(last[pattern]);
            for(int col = 0; col < n; ++col)
            {
                const uint16_t got  = out[guard + row * n + col];
                const uint32_t bits = ck_tile::bit_cast<uint32_t>(acc * as_float(s[i * n + col]));
                // MMAC or the multiply can canonicalize the NaN before conversion.
                const bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
                nans += nan;
                failed += nan ? (got & 0x7fc0u) != 0x7fc0u : got != expected(bits);
            }
        }
    }
    std::cout << "id=" << id << " g=" << g << " m=" << m << " n=" << n << " k=" << k
              << " checked=" << g * m * n << " nan=" << nans << " failed=" << failed << '\n';
    return failed == 0 && nans > 0;
}
} // namespace

int main()
{
    // All BF16 instances, including compact and full split-K, interleaved
    // scheduling, eight-wave paired stores and both N and K tails.
    const Case cases[]{
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_K32_V2, 2, 67, 144, 80},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N256_V2, 2, 13, 144, 512},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N256_V2, 2, 29, 144, 512},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N128_V2, 2, 128, 128, 128},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M256_N256_V2, 3, 256, 256, 128},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N256_V2, 2, 128, 256, 128},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N256_V2, 2, 128, 272, 80},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N256_V2, 81, 128, 256, 128},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N256_V2, 41, 128, 272, 80},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N128_V2, 2, 15, 128, 512},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N64_V2, 2, 16, 128, 1024},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N128_V2, 2, 30, 128, 512},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N128_V2, 2, 32, 128, 2560},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N256_V2, 2, 64, 256, 128},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N256_V2, 2, 64, 272, 80},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N128_V2, 2, 64, 128, 128},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N128_V2, 2, 64, 144, 80},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N128_V2, 16, 64, 2048, 128}};
    bool ok = test_conversion();
    for(const auto& shape : cases)
        ok = test_kernel(shape) && ok;
    return ok ? 0 : 1;
}
