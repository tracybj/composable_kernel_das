// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/host.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_prefill_pipeline.hpp"

#include <array>
#include <iostream>

namespace {
using Mode = ck_tile::W4A16NNPrefillMode;
// For every byte position exercise all pairs. Adjacent bytes differ to detect
// a column permutation even when the low and high nibbles are equal.
template <class T, bool Decode, int M, int N, Mode Schedule>
__global__ void test_unpack(uint16_t* dst)
{
    using Policy     = ck_tile::W4A16NNPolicy<T>;
    const unsigned i = threadIdx.x;
    typename Policy::Bytes8 v{};
#pragma unroll
    for(int j = 0; j < 8; ++j)
        v[j / 4] |= ((i + 37u * j) & 255u) << (8 * (j % 4));
    if constexpr(M != 0)
    {
        using Pipeline = ck_tile::W4A16NNPrefillPipeline<T, M, N, false, Schedule>;
        typename Pipeline::Raw raw;
        __builtin_memcpy(&raw, &v, sizeof(raw));
        constexpr int bytes = sizeof(raw);
        using Vec           = ck_tile::ext_vector_t<uint16_t, bytes>;
        const auto even     = ck_tile::bit_cast<Vec>(Pipeline::template expand<0>(raw));
        const auto odd      = ck_tile::bit_cast<Vec>(Pipeline::template expand<4>(raw));
#pragma unroll
        for(int j = 0; j < bytes; ++j)
        {
            const int col                  = Pipeline::G::kPairedColumns ? (j % 2) * 2 + j / 2 : j;
            dst[2 * (i * bytes + col)]     = even[j];
            dst[2 * (i * bytes + col) + 1] = odd[j];
        }
        return;
    }
    if constexpr(Decode)
    {
        using DecodePolicy = ck_tile::W4A16NNDecodePolicy<T>;
        // LDS supplies adjacent columns in alternating bytes. Test all
        // byte positions of both fragments against scalar nibble decoding.
        typename DecodePolicy::Words b{};
#pragma unroll
        for(int j = 0; j < 16; ++j)
            b[j / 4] |= ((i + 37u * j) & 255u) << (8 * (j % 4));
#pragma unroll
        for(int f = 0; f < 2; ++f)
        {
            const auto even = DecodePolicy::template unpack<0>(b, f);
            const auto odd  = DecodePolicy::template unpack<4>(b, f);
#pragma unroll
            for(int j = 0; j < 8; ++j)
            {
                const int byte             = f * 8 + (j % 4) * 2 + j / 4;
                dst[i * 32 + 2 * byte]     = even[j];
                dst[i * 32 + 2 * byte + 1] = odd[j];
            }
        }
        return;
    }
    using Vec       = ck_tile::ext_vector_t<uint16_t, 8>;
    const auto even = ck_tile::bit_cast<Vec>(Policy::template unpack<0>(v));
    const auto odd  = ck_tile::bit_cast<Vec>(Policy::template unpack<4>(v));
#pragma unroll
    for(int j = 0; j < 8; ++j)
    {
        dst[i * 16 + 2 * j]     = even[j];
        dst[i * 16 + 2 * j + 1] = odd[j];
    }
}

template <class T, bool Decode = false, int M = 0, int N = 0, Mode Schedule = Mode::Standard>
bool check(const char* name)
{
    constexpr int count = [] {
        if constexpr(M != 0)
            return 2 *
                   static_cast<int>(sizeof(
                       typename ck_tile::W4A16NNPrefillPipeline<T, M, N, false, Schedule>::Raw));
        else
            return Decode ? 32 : 16;
    }();
    std::array<uint16_t, 256 * count> out{};
    ck_tile::DeviceMem mem(sizeof(out));
    test_unpack<T, Decode, M, N, Schedule>
        <<<1, 256>>>(static_cast<uint16_t*>(mem.GetDeviceBuffer()));
    HIP_CHECK_ERROR(hipGetLastError());
    mem.FromDevice(out.data());
    int errors = 0;
    for(int i = 0; i < 256; ++i)
        for(int j = 0; j < count; ++j)
        {
            const int code   = ((i + 37 * (j / 2)) >> (4 * (j % 2))) & 15;
            const T expected = ck_tile::type_convert<T>(static_cast<float>(code - 8));
            if(out[i * count + j] != ck_tile::bit_cast<uint16_t>(expected))
                ++errors;
        }
    std::cout << name << " packed_codes=256 checked=" << out.size() << " failed=" << errors << '\n';
    return errors == 0;
}
} // namespace

int main()
{
    using BF = ck_tile::bf16_t;
    bool ok  = check<BF>("k32");
    ok &= check<BF, true>("decode");
    ok &= check<BF, false, 128, 128>("m128n128");
    ok &= check<BF, false, 128, 256>("m128n256");
    ok &= check<BF, false, 256, 256>("m256n256");
    ok &= check<BF, false, 64, 128>("m64n128");
    ok &= check<BF, false, 64, 256>("m64n256");
    ok &= check<BF, false, 128, 256, Mode::EightWave>("m128n256w8");
    ok &= check<BF, false, 128, 256, Mode::EightWavePaired>("m128n256w8paired");
    return ok ? 0 : 1;
}
