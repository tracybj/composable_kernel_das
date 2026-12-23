// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_uniform.hpp"

namespace ck_tile {

// A transposed LDS read supplies four K pairs at two adjacent columns per
// 64-bit fragment. Output 0..3 and 4..7 are the two MMAC columns, with a
// separate pass for each K parity.
template <class T>
struct W4A16NNDecodePolicy
{
    using Words = ext_vector_t<uint32_t, 4>;
    using V8    = v7u::vec8_bf16;
    static_assert(std::is_same_v<T, bf16_t>);

    using Pair = ext_vector_t<unsigned, 2>;

    // Four adjacent codes become two BF16 pairs. Decode and the 256-row
    // kernel put even and odd columns in separate MMAC fragments.
    template <int Shift, bool SplitColumns>
    CK_TILE_DEVICE static Pair lookup(unsigned code)
    {
        static_assert(Shift == 0 || Shift == 4);
        // v_perm selects bytes 0..7 from its two source words.
        // Selectors 8..11 expand the sign bit of bytes 1,3,5,7,
        // 12 returns zero and 13..15 return 0xff. Flipping bit 3
        // exchanges the two ranges. The constants include the XOR
        // correction for the non-table selector in each pair.
        // lo/hi are the two bytes of bf16(q-8) for each of four q's.
        const unsigned q     = (code >> Shift) & 0x0f0f0f0f;
        const unsigned other = q ^ 0x08080808;
        const unsigned lo    = __builtin_amdgcn_perm(0x7fffbf80u, 0xa0c0e000u, q) ^
                            __builtin_amdgcn_perm(0x1f3f5f80u, 0x40ff7fffu, other);
        const unsigned hi = __builtin_amdgcn_perm(0x403f3fc0u, 0x3f3fc0c1u, q) ^
                            __builtin_amdgcn_perm(0xbfbfbf40u, 0x40403fffu, other);
        return {__builtin_amdgcn_perm(hi, lo, SplitColumns ? 0x06020400u : 0x05010400u),
                __builtin_amdgcn_perm(hi, lo, SplitColumns ? 0x07030501u : 0x07030602u)};
    }

    template <int Shift>
    CK_TILE_DEVICE static V8 unpack(Words b, int f)
    {
        static_assert(Shift == 0 || Shift == 4);
        Words result;
#pragma unroll
        for(int j = 0; j < 2; ++j)
        {
            const unsigned code = b[2 * f + j];
            const auto pair     = lookup<Shift, true>(code);
            result[j]           = pair[0];
            result[j + 2]       = pair[1];
        }
        return bit_cast<V8>(result);
    }
};

// Each byte spans two K rows in one column. The K32 path expands
// eight adjacent columns into a single 16-byte BF16 LDS write.
template <class T>
struct W4A16NNPolicy
{
    using Bytes8  = ext_vector_t<uint32_t, 2>;
    using Decoder = W4A16NNDecodePolicy<T>;

    template <int Shift>
    CK_TILE_DEVICE static auto unpack(Bytes8 v)
    {
        const auto lo = Decoder::template lookup<Shift, false>(v[0]);
        const auto hi = Decoder::template lookup<Shift, false>(v[1]);
        return typename Decoder::Words{lo[0], lo[1], hi[0], hi[1]};
    }
};
} // namespace ck_tile
