// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_fp16_nn_m16_nwaves.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_decode_packed_epilogue.hpp"

namespace ck_tile {
// After the last CTA barrier the two youngest B panels may still be read by
// another wave. Use the third slot for the output, away from the A panels.
template <int Stages>
struct Fp16M16ShortKOutput : Fp16M16CompactAGeometry
{
    static_assert(Stages == 16 || Stages == 24);
    static_assert(kNumStagesB == 3);
    static constexpr unsigned kOutputSlot = Stages % kNumStagesB;
    static constexpr unsigned kOutputBase = kLdsBaseB + kOutputSlot * kLdsBytesB;
    static_assert(kOutputSlot != (Stages - 2) % kNumStagesB &&
                  kOutputSlot != (Stages - 1) % kNumStagesB);
    static_assert(kOutputBase + kLdsBytesB <= kLdsBaseA);
};

namespace v7u_epi_detail {
template <int Stages>
inline constexpr uint32_t kStoreOffset<Fp16M16ShortKOutput<Stages>> = Fp16M16ShortKOutput<Stages>::kOutputBase;
} // namespace v7u_epi_detail

template <typename AccTile, int Stages, bool Packed>
struct Fp16M16ShortKStore : Fp16M16NWavesStore<AccTile>
{
    using G = Fp16M16ShortKOutput<Stages>;
    using Standard = GroupedGemmV7SmallMStoreEpilogue<half_t, AccTile, G>;
    using Paired = GroupedGemmV7DecodePackedFp16Epilogue<G, AccTile, false, false>;
    static_assert(Standard::kSliceB * G::kWaves <= G::kLdsBytesB);
    static_assert(Paired::kSlicesPerBatch * Paired::kSliceBytes * G::kWaves <= G::kLdsBytesB);

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        if(p.d_stride != p.n || (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) != 0)
        {
            Fp16M16NWavesStore<AccTile>::store_tile(p, acc, smem);
            return;
        }
        using Store = std::conditional_t<Packed, Paired, Standard>;
        Store::store_tile(p, acc, smem);
    }
};
} // namespace ck_tile
