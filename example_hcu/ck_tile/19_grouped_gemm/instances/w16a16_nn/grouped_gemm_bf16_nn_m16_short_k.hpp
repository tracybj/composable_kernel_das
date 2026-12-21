// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_bf16_nn_m16_nwaves.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_decode_packed_epilogue.hpp"

namespace ck_tile {
// After the last CTA barrier the two youngest B panels may still be read by
// another wave. Use the third slot for the output, away from the A panels.
template <int Stages>
struct M16ShortKOutput : M16CompactAGeometry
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
inline constexpr uint32_t kStoreOffset<M16ShortKOutput<Stages>> = M16ShortKOutput<Stages>::kOutputBase;
} // namespace v7u_epi_detail

template <typename AccTile, int Stages, bool Packed>
struct M16ShortKStore : M16NWavesStore<AccTile>
{
    using G = M16ShortKOutput<Stages>;
    using Standard = GroupedGemmV7SmallMStoreEpilogue<bf16_t, AccTile, G>;
    using Paired = GroupedGemmV7DecodePackedBf16Epilogue<G, AccTile>;
    static_assert(Standard::kSliceB * G::kWaves <= G::kLdsBytesB);
    static_assert(Paired::kSlicesPerBatch * Paired::kSliceBytes * G::kWaves <= G::kLdsBytesB);

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        if(p.d_stride != p.n || (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) != 0)
        {
            M16NWavesStore<AccTile>::store_tile(p, acc, smem);
            return;
        }
        if constexpr(Packed)
            Paired::template store_tile<true>(p, acc, smem);
        else
            Standard::store_tile(p, acc, smem);
    }
};
} // namespace ck_tile
