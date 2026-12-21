// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "grouped_gemm_bf16_nn_packed.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile::bf16_packed {
CK_TILE_DEVICE void retire_inputs()
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

template <class G, class Acc, bool Full, bool Drain, bool Packed, bool IsTail>
struct Output : GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>
{
    using Base = GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>;
    using Standard = GroupedGemmV7SmallMStoreEpilogue<bf16_t, Acc, G, Full, IsTail>;

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Acc& tile, void* lds)
    {
        const bool aligned = (p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0;
        if constexpr(!Packed)
        {
            // The stock epilogue already drains the input ring. Its vector
            // stores require aligned rows, so protect offset outputs below.
            if(aligned)
                return Standard::store_tile(p, tile, lds);
        }
        if constexpr(Drain)
            retire_inputs();
        else
        {
            // With a multiple of four stages the M64 pipeline has finished
            // the first two slots at its last block-wide barrier.
            static_assert(G::kNumStages == 4);
            static_assert(Base::kSlicesPerBatch * Base::kSliceBytes * G::kWaves <=
                          2 * G::kLdsBytesPerStage);
        }
        if constexpr(!Full)
        {
            // Waves that have no output may leave only after the barrier.
            const int wave_row = (threadIdx.x / G::kWaveSize / Base::kWaveColumns) * G::kWaveTileM;
            if(p.m_start + wave_row >= p.m)
                return;
        }
        if(Full && aligned)
            Base::store_tile(p, tile, lds);
        else
            Base::template store_tile<true>(p, tile, lds);
    }
};

using Row = tensor_layout::gemm::RowMajor;
template <class Config>
using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
    Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;
} // namespace ck_tile::bf16_packed
