// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "gemm_pipeline_decode_nn_cooperative.hpp"

// Unified into decode_nn_cooperative with Waves = 8; forwarding aliases kept for compatibility.
namespace ck_tile {
namespace decode_nn_cooperative_wide {
using namespace decode_nn_mainline;

template<int Rows, int BlockK, int Depth>
using Geometry = decode_nn_cooperative::Geometry<Rows, BlockK, Depth, 8>;

template<int Rows, int BlockK, int Depth>
using Operands = decode_nn_cooperative::Operands<Rows, BlockK, Depth, 8>;

template<int Rows, int BlockK, int Depth, int PendingStages>
CK_TILE_DEVICE void ready(int wave)
{
    decode_nn_cooperative::ready<Rows, BlockK, Depth, PendingStages, 8>(wave);
}

template<int Rows, int BlockK, int Depth, int Pending>
CK_TILE_DEVICE void tail_ready(int wave, int pending)
{
    decode_nn_cooperative::tail_ready<Rows, BlockK, Depth, Pending, 8>(wave, pending);
}

template<int Rows, int BlockK, int Depth, int Slot>
CK_TILE_DEVICE void prefetch(Srd a_srd, uint64_t a_pair, Srd b_srd,
                            uint32_t b_offset, int wave, int ldb, int k)
{
    decode_nn_cooperative::prefetch<Rows, BlockK, Depth, Slot, true, false, 8>(
        a_srd, a_pair, b_srd, b_offset, wave, ldb, k);
}

template<int Rows, int BlockK, int Depth, int Slot>
CK_TILE_DEVICE void read(Operands<Rows, BlockK, Depth>& operand, uint32_t lane, int wave)
{
    decode_nn_cooperative::read<Rows, BlockK, Depth, Slot, 8>(operand, lane, wave);
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void calculate(const Operands<Rows, BlockK, Depth>& operand,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth>::MFragments]
               [Geometry<Rows, BlockK, Depth>::NFragments])
{
    decode_nn_cooperative::calculate<Rows, BlockK, Depth, 8>(operand, c);
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void store(const Params& p,
    F32x4 (&c)[Geometry<Rows, BlockK, Depth>::MFragments]
               [Geometry<Rows, BlockK, Depth>::NFragments], uint32_t lane, int wave)
{
    decode_nn_cooperative::store<Rows, BlockK, Depth, 8>(p, c, lane, wave);
}

template<int Rows, int BlockK, int Depth>
CK_TILE_DEVICE void run(const Params& p)
{
    decode_nn_cooperative::run<Rows, BlockK, Depth, true, false, 8>(p);
}
} // namespace decode_nn_cooperative_wide
} // namespace ck_tile
