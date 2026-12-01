// SPDX-License-Identifier: MIT
#pragma once
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_decode_nn_cooperative_k64.hpp"

// Unified into decode_nn_cooperative_k64 with Waves = 8; forwarding aliases kept for compatibility.
namespace ck_tile { namespace decode_nn_cooperative_k64_wide {
template<int Rows, int BlockK, int Depth>
using Geometry = decode_nn_cooperative_k64::Geometry<Rows, BlockK, Depth, 8>;

template<int Rows>
CK_TILE_DEVICE void run(const decode_nn_mainline::Params& p)
{
    decode_nn_cooperative_k64::run<Rows, 8>(p);
}
} }
