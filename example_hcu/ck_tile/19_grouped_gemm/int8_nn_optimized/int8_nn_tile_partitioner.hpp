// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/core.hpp"

namespace ck_tile {

// Maps workgroup (blockIdx.x, blockIdx.y) to (mi, ni) output tile indices with optional
// M-band (Band > 1) or N-band (Band < 0) spatial locality swizzling.
template <int BM, int BN, int Band = 1>
struct Int8NNTilePartitioner
{
    CK_TILE_DEVICE static void GetOutputTileIndex(int& mi, int& ni, int m, int n)
    {
        if constexpr (Band > 1)
        {
            const int mt     = (m + BM - 1) / BM;
            const int nt     = n / BN;
            const int linear = mi * nt + ni;
            const int band   = linear / (nt * Band);
            const int rem    = mt - band * Band;
            const int h      = rem < Band ? rem : Band;
            const int in     = linear - band * nt * Band;
            mi               = band * Band + in % h;
            ni               = in / h;
        }
        else if constexpr (Band < 0)
        {
            constexpr int NBand = -Band;
            const int mt        = (m + BM - 1) / BM;
            const int nt        = n / BN;
            const int linear    = mi * nt + ni;
            const int nband     = linear / (mt * NBand);
            const int rem_n     = nt - nband * NBand;
            const int w         = rem_n < NBand ? rem_n : NBand;
            const int in        = linear - nband * mt * NBand;
            ni                  = nband * NBand + in % w;
            mi                  = in / w;
        }
    }
};

} // namespace ck_tile
