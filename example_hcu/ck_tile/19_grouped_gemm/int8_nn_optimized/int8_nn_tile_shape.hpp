// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

namespace ck_tile {

// Compile-time block/warp/instruction tile geometry, mirroring ck_tile::TileGemmShape.
template <int BM_,
          int BN_,
          int BK_,
          int WM_,
          int WN_,
          int WarpM_ = 16,
          int WarpN_ = 16,
          int WarpK_ = 32>
struct Int8NNTileShape
{
    static constexpr int kM       = BM_;
    static constexpr int kN       = BN_;
    static constexpr int kK       = BK_;
    static constexpr int kWM      = WM_;
    static constexpr int kWN      = WN_;
    static constexpr int kWarpM   = WarpM_;
    static constexpr int kWarpN   = WarpN_;
    static constexpr int kWarpK   = WarpK_;
    static constexpr int NumWarps = kWM * kWN;
    static constexpr int Threads  = NumWarps * 64;
    static constexpr int RM       = kM / (kWM * kWarpM);
    static constexpr int RN       = kN / (kWN * kWarpN);
};

} // namespace ck_tile
