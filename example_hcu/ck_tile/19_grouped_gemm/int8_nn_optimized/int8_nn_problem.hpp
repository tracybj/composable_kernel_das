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


// Compile-time configuration options for Int8NNWavePrivateLsuPipeline.
struct DefaultWavePrivateOptions
{
    static constexpr bool SwapOperands   = false;
    static constexpr bool HalfReduction  = false;
    static constexpr int  BReadMode      = 0;
    static constexpr bool PairStages     = false;
    static constexpr int  DppMode        = 0;
    static constexpr int  PrefetchMode   = 0;
    static constexpr int  LayoutMode     = 0;
    static constexpr bool PhasedWait     = false;
    static constexpr bool ScaledPairLoad = false;
    static constexpr bool VectorLoadA    = false;
    static constexpr bool PairK          = false;
    static constexpr int  EpilogueMode   = 0;
    static constexpr bool PreloadScale   = true;
};

struct ScaledPairDecodeOptions : DefaultWavePrivateOptions
{
    static constexpr bool ScaledPairLoad = true;
};

template <bool VectorA_ = true, bool PairK_ = false, int EpilogueMode_ = 0>
struct VectorADecodeOptions : DefaultWavePrivateOptions
{
    static constexpr bool VectorLoadA  = VectorA_;
    static constexpr bool PairK        = PairK_;
    static constexpr int  EpilogueMode = EpilogueMode_;
};

template <int BReadMode_,
          bool PairStages_  = false,
          int DppMode_      = 0,
          int PrefetchMode_ = 0,
          int LayoutMode_   = 0,
          bool PhasedWait_  = false>
struct WavePrivateSwapOptions : DefaultWavePrivateOptions
{
    static constexpr bool SwapOperands  = true;
    static constexpr bool HalfReduction = true;
    static constexpr int  BReadMode     = BReadMode_;
    static constexpr bool PairStages    = PairStages_;
    static constexpr int  DppMode       = DppMode_;
    static constexpr int  PrefetchMode  = PrefetchMode_;
    static constexpr int  LayoutMode    = LayoutMode_;
    static constexpr bool PhasedWait    = PhasedWait_;
};

struct WavePrivateSwapPhasedReduce32Options : DefaultWavePrivateOptions
{
    static constexpr bool SwapOperands  = true;
    static constexpr bool HalfReduction = false;
    static constexpr int  BReadMode     = 2;
    static constexpr bool PairStages    = true;
    static constexpr int  DppMode       = 2;
    static constexpr int  PrefetchMode  = 2;
    static constexpr int  LayoutMode    = 0;
    static constexpr bool PhasedWait    = true;
};

struct HalfReductionDirectOptions : DefaultWavePrivateOptions
{
    static constexpr bool HalfReduction = true;
    static constexpr int  LayoutMode    = 3;
};

} // namespace ck_tile
