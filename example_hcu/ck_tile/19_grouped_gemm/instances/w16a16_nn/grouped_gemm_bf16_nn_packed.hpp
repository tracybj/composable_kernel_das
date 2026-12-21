// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

// Experimental, explicit-only routes. Each pair has identical input scheduling,
// tile geometry and group mapping. The second ID keeps conventional writeback.
namespace ck_tile::bf16_packed {
using Id = GroupedGemmInstanceId;
inline constexpr auto Steady = static_cast<Id>(6145);
inline constexpr auto Coop   = static_cast<Id>(6146);
inline constexpr auto Tail   = static_cast<Id>(6147);
inline constexpr auto SteadyControl = static_cast<Id>(6148);
inline constexpr auto CoopControl   = static_cast<Id>(6149);
inline constexpr auto TailControl   = static_cast<Id>(6150);
inline constexpr auto v7 = GroupedGemmCandidateFamily::v7;
inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {Steady,        "v7.nn_b.steady.k32.packed", v7},
    {Coop,          "decode.nn.coop.k32.slcab.packed", v7},
    {Tail,          "v7.nn_b.tail128.k16.packed", v7},
    {SteadyControl, "v7.nn_b.steady.k32.standard", v7},
    {CoopControl,   "decode.nn.coop.k32.slcab.standard", v7},
    {TailControl,   "v7.nn_b.tail128.k16.standard", v7},
};
constexpr bool contains(Id i) { return i >= Steady && i <= TailControl; }

// Keep matching and launching in sync. Tiles per group and loop bounds that
// are constants in the donor implementation must agree with the descriptors.
enum class Route
{
    None, M16K1024, M32K512, M32K1024, M32K1536, M32K2048,
    M64K512, M64K768, M64K1536N24, M64K1536N32, M64K2048N8, M64K2048N12,
    M64K3072, C1K512, C1K768, C1K1024, C1K1536, C1K2048, C1Long,
    C2K512, C2K768, C2K1536, C2K2048, C2Long, C4K512, C4K768, C4Narrow,
    Single2, Single16, SingleDynamic, Double4, DoubleDynamic
};

inline Route route(Id id, const GroupedGemmProblem& p)
{
    using R = Route;
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    if(id == Steady || id == SteadyControl)
    {
        if(m == 16 && n == 4096 && k == 1024) return R::M16K1024;
        if(m == 32)
        {
            if(n == 2048 && k == 512)  return R::M32K512;
            if(n == 4096 && k == 1024) return R::M32K1024;
            if(n == 4096 && k == 1536) return R::M32K1536;
            if(n == 4096 && k == 2048) return R::M32K2048;
        }
        if(m == 64)
        {
            if(n == 2048 && k == 512)  return R::M64K512;
            if(n == 2048 && k == 768)  return R::M64K768;
            if(n == 3072 && k == 1536) return R::M64K1536N24;
            if(n == 4096 && k == 1536) return R::M64K1536N32;
            if(n == 1024 && k == 2048) return R::M64K2048N8;
            if(n == 1536 && k == 2048) return R::M64K2048N12;
            if(n == 3072 && k == 3072) return R::M64K3072;
        }
    }
    if(id == Coop || id == CoopControl)
    {
        if(m > 0 && m <= 16)
        {
            if(n == 2048 && k == 512)  return R::C1K512;
            if(n == 2048 && k == 768)  return R::C1K768;
            if(n == 4096 && k == 1024) return R::C1K1024;
            if(n == 4096 && k == 1536) return R::C1K1536;
            if((n == 1536 || n == 4096) && k == 2048) return R::C1K2048;
            if(n == 3072 && k == 4096) return R::C1Long;
        }
        if(m == 32)
        {
            if(n == 2048 && k == 512)  return R::C2K512;
            if(n == 2048 && k == 768)  return R::C2K768;
            if(n == 4096 && k == 1536) return R::C2K1536;
            if(n == 1536 && k == 2048) return R::C2K2048;
            if(n == 3072 && k == 4096) return R::C2Long;
        }
        if(m == 64)
        {
            if(n == 2048 && k == 512) return R::C4K512;
            if(n == 2048 && k == 768) return R::C4K768;
            if(n == 256  && k == 512) return R::C4Narrow;
        }
    }
    if(id == Tail || id == TailControl)
    {
        if(m == 128 && n == 256 && k == 512)   return R::Single2;
        if(m == 128 && n == 2048 && k == 512)  return R::Single16;
        if(m == 128 && n == 4096 && k == 1024) return R::SingleDynamic;
        if(m == 256 && n == 256 && k == 512)   return R::Double4;
        if(m == 256 && (n == 1024 || n == 1536) && k == 2048) return R::DoubleDynamic;
    }
    return R::None;
}
} // namespace ck_tile::bf16_packed
