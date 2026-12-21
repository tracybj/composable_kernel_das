// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

namespace ck_tile::bf16_tiles {
using Id = GroupedGemmInstanceId;
inline constexpr auto FixedSmall = static_cast<Id>(6151);
inline constexpr auto Steady64 = static_cast<Id>(6152);
inline constexpr auto Direct = static_cast<Id>(6153);
inline constexpr auto Fixed16 = static_cast<Id>(6154);
inline constexpr auto EightWaves = static_cast<Id>(6155);
inline constexpr auto Steady128 = static_cast<Id>(6156);
inline constexpr auto Split = static_cast<Id>(6157);
inline constexpr auto Pad64 = static_cast<Id>(6158);
inline constexpr auto Pad128 = static_cast<Id>(6159);
inline constexpr auto Scan64 = static_cast<Id>(6169);

constexpr Id control(Id id) { return static_cast<Id>(static_cast<unsigned>(id) + 9); }
constexpr bool contains(Id id) { return id >= FixedSmall && id <= Scan64; }
constexpr bool is_control(Id id) { return id >= control(FixedSmall) && id < Scan64; }
constexpr Id implementation(Id id)
{
    if(id == Scan64)
        return Steady64;
    return is_control(id) ? static_cast<Id>(static_cast<unsigned>(id) - 9) : id;
}

inline constexpr auto v7 = GroupedGemmCandidateFamily::v7;
inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {FixedSmall, "v7.nn_b.tiles.coop.fixed_m.k1536.slcb", v7},
    {Steady64, "v7.nn_b.tiles.m64.steady.fixed_k", v7},
    {Direct, "v7.nn_b.tiles.coop.direct.adaptive", v7},
    {Fixed16, "v7.nn_b.tiles.coop.m16.k2048.no_slcb", v7},
    {EightWaves, "v7.nn_b.tiles.coop.m32.k2048.w8", v7},
    {Steady128, "v7.nn_b.tiles.m128.steady.k3072", v7},
    {Split, "v7.nn_b.tiles.n64.splitk.k512", v7},
    {Pad64, "v7.nn_b.tiles.m64.pgr4.pad", v7},
    {Pad128, "v7.nn_b.tiles.m128.pgr4.pad", v7},
    {control(FixedSmall), "v7.nn_b.tiles.coop.fixed_m.k1536.slcb.control.no_slcb", v7},
    {control(Steady64), "v7.nn_b.tiles.m64.steady.fixed_k.control.dynamic_k", v7},
    {control(Direct), "v7.nn_b.tiles.coop.direct.adaptive.control.four_stages", v7},
    {control(Fixed16), "v7.nn_b.tiles.coop.m16.k2048.no_slcb.control.with_slcb", v7},
    {control(EightWaves), "v7.nn_b.tiles.coop.m32.k2048.w8.control.four_waves", v7},
    {control(Steady128), "v7.nn_b.tiles.m128.steady.k3072.control.dynamic_k", v7},
    {control(Split), "v7.nn_b.tiles.n64.splitk.k512.control.dynamic_k", v7},
    {control(Pad64), "v7.nn_b.tiles.m64.pgr4.pad.control.exact_grid", v7},
    {control(Pad128), "v7.nn_b.tiles.m128.pgr4.pad.control.exact_grid", v7},
    {Scan64, "v7.nn_b.tiles.m64.steady.fixed_k.control.scan", v7},
};

inline bool supports(Id id, const GroupedGemmProblem& p)
{
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    const auto which = implementation(id);
    if(which == FixedSmall)
        return (m == 1 || m == 2 || m == 4 || m == 8 || m == 16) &&
               (n == 3072 || n == 4096) && k == 1536;
    if(which == Fixed16)
        return m == 16 && (n == 1024 || n == 1536 || n == 4096 || n == 6144) && k == 2048;
    if(which == EightWaves)
        return m == 32 && (n == 1536 || n == 4096) && k == 2048;
    if(which == Direct)
        return (m == 1 || m == 2 || m == 4) &&
               (((n == 256 || n == 2048) && k == 512) || (n == 3072 && k == 4096) ||
                (n == 4096 && (k == 1024 || k == 1536 || k == 2048 || k == 6144)));
    if(which == Steady64)
        return (id != Scan64 || p.group_count <= 16) && m > 0 && m <= 32 &&
               ((n == 3072 && (k == 3072 || k == 4096)) ||
                (n == 2048 && k == 4096) || (n == 4096 && k == 1536));
    if(which == Steady128)
        return m == 128 && n == 3072 && k == 3072;
    if(which == Split)
        return m == 32 && n == 2048 && k == 512;
    if(which == Pad64 || which == Pad128)
        return m == (which == Pad64 ? 64 : 128) && n == 1024 && k == 2048 && p.group_count == 8;
    return false;
}
} // namespace ck_tile::bf16_tiles
