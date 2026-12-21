// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"

// BF16 NN candidates with explicit instance IDs used by the dispatcher and tuning tables.
namespace ck_tile {
inline constexpr auto Bf16M16NWaveId        = static_cast<GroupedGemmInstanceId>(6130);
inline constexpr auto Bf16M16FixedGroupId   = static_cast<GroupedGemmInstanceId>(6131);
inline constexpr auto Bf16M16CompactAId     = static_cast<GroupedGemmInstanceId>(6132);
inline constexpr auto Bf16M16FixedBId       = static_cast<GroupedGemmInstanceId>(6133);
inline constexpr auto Bf16M16ShortKId       = static_cast<GroupedGemmInstanceId>(6134);
inline constexpr auto Bf16M16ShortCompactId = static_cast<GroupedGemmInstanceId>(6135);
inline constexpr auto Bf16M16PrimeBId       = static_cast<GroupedGemmInstanceId>(6136);
inline constexpr auto Bf16M16TripleAId      = static_cast<GroupedGemmInstanceId>(6137);
inline constexpr auto Bf16M16RotateAId      = static_cast<GroupedGemmInstanceId>(6138);
inline constexpr auto Bf16M16GroupAId       = static_cast<GroupedGemmInstanceId>(6139);
inline constexpr auto Bf16M16ResidentAId    = static_cast<GroupedGemmInstanceId>(6140);
inline constexpr auto Bf16M64EarlyAId       = static_cast<GroupedGemmInstanceId>(6141);
inline constexpr auto Bf16M64ColumnsId      = static_cast<GroupedGemmInstanceId>(6142);
inline constexpr GroupedGemmCandidateIdentity bf16_aux_candidates[] = {
    {Bf16M16NWaveId, "v7.nn_b.m16.nwaves", GroupedGemmCandidateFamily::v7},
    {Bf16M16FixedGroupId, "v7.nn_b.m16.fixed_group", GroupedGemmCandidateFamily::v7},
    {Bf16M16CompactAId, "v7.nn_b.m16.compact_a", GroupedGemmCandidateFamily::v7},
    {Bf16M16FixedBId, "v7.nn_b.m16.scan_fixed_b_stride", GroupedGemmCandidateFamily::v7},
    {Bf16M16ShortKId, "v7.nn_b.m16.nwaves_k16", GroupedGemmCandidateFamily::v7},
    {Bf16M16ShortCompactId, "v7.nn_b.m16.compact_k16", GroupedGemmCandidateFamily::v7},
    {Bf16M16PrimeBId, "v7.nn_b.m16.prime_b", GroupedGemmCandidateFamily::v7},
    {Bf16M16TripleAId, "v7.nn_b.m16.triple_a", GroupedGemmCandidateFamily::v7},
    {Bf16M16RotateAId, "v7.nn_b.m16.rotate_a", GroupedGemmCandidateFamily::v7},
    {Bf16M16GroupAId, "v7.nn_b.m16.group_a", GroupedGemmCandidateFamily::v7},
    {Bf16M16ResidentAId, "v7.nn_b.m16.resident_a", GroupedGemmCandidateFamily::v7},
    {Bf16M64EarlyAId, "v7.nn_b.m64.early_a", GroupedGemmCandidateFamily::v7},
    {Bf16M64ColumnsId, "v7.nn_b.m64.columns", GroupedGemmCandidateFamily::v7},
};

inline constexpr bool bf16_aux_id(GroupedGemmInstanceId id)
{
    return id >= Bf16M16NWaveId && id <= Bf16M64ColumnsId;
}
} // namespace ck_tile

namespace ck_tile::bf16_grid {
using Id                           = GroupedGemmInstanceId;
inline constexpr auto DirectSmall  = static_cast<Id>(6170);
inline constexpr auto Direct128    = static_cast<Id>(6171);
inline constexpr auto FixedEight   = static_cast<Id>(6172);
inline constexpr auto Padded128    = static_cast<Id>(6173);
inline constexpr auto BatchEight   = static_cast<Id>(6174);
inline constexpr auto BatchSixteen = static_cast<Id>(6175);
inline constexpr auto SingleRow    = static_cast<Id>(6176);

constexpr bool contains(Id id) { return id >= DirectSmall && id <= SingleRow; }

inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {DirectSmall, "v7.nn_b.grid.small.direct", GroupedGemmCandidateFamily::v7},
    {Direct128, "v7.nn_b.grid.m128.direct", GroupedGemmCandidateFamily::v7},
    {FixedEight, "v7.nn_b.grid.m128.const8", GroupedGemmCandidateFamily::v7},
    {Padded128, "v7.nn_b.grid.m128.pad", GroupedGemmCandidateFamily::v7},
    {BatchEight, "v7.nn_b.grid.small.chunk8", GroupedGemmCandidateFamily::v7},
    {BatchSixteen, "v7.nn_b.grid.small.chunk16", GroupedGemmCandidateFamily::v7},
    {SingleRow, "v7.nn_b.grid.single.k7168", GroupedGemmCandidateFamily::v7},
};

// Uniform groups only. The dispatcher separately checks the index ranges and layout.
inline bool supports(Id id, const GroupedGemmProblem& p)
{
    const auto g = p.group_count;
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    const bool small_grid = g <= kGroupedGemmV7ScalarScanMaxGroups;
    const bool long_k     = n == 6144 && k == 7168;
    if(id == DirectSmall)
        return (small_grid && m <= 64 &&
                ((n == 5120 && k == 2304) || (n == 4096 && k == 4096) ||
                 (n == 4608 && k == 5120 && m == 2))) ||
               (long_k && m < 64 && (small_grid || m == 2));
    if(id == Direct128)
        return m == 128 && small_grid &&
               ((n == 6144 && k == 2048 && g >= 2) || (n == 3072 && k == 4096));
    if(id == FixedEight)
        return m == 128 && n == 1024 && k == 2048 && !small_grid;
    if(id == Padded128)
        return m == 128 && n == 3072 && k == 4096 && small_grid;
    if(id == BatchEight)
        return m == 2 && n == 4608 && k == 5120 && g > 8;
    if(id == BatchSixteen)
        return m == 2 && long_k && g > 16;
    if(id == SingleRow)
        return m == 1 && long_k && small_grid;
    return false;
}
} // namespace ck_tile::bf16_grid

namespace ck_tile::bf16_tiles {
using Id                         = GroupedGemmInstanceId;
inline constexpr auto FixedSmall = static_cast<Id>(6151);
inline constexpr auto Steady64   = static_cast<Id>(6152);
inline constexpr auto Direct     = static_cast<Id>(6153);
inline constexpr auto Fixed16    = static_cast<Id>(6154);
inline constexpr auto EightWaves = static_cast<Id>(6155);
inline constexpr auto Steady128  = static_cast<Id>(6156);
inline constexpr auto Split      = static_cast<Id>(6157);
inline constexpr auto Pad64      = static_cast<Id>(6158);
inline constexpr auto Pad128     = static_cast<Id>(6159);
inline constexpr auto Scan64     = static_cast<Id>(6169);

constexpr Id control(Id id) { return static_cast<Id>(static_cast<unsigned>(id) + 9); }
constexpr bool contains(Id id) { return id >= FixedSmall && id <= Scan64; }
constexpr bool is_control(Id id) { return id >= control(FixedSmall) && id < Scan64; }
constexpr Id implementation(Id id)
{
    if(id == Scan64)
        return Steady64;
    return is_control(id) ? static_cast<Id>(static_cast<unsigned>(id) - 9) : id;
}

inline constexpr auto v7                                   = GroupedGemmCandidateFamily::v7;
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
        return (m == 1 || m == 2 || m == 4 || m == 8 || m == 16) && (n == 3072 || n == 4096) &&
               k == 1536;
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
               ((n == 3072 && (k == 3072 || k == 4096)) || (n == 2048 && k == 4096) ||
                (n == 4096 && k == 1536));
    if(which == Steady128)
        return m == 128 && n == 3072 && k == 3072;
    if(which == Split)
        return m == 32 && n == 2048 && k == 512;
    if(which == Pad64 || which == Pad128)
        return m == (which == Pad64 ? 64 : 128) && n == 1024 && k == 2048 && p.group_count == 8;
    return false;
}
} // namespace ck_tile::bf16_tiles

// Experimental, explicit-only routes. Each pair has identical input scheduling,
// tile geometry and group mapping. The second ID keeps conventional writeback.
namespace ck_tile::bf16_packed {
using Id                                                   = GroupedGemmInstanceId;
inline constexpr auto Steady                               = static_cast<Id>(6145);
inline constexpr auto Coop                                 = static_cast<Id>(6146);
inline constexpr auto Tail                                 = static_cast<Id>(6147);
inline constexpr auto SteadyControl                        = static_cast<Id>(6148);
inline constexpr auto CoopControl                          = static_cast<Id>(6149);
inline constexpr auto TailControl                          = static_cast<Id>(6150);
inline constexpr auto v7                                   = GroupedGemmCandidateFamily::v7;
inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {Steady, "v7.nn_b.steady.k32.packed", v7},
    {Coop, "decode.nn.coop.k32.slcab.packed", v7},
    {Tail, "v7.nn_b.tail128.k16.packed", v7},
    {SteadyControl, "v7.nn_b.steady.k32.standard", v7},
    {CoopControl, "decode.nn.coop.k32.slcab.standard", v7},
    {TailControl, "v7.nn_b.tail128.k16.standard", v7},
};
constexpr bool contains(Id i) { return i >= Steady && i <= TailControl; }

// Keep matching and launching in sync. Tiles per group and loop bounds that
// are constants in the donor implementation must agree with the descriptors.
enum class Route
{
    None,
    M16K1024,
    M32K512,
    M32K1024,
    M32K1536,
    M32K2048,
    M64K512,
    M64K768,
    M64K1536N24,
    M64K1536N32,
    M64K2048N8,
    M64K2048N12,
    M64K3072,
    C1K512,
    C1K768,
    C1K1024,
    C1K1536,
    C1K2048,
    C1Long,
    C2K512,
    C2K768,
    C2K1536,
    C2K2048,
    C2Long,
    C4K512,
    C4K768,
    C4Narrow,
    Single2,
    Single16,
    SingleDynamic,
    Double4,
    DoubleDynamic
};

inline Route route(Id id, const GroupedGemmProblem& p)
{
    using R      = Route;
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    if(id == Steady || id == SteadyControl)
    {
        if(m == 16 && n == 4096 && k == 1024)
            return R::M16K1024;
        if(m == 32)
        {
            if(n == 2048 && k == 512)
                return R::M32K512;
            if(n == 4096 && k == 1024)
                return R::M32K1024;
            if(n == 4096 && k == 1536)
                return R::M32K1536;
            if(n == 4096 && k == 2048)
                return R::M32K2048;
        }
        if(m == 64)
        {
            if(n == 2048 && k == 512)
                return R::M64K512;
            if(n == 2048 && k == 768)
                return R::M64K768;
            if(n == 3072 && k == 1536)
                return R::M64K1536N24;
            if(n == 4096 && k == 1536)
                return R::M64K1536N32;
            if(n == 1024 && k == 2048)
                return R::M64K2048N8;
            if(n == 1536 && k == 2048)
                return R::M64K2048N12;
            if(n == 3072 && k == 3072)
                return R::M64K3072;
        }
    }
    if(id == Coop || id == CoopControl)
    {
        if(m > 0 && m <= 16)
        {
            if(n == 2048 && k == 512)
                return R::C1K512;
            if(n == 2048 && k == 768)
                return R::C1K768;
            if(n == 4096 && k == 1024)
                return R::C1K1024;
            if(n == 4096 && k == 1536)
                return R::C1K1536;
            if((n == 1536 || n == 4096) && k == 2048)
                return R::C1K2048;
            if(n == 3072 && k == 4096)
                return R::C1Long;
        }
        if(m == 32)
        {
            if(n == 2048 && k == 512)
                return R::C2K512;
            if(n == 2048 && k == 768)
                return R::C2K768;
            if(n == 4096 && k == 1536)
                return R::C2K1536;
            if(n == 1536 && k == 2048)
                return R::C2K2048;
            if(n == 3072 && k == 4096)
                return R::C2Long;
        }
        if(m == 64)
        {
            if(n == 2048 && k == 512)
                return R::C4K512;
            if(n == 2048 && k == 768)
                return R::C4K768;
            if(n == 256 && k == 512)
                return R::C4Narrow;
        }
    }
    if(id == Tail || id == TailControl)
    {
        if(m == 128 && n == 256 && k == 512)
            return R::Single2;
        if(m == 128 && n == 2048 && k == 512)
            return R::Single16;
        if(m == 128 && n == 4096 && k == 1024)
            return R::SingleDynamic;
        if(m == 256 && n == 256 && k == 512)
            return R::Double4;
        if(m == 256 && (n == 1024 || n == 1536) && k == 2048)
            return R::DoubleDynamic;
    }
    return R::None;
}
} // namespace ck_tile::bf16_packed

namespace ck_tile::bf16_wait_grid {
using Id                           = GroupedGemmInstanceId;
inline constexpr auto GridBefore   = static_cast<Id>(6183);
inline constexpr auto GridAfter    = static_cast<Id>(6184);
inline constexpr auto ScanBefore   = static_cast<Id>(6185);
inline constexpr auto ScanAfter    = static_cast<Id>(6186);
inline constexpr auto DirectBefore = static_cast<Id>(6187);
inline constexpr auto DirectAfter  = static_cast<Id>(6188);

constexpr bool contains(Id id) { return id >= GridBefore && id <= DirectAfter; }

inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {GridBefore, "v7.nn_b.wait.grid.before", GroupedGemmCandidateFamily::v7},
    {GridAfter, "v7.nn_b.wait.grid.after", GroupedGemmCandidateFamily::v7},
    {ScanBefore, "v7.nn_b.wait.scan.before", GroupedGemmCandidateFamily::v7},
    {ScanAfter, "v7.nn_b.wait.scan.after", GroupedGemmCandidateFamily::v7},
    {DirectBefore, "v7.nn_b.wait.direct.before", GroupedGemmCandidateFamily::v7},
    {DirectAfter, "v7.nn_b.wait.direct.after", GroupedGemmCandidateFamily::v7},
};

inline bool supports(Id id, const GroupedGemmProblem& p)
{
    return contains(id) && p.group_count >= 1 &&
           p.group_count <= kGroupedGemmV7ScalarScanMaxGroups && p.m.extent == 64 &&
           (p.n.extent == 4096 || p.n.extent == 6144) && p.k.extent == 2048;
}
} // namespace ck_tile::bf16_wait_grid

namespace ck_tile::bf16_half_m {
using Id                     = GroupedGemmInstanceId;
inline constexpr auto Packed = static_cast<Id>(6190);
inline constexpr auto Direct = static_cast<Id>(6191);
constexpr bool contains(Id id) { return id == Packed || id == Direct; }

inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {Packed, "v7.nn_b.half_m.packed", GroupedGemmCandidateFamily::v7},
    {Direct, "v7.nn_b.half_m.direct", GroupedGemmCandidateFamily::v7},
};

// The historical kernels hard-code 16 column tiles, 128 K steps and two output waves.
// Expose them only as explicit candidates for this common, non-empty dense problem.
inline bool supports(Id id, const GroupedGemmProblem& p)
{
    return contains(id) && !p.group_lengths_are_ragged && !p.may_have_empty_groups &&
           p.m.kind == GroupedGemmDimensionKind::common &&
           p.n.kind == GroupedGemmDimensionKind::common &&
           p.k.kind == GroupedGemmDimensionKind::common && p.group_count == 64 &&
           p.m.extent == 64 && p.n.extent == 2048 && p.k.extent == 4096;
}
} // namespace ck_tile::bf16_half_m

namespace ck_tile::bf16_resident {
using Id                           = GroupedGemmInstanceId;
inline constexpr auto TrimNoSlc    = static_cast<Id>(6177);
inline constexpr auto Rotate       = static_cast<Id>(6178);
inline constexpr auto Stream       = static_cast<Id>(6179);
inline constexpr auto StreamTrim   = static_cast<Id>(6180);
inline constexpr auto FullResident = static_cast<Id>(6181);
inline constexpr auto TrimSlc      = static_cast<Id>(6182);

constexpr bool contains(Id id) { return id >= TrimNoSlc && id <= TrimSlc; }

inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {TrimNoSlc, "v7.nn_b.resident.trim.noslc", GroupedGemmCandidateFamily::v7},
    {Rotate, "v7.nn_b.resident.trim.rotate", GroupedGemmCandidateFamily::v7},
    {Stream, "v7.nn_b.resident.stream", GroupedGemmCandidateFamily::v7},
    {StreamTrim, "v7.nn_b.resident.stream.trim", GroupedGemmCandidateFamily::v7},
    {FullResident, "v7.nn_b.resident.full", GroupedGemmCandidateFamily::v7},
    {TrimSlc, "v7.nn_b.resident.trim.slc", GroupedGemmCandidateFamily::v7},
};

// The common dispatcher also checks layout, group uniformity and address ranges.
inline bool supports(Id id, const GroupedGemmProblem& p)
{
    const auto m = p.m.extent, n = p.n.extent, k = p.k.extent;
    const bool rotate = m == 1 && n == 4608 && k == 5120;
    const bool wide   = n == 4096 && ((m == 1 && k == 7168) || ((m == 1 || m == 2) && k == 8192));
    return contains(id) && (rotate || (id != Rotate && wide));
}
} // namespace ck_tile::bf16_resident

namespace ck_tile::bf16_split_write {
using Id                                                   = GroupedGemmInstanceId;
inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {static_cast<Id>(6196), "v7.nn_b.split.all_direct", GroupedGemmCandidateFamily::v7},
};

constexpr bool contains(Id id) { return id == candidates[0].id; }

inline bool supports(Id id, const GroupedGemmProblem& p)
{
    return contains(id) && !p.group_lengths_are_ragged && !p.may_have_empty_groups &&
           p.m.kind == GroupedGemmDimensionKind::common &&
           p.n.kind == GroupedGemmDimensionKind::common &&
           p.k.kind == GroupedGemmDimensionKind::common && p.group_count == 32 &&
           p.m.extent == 128 && p.n.extent == 1024 && p.k.extent == 2048;
}
} // namespace ck_tile::bf16_split_write
