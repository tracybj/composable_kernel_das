// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"

namespace ck_tile::bf16_grid {
using Id = GroupedGemmInstanceId;
inline constexpr auto DirectSmall = static_cast<Id>(6170);
inline constexpr auto Direct128 = static_cast<Id>(6171);
inline constexpr auto FixedEight = static_cast<Id>(6172);
inline constexpr auto Padded128 = static_cast<Id>(6173);
inline constexpr auto BatchEight = static_cast<Id>(6174);
inline constexpr auto BatchSixteen = static_cast<Id>(6175);
inline constexpr auto SingleRow = static_cast<Id>(6176);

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
    const bool long_k = n == 6144 && k == 7168;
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
