// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"

namespace ck_tile::bf16_wait_grid {
using Id = GroupedGemmInstanceId;
inline constexpr auto GridBefore = static_cast<Id>(6183);
inline constexpr auto GridAfter = static_cast<Id>(6184);
inline constexpr auto ScanBefore = static_cast<Id>(6185);
inline constexpr auto ScanAfter = static_cast<Id>(6186);
inline constexpr auto DirectBefore = static_cast<Id>(6187);
inline constexpr auto DirectAfter = static_cast<Id>(6188);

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
           p.group_count <= kGroupedGemmV7ScalarScanMaxGroups &&
           p.m.extent == 64 && (p.n.extent == 4096 || p.n.extent == 6144) && p.k.extent == 2048;
}
} // namespace ck_tile::bf16_wait_grid
