// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

// Additional candidates for explicit selection in the BF16 NN experiment.
namespace ck_tile {
inline constexpr auto Bf16M16NWaveId = static_cast<GroupedGemmInstanceId>(6130);
inline constexpr auto Bf16M16FixedGroupId = static_cast<GroupedGemmInstanceId>(6131);
inline constexpr auto Bf16M16CompactAId = static_cast<GroupedGemmInstanceId>(6132);
inline constexpr auto Bf16M16FixedBId = static_cast<GroupedGemmInstanceId>(6133);
inline constexpr auto Bf16M16ShortKId = static_cast<GroupedGemmInstanceId>(6134);
inline constexpr auto Bf16M16ShortCompactId = static_cast<GroupedGemmInstanceId>(6135);
inline constexpr auto Bf16M16PrimeBId = static_cast<GroupedGemmInstanceId>(6136);
inline constexpr auto Bf16M16TripleAId = static_cast<GroupedGemmInstanceId>(6137);
inline constexpr auto Bf16M16RotateAId = static_cast<GroupedGemmInstanceId>(6138);
inline constexpr auto Bf16M16GroupAId = static_cast<GroupedGemmInstanceId>(6139);
inline constexpr auto Bf16M16ResidentAId = static_cast<GroupedGemmInstanceId>(6140);
inline constexpr auto Bf16M64EarlyAId = static_cast<GroupedGemmInstanceId>(6141);
inline constexpr auto Bf16M64ColumnsId = static_cast<GroupedGemmInstanceId>(6142);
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
