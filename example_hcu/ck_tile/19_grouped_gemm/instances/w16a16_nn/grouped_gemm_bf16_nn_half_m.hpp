// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

namespace ck_tile::bf16_half_m {
using Id = GroupedGemmInstanceId;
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
           p.k.kind == GroupedGemmDimensionKind::common &&
           p.group_count == 64 && p.m.extent == 64 && p.n.extent == 2048 && p.k.extent == 4096;
}
} // namespace ck_tile::bf16_half_m
