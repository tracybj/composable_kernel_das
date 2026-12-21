// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

namespace ck_tile::bf16_split_write {
using Id = GroupedGemmInstanceId;
inline constexpr GroupedGemmCandidateIdentity candidates[] = {
    {static_cast<Id>(6196), "v7.nn_b.split.all_direct", GroupedGemmCandidateFamily::v7},
};

constexpr bool contains(Id id)
{
    return id == candidates[0].id;
}

inline bool supports(Id id, const GroupedGemmProblem& p)
{
    return contains(id) && !p.group_lengths_are_ragged && !p.may_have_empty_groups &&
           p.m.kind == GroupedGemmDimensionKind::common &&
           p.n.kind == GroupedGemmDimensionKind::common &&
           p.k.kind == GroupedGemmDimensionKind::common &&
           p.group_count == 32 && p.m.extent == 128 && p.n.extent == 1024 && p.k.extent == 2048;
}
} // namespace ck_tile::bf16_split_write
