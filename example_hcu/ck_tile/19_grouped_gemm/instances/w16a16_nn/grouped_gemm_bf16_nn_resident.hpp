// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

namespace ck_tile::bf16_resident {
using Id = GroupedGemmInstanceId;
inline constexpr auto TrimNoSlc = static_cast<Id>(6177);
inline constexpr auto Rotate = static_cast<Id>(6178);
inline constexpr auto Stream = static_cast<Id>(6179);
inline constexpr auto StreamTrim = static_cast<Id>(6180);
inline constexpr auto FullResident = static_cast<Id>(6181);
inline constexpr auto TrimSlc = static_cast<Id>(6182);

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
    const bool wide = n == 4096 && ((m == 1 && k == 7168) || ((m == 1 || m == 2) && k == 8192));
    return contains(id) && (rotate || (id != Rotate && wide));
}
} // namespace ck_tile::bf16_resident
