// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include <cstdlib>

namespace bf16_nn_tuning {

enum class Schedule
{
    original,
    single_m_packed,
    single_m_direct,
    last_n_split_k,
    half_m_packed,
    half_m_direct,
    serpentine_packed,
    single_row_batches,
    serpentine_four_stage
};

struct Entry
{
    unsigned provider;
    int groups, m, n, k;
    Schedule schedule;
};

// Offline qualification on the gfx936 release benchmark. Keys describe common logical
// dimensions. The selected provider, public instance ID and workspace contract are preserved.
inline Schedule lookup(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId provider)
{
    using Dim = ck_tile::GroupedGemmDimensionKind;
    static constexpr Entry entries[] = {
#include "grouped_gemm_bf16_nn_tuned_entries.inc"
    };
    if(p.arch != ck_tile::GroupedGemmArch::gfx936 || p.layout != ck_tile::GroupedGemmLayout::nn ||
       p.data_type != ck_tile::GroupedGemmDataType::bf16 || p.m.kind != Dim::common ||
       p.n.kind != Dim::common || p.k.kind != Dim::common || p.group_lengths_are_ragged ||
       p.may_have_empty_groups)
        return Schedule::original;
    for(const auto& entry : entries)
    {
        if(static_cast<unsigned>(provider) == entry.provider &&
           p.group_count == entry.groups && p.m.extent == entry.m &&
           p.n.extent == entry.n && p.k.extent == entry.k)
        {
            const char* disable = std::getenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_TUNED_SCHEDULES");
            if(disable && disable[0] == '1')
                return Schedule::original;
            const char* previous = std::getenv("CK_TILE_GROUPED_GEMM_BF16_NN_USE_PREVIOUS_SCHEDULE");
            if(previous && previous[0] == '1')
            {
                if(entry.schedule == Schedule::single_m_direct)
                    return Schedule::single_m_packed;
                if(entry.schedule == Schedule::half_m_direct)
                    return Schedule::half_m_packed;
                if(entry.schedule == Schedule::serpentine_four_stage)
                    return Schedule::serpentine_packed;
            }
            return entry.schedule;
        }
    }
    return Schedule::original;
}

} // namespace bf16_nn_tuning
