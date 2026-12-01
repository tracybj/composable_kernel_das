// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include <cstdint>
#include <iostream>
#include <cstdlib>

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

int main()
{
    using namespace ck_tile;
    int checks = 0;
    auto check = [&](bool cond, const char* msg) {
        ++checks;
        if(!cond)
        {
            std::cerr << "WASP_SELECTOR_FAIL: " << msg << '\n';
            std::exit(1);
        }
    };

    GroupedGemmProblem base{};
    base.arch        = GroupedGemmArch::gfx936;
    base.data_type   = GroupedGemmDataType::bf16;
    base.layout      = GroupedGemmLayout::nn;
    base.group_count = 64;
    base.m           = GroupedGemmDimensionSummary::Common(2048);
    base.n           = GroupedGemmDimensionSummary::Common(4096);
    base.k           = GroupedGemmDimensionSummary::Common(8192);

    // Default policy enables WASP mode 1 and routes K=8192 M>=512 unpinned to 7050; 0 rolls back to 7041.
    GroupedGemmSelectorPolicy def{};
    check(def.bf16_v7_nn_wasp_k64 == 1, "wasp_k64 defaults to 1");
    check(def.bf16_v7_nn_wasp_cache == 0, "wasp_cache defaults to 0");
    def.enable_bf16_v7_nn = true;
    check(select_grouped_gemm_candidate(base, def).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_wasp_k64,
          "default routes ID 1178 to 7050");

    GroupedGemmSelectorPolicy off = def;
    off.bf16_v7_nn_wasp_k64       = 0;
    check(select_grouped_gemm_candidate(base, off).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "wasp_k64=0 rolls back ID 1178 to 7041");

    // Legacy pin retains precedence over default mode 1.
    {
        auto pinned                     = def;
        pinned.enable_bf16_v7_nn_a_noslc = true;
        check(select_grouped_gemm_candidate(base, pinned).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
              "legacy a_noslc pin preserves 5006 over mode 1");
    }

    // Mode 1: qualified K >= 8192, M >= 512, K % 64 == 0 -> 7050 (default A-NoSLC) / 7051 (A-SLC).
    GroupedGemmSelectorPolicy q = def;
    q.bf16_v7_nn_wasp_k64       = 1;
    check(select_grouped_gemm_candidate(base, q).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_wasp_k64,
          "mode 1 ID 1178 -> 7050");
    {
        auto q_slc                  = q;
        q_slc.bf16_v7_nn_wasp_cache = 1;
        check(select_grouped_gemm_candidate(base, q_slc).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_wasp_k64_slc,
              "mode 1 SLC -> 7051");
    }
    {
        auto p     = base;
        p.k.extent = 7168;
        check(select_grouped_gemm_candidate(p, q).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
              "mode 1 skips K=7168");
    }

    // Mode 2: pilot domain M >= 256, K >= 128, K % 64 == 0.
    GroupedGemmSelectorPolicy pilot = def;
    pilot.bf16_v7_nn_wasp_k64       = 2;
    for(int m : {256, 300, 513, 2048})
    {
        for(int k : {128, 192, 256, 320, 8192})
        {
            auto p     = base;
            p.m.extent = m;
            p.k.extent = k;
            check(select_grouped_gemm_candidate(p, pilot).instance_id ==
                      GroupedGemmInstanceId::v7_bf16_nn_wasp_k64,
                  "mode 2 accepts pilot M/K");
        }
    }

    // Explicit cache_walk retains precedence over wasp_k64.
    {
        auto q_walk                      = q;
        q_walk.bf16_v7_nn_cache_walk     = 8;
        q_walk.enable_bf16_v7_nn_a_noslc = true;
        check(select_grouped_gemm_candidate(base, q_walk).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
              "explicit cache_walk beats wasp_k64");
    }

    // Contract fallbacks match non-WASP baseline when violated.
    auto fallback = [&](GroupedGemmProblem p, const char* why) {
        check(select_grouped_gemm_candidate(p, pilot).instance_id ==
                  select_grouped_gemm_candidate(p, off).instance_id,
              why);
    };
    {
        auto p     = base;
        p.m.extent = 255;
        fallback(p, "M < 256");
    }
    {
        auto p     = base;
        p.k.extent = 64;
        fallback(p, "K < 128");
    }
    {
        auto p     = base;
        p.k.extent = 192 + 16;
        fallback(p, "K % 64 != 0");
    }
    {
        auto p   = base;
        p.m.kind = GroupedGemmDimensionKind::device_lengths_with_capacity;
        fallback(p, "device M");
    }
    {
        auto p                     = base;
        p.group_lengths_are_ragged = true;
        fallback(p, "ragged");
    }
    {
        auto p                  = base;
        p.may_have_empty_groups = true;
        fallback(p, "empty");
    }
    for(int n : {1232, 4095})
    {
        auto p     = base;
        p.n.extent = n;
        fallback(p, "N tail");
    }
    for(auto arch : {GroupedGemmArch::gfx938, GroupedGemmArch::gfx946})
    {
        auto p = base;
        p.arch = arch;
        fallback(p, "arch");
    }
    {
        auto p   = base;
        p.layout = GroupedGemmLayout::tn;
        fallback(p, "layout");
    }
    {
        auto p      = base;
        p.data_type = GroupedGemmDataType::fp16;
        fallback(p, "dtype");
    }
    {
        auto p        = base;
        p.group_count = 1025;
        fallback(p, "G bound");
    }
    for(char dim : {'m', 'n', 'k'})
    {
        auto p = base;
        (dim == 'm' ? p.m.extent : dim == 'n' ? p.n.extent : p.k.extent) = std::int64_t{1} << 32;
        fallback(p, "overflow");
    }

    std::cout << "SELECTOR_V7_WASP_PASS checks=" << checks << '\n';
    return 0;
}
