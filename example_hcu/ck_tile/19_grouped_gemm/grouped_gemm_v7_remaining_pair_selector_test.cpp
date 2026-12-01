// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

int main()
{
    using namespace ck_tile;
    int checks = 0;
    auto check = [&](bool cond, const char* msg) {
        ++checks;
        if(!cond)
        {
            std::cerr << "REMAINING_PAIR_SELECTOR_FAIL: " << msg << '\n';
            std::exit(1);
        }
    };

    auto make_problem = [](int g, std::int64_t m, std::int64_t n, std::int64_t k) {
        GroupedGemmProblem p{};
        p.arch        = GroupedGemmArch::gfx936;
        p.data_type   = GroupedGemmDataType::bf16;
        p.layout      = GroupedGemmLayout::nn;
        p.group_count = g;
        p.m           = GroupedGemmDimensionSummary::Common(m);
        p.n           = GroupedGemmDimensionSummary::Common(n);
        p.k           = GroupedGemmDimensionSummary::Common(k);
        return p;
    };

    GroupedGemmSelectorPolicy def{};
    check(def.enable_bf16_v7_nn_packed_tail, "packed_tail defaults true");
    check(def.enable_bf16_v7_nn_wave_aligned, "wave_aligned defaults true");
    def.enable_bf16_v7_nn = true;

    const auto id93   = make_problem(4, 2048, 4096, 1024);
    const auto id97   = make_problem(4, 2048, 2048, 768);
    const auto id1125 = make_problem(8, 8192, 4096, 7168);
    const auto id1126 = make_problem(8, 16384, 4096, 7168);
    const auto id1130 = make_problem(12, 16384, 4096, 7168);

    // Default routes enable 7070/7072 on qualified shapes and preserve neighbor 7040/7041 shapes.
    check(select_grouped_gemm_candidate(id97, def).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_packed_tail,
          "default ID 97 -> 7070");
    check(select_grouped_gemm_candidate(id1126, def).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_wave_aligned,
          "default ID 1126 -> 7072");
    check(select_grouped_gemm_candidate(id93, def).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle,
          "default ID 93 stays 7040");
    check(select_grouped_gemm_candidate(id1125, def).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "default ID 1125 stays 7041");
    check(select_grouped_gemm_candidate(id1130, def).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "default ID 1130 stays 7041");

    // Clean rollbacks & legacy pin precedence.
    {
        auto off                          = def;
        off.enable_bf16_v7_nn_packed_tail = false;
        check(select_grouped_gemm_candidate(id97, off).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle,
              "packed_tail=false rolls back ID 97 to 7040");
    }
    {
        auto off                           = def;
        off.enable_bf16_v7_nn_wave_aligned = false;
        check(select_grouped_gemm_candidate(id1126, off).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
              "wave_aligned=false rolls back ID 1126 to 7041");
    }
    {
        auto pinned                     = def;
        pinned.enable_bf16_v7_nn_m01_8  = false;
        check(select_grouped_gemm_candidate(id97, pinned).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn,
              "legacy m01_8=false pin preserves 5000 on ID 97");
    }

    // 7070 packed+tail contract & boundaries.
    GroupedGemmSelectorPolicy pt = def;
    pt.enable_bf16_v7_nn_packed_tail = true;
    check(select_grouped_gemm_candidate(id97, pt).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_packed_tail,
          "ID 97 hits 7070");
    for(int m : {512, 640, 1792, 2048})
    {
        check(select_grouped_gemm_candidate(make_problem(3, m, 2048, 768), pt).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_packed_tail,
              "M multiple of 128 >= 512 hits 7070");
    }
    check(select_grouped_gemm_candidate(make_problem(4, 2049, 2048, 768), pt).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle,
          "unaligned M=2049 falls back to 7040");
    check(select_grouped_gemm_candidate(make_problem(4, 256, 2048, 768), pt).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn,
          "M=256 decode stays on 5000");
    check(select_grouped_gemm_candidate(make_problem(8, 2048, 256, 512), pt).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "narrow N=256 excluded from 7070");
    check(select_grouped_gemm_candidate(make_problem(8, 2048, 2048, 2048), pt).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle,
          "K=2048 > 1024 excluded from 7070");
    {
        auto p                     = id97;
        p.group_lengths_are_ragged = true;
        check(select_grouped_gemm_candidate(p, pt).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn,
              "ragged falls back");
    }
    {
        auto p   = id97;
        p.m.kind = GroupedGemmDimensionKind::device_lengths_with_capacity;
        check(select_grouped_gemm_candidate(p, pt).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn,
              "device M falls back");
    }
    {
        auto p                  = id97;
        p.may_have_empty_groups = true;
        check(select_grouped_gemm_candidate(p, pt).instance_id !=
                  GroupedGemmInstanceId::v7_bf16_nn_packed_tail,
              "empty groups excluded");
    }

    // 7072 wave-aligned contract & boundaries.
    GroupedGemmSelectorPolicy wa = def;
    wa.enable_bf16_v7_nn_wave_aligned = true;
    check(select_grouped_gemm_candidate(id1126, wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_wave_aligned,
          "ID 1126 hits 7072");
    check(select_grouped_gemm_candidate(id1130, wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "ID 1130 (G=12) stays on 7041");
    check(select_grouped_gemm_candidate(make_problem(2, 13824, 4096, 7168), wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_wave_aligned,
          "M=13824 hits 7072");
    check(select_grouped_gemm_candidate(make_problem(2, 15360, 4096, 7168), wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "exact wave multiple M=15360 falls back to 7041");
    check(select_grouped_gemm_candidate(make_problem(1, 16384, 4096, 7168), wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
          "G=1 falls back to 7041");
    check(select_grouped_gemm_candidate(make_problem(8, 16384, 4096, 8192), wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_wasp_k64,
          "K=8192 defaults to 7050 rather than 7072");
    {
        auto wa_no_wasp             = wa;
        wa_no_wasp.bf16_v7_nn_wasp_k64 = 0;
        check(select_grouped_gemm_candidate(make_problem(8, 16384, 4096, 8192), wa_no_wasp).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
              "K=8192 without WASP falls back to 7041");
    }
    check(select_grouped_gemm_candidate(make_problem(8, 16384, 4096, 4096), wa).instance_id ==
              GroupedGemmInstanceId::v7_bf16_nn_swizzle,
          "K=4096 A-SLC stays 7040");

    std::cout << "SELECTOR_V7_REMAINING_PAIR_PASS checks=" << checks << '\n';
    return 0;
}
