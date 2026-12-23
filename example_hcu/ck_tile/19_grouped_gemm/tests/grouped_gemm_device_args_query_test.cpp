// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

ck_tile_hcu_grouped_gemm_problem_v1 make_problem(int data_type,
                                                  int layout,
                                                  int groups,
                                                  std::int64_t m,
                                                  std::int64_t n,
                                                  std::int64_t k)
{
    ck_tile_hcu_grouped_gemm_problem_v1 problem{};
    problem.struct_size = sizeof(problem);
    problem.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    problem.data_type   = data_type;
    problem.layout      = layout;
    problem.group_count = groups;
    problem.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
    problem.m = {layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1
                     ? CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1
                     : CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1,
                 0,
                 m};
    problem.n = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, n};
    problem.k = {layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1
                     ? CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1
                     : CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1,
                 0,
                 k};
    return problem;
}

ck_tile_hcu_grouped_gemm_problem_v1 make_fixed_m_problem(int data_type,
                                                          int layout,
                                                          int groups,
                                                          std::int64_t m,
                                                          std::int64_t n,
                                                          std::int64_t k)
{
    auto problem          = make_problem(data_type, layout, groups, m, n, k);
    problem.problem_flags = 0;
    problem.m = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, m};
    return problem;
}

ck_tile_hcu_grouped_gemm_problem_v1 make_homogeneous_tn_problem(int groups,
                                                                 std::int64_t m,
                                                                 std::int64_t n,
                                                                 std::int64_t k_per_group)
{
    auto problem = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1,
                                groups,
                                m,
                                n,
                                groups * k_per_group);
    problem.problem_flags = 0;
    return problem;
}

ck_tile_hcu_grouped_gemm_selection_v1 make_selection()
{
    ck_tile_hcu_grouped_gemm_selection_v1 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    return selection;
}

bool expect_selection(ck_tile_hcu_grouped_gemm_problem_v1 problem,
                      std::uint32_t expected,
                      const char* name)
{
    auto selection = make_selection();
    const int status = ck_tile_hcu_grouped_gemm_select_device_args_v1(
        &problem, &selection);
    if(status != 0 || selection.instance_id != expected || selection.instance_name[0] == '\0')
    {
        std::cerr << "QUERY_CASE name=" << name << " status=" << status
                  << " expected=" << expected << " actual=" << selection.instance_id
                  << " result=FAIL\n";
        return false;
    }
    std::cout << "QUERY_CASE name=" << name << " instance=" << selection.instance_name
              << " result=PASS\n";
    return true;
}

bool check_probe(const ck_tile_hcu_grouped_gemm_problem_v1& p, std::uint32_t id, bool supported)
{
    ck_tile_hcu_grouped_gemm_candidate_probe_v1 probe{};
    probe.struct_size = sizeof(probe);
    probe.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    return ck_tile_hcu_grouped_gemm_probe_instance_v1(&p, id, &probe) == 0 &&
           (probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1) == supported;
}

} // namespace

int main()
{
    struct CandidateExpected
    {
        std::uint32_t id;
        std::int32_t family;
        std::uint32_t architecture_mask;
        std::uint32_t data_type_mask;
        std::uint32_t layout_mask;
        std::uint32_t contract_flags = 0;
    };
    constexpr std::uint32_t both_arch =
        CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1 |
        CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1;
    constexpr std::uint32_t all_arch =
        both_arch | CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX946_V1;
    constexpr std::uint32_t both_dtype =
        CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1 |
        CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1;
    constexpr std::uint32_t all_layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1 |
                                         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1 |
                                         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1;
    constexpr std::array<CandidateExpected, 29> expected{{
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_FP16_NT_SMALL_M_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_SMALL_M_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_SMALL_M_INPUTS_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_FP16_NT_PREFILL_WASP_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_WASP_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_PREFILL_WASP_INPUTS_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_FP16_NT_PREFILL_UNIFORM256_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_PREFILL_UNIFORM_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_PREFILL_WASP_INPUTS_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_TN_FP32_TRANSPOSED_ACCUMULATE_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1,
         all_arch,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_FP32_TRANSPOSED_ACCUMULATE_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_TN_FP32_TRANSPOSED_ACCUMULATE_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1,
         all_arch,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_FP32_TRANSPOSED_ACCUMULATE_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_SELECTED_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         both_dtype,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1 |
             CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BF16_NN_FIXED_SRD_LDS8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BF16_NN_FAST_VMEM3_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BLAS_TRANSPOSED_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1,
         both_arch,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_C_TRANSPOSED_VIEW_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_LOGICAL_K_TAIL_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1,
         both_arch,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_C_TRANSPOSED_VIEW_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_256_M_ONLY_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         both_dtype,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_DSREADM_BACKWARD_M_ONLY_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         both_dtype,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1 |
             CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_DEFAULT_BACKWARD_M_ONLY_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         both_dtype,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX938_MLS_LARGE_256_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX938_MLS_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1,
         both_dtype,
         all_layout},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX938_MLS_SMALL_128_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX938_MLS_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1,
         both_dtype,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_M_ONLY_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         all_arch,
         both_dtype,
         all_layout},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_FULL_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         all_arch,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         all_layout},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_NONPADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         all_arch,
         both_dtype,
         all_layout},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_FULL_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         all_arch,
         both_dtype,
         all_layout},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_M01_4_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1 |
             CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V6_M32_NONPADDING_MLE8_FAMILY_B_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V8_BF16_TN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1},
        {6143,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {6191,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {6196,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_UNIFORM_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
    }};
    std::set<std::string> names;
    bool passed = true;
    for(const auto& item : expected)
    {
        ck_tile_hcu_grouped_gemm_candidate_info_v1 info{};
        info.struct_size = sizeof(info);
        info.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
        const int status = ck_tile_hcu_grouped_gemm_query_instance_v1(item.id, &info);
        const char* direct_name = ck_tile_hcu_grouped_gemm_instance_name_v1(item.id);
        if(status != 0 || info.instance_id != item.id || info.family != item.family ||
           info.architecture_mask != item.architecture_mask ||
           info.data_type_mask != item.data_type_mask || info.layout_mask != item.layout_mask ||
           info.contract_flags != item.contract_flags ||
           info.canonical_name[0] == '\0' || direct_name == nullptr ||
           std::strcmp(info.canonical_name, direct_name) != 0)
        {
            std::cerr << "REGISTRY_CASE id=" << item.id << " status=" << status
                      << " result=FAIL\n";
            passed = false;
        }
        names.insert(info.canonical_name);
    }
    passed = passed && names.size() == expected.size() &&
             ck_tile_hcu_grouped_gemm_instance_name_v1(999999) == nullptr;

    const auto target = ck_tile::get_hcu_target_enum();
    if(target == ck_tile::hcu_target_enum::gfx936)
    {
        auto selected = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                     CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                     1,
                                     2048,
                                     2048,
                                     2048);
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_RDC_BUILD)
        passed &= expect_selection(selected, 2000, "gfx936_default_rdc_fallback");
#else
        passed &= expect_selection(selected, 1000, "gfx936_default");
#endif
        selected.policy_disable_flags =
            CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BW_FAMILY_V1;
        passed &= expect_selection(selected, 2000, "gfx936_v3_rollback");

        auto p1_family_a = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                        CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                        392,
                                        392 * 33,
                                        1232,
                                        1536);
#if !defined(CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX936_DISABLE)
        passed &= expect_selection(p1_family_a, 4010, "gfx936_p1_family_a_default");
#else
        passed &= expect_selection(p1_family_a, 4003, "gfx936_p1_family_a_rollback");
#endif

        auto p1_family_b = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                        CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                        392,
                                        392 * 8,
                                        3072,
                                        1232);
#if !defined(CK_TILE_GROUPED_GEMM_P1_FAMILY_B_V6_M32_MLE8_GFX936_DISABLE)
        passed &= expect_selection(p1_family_b, 4104, "gfx936_p1_family_b_default");
#else
        passed &= expect_selection(p1_family_b, 4002, "gfx936_p1_family_b_rollback");
#endif

        auto p2_fixed = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                             CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                             8,
                                             1919,
                                             4096,
                                             7168);
#if !defined(CK_TILE_GROUPED_GEMM_P2_BF16_G8_V4_64_M01_4_GFX936_DISABLE)
        passed &= expect_selection(p2_fixed, 4011, "gfx936_p2_fixed_m_default");
#else
        passed &= expect_selection(p2_fixed, 4002, "gfx936_p2_fixed_m_rollback");
#endif

        auto p2_fc2_nn = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                              CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                              8,
                                              2052,
                                              2048,
                                              7168);
#if !defined(CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX936_FC2_NN_FAST_VMEM3_DISABLE)
        passed &= expect_selection(p2_fc2_nn, 1002, "gfx936_p2_fc2_nn_fast_vmem3_default");
#else
        passed &= expect_selection(p2_fc2_nn, 1000, "gfx936_p2_fc2_nn_rollback");
#endif

        auto p3_homogeneous = make_homogeneous_tn_problem(3, 1024, 4096, 4096);
#if !defined(CK_TILE_GROUPED_GEMM_P3_FP16_TN_M1024_K4096_ROUTE_DISABLE)
        passed &= expect_selection(p3_homogeneous, 2001, "gfx936_p3_homogeneous_default");
#else
        passed &= expect_selection(p3_homogeneous, 4000, "gfx936_p3_homogeneous_rollback");
#endif
        auto p3_ragged = p3_homogeneous;
        p3_ragged.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
        passed &= expect_selection(p3_ragged, 4000, "gfx936_p3_ragged_rejected");
        auto p3_empty = p3_homogeneous;
        p3_empty.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
        passed &= expect_selection(p3_empty, 4000, "gfx936_p3_empty_rejected");
#if defined(CK_TILE_TEST_BF16_NN_DECODE_PROVIDERS)
        auto bf16_nn = [&](std::uint32_t g, std::uint64_t m, std::uint64_t n, std::uint64_t k) {
            return make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                        CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                        g,
                                        m,
                                        n,
                                        k);
        };
        passed &= expect_selection(bf16_nn(32, 32, 1024, 2048), 6117, "coop_m32");
        passed &= expect_selection(bf16_nn(32, 31, 1024, 2048), 6113, "coop_m31_fallback");
        passed &= expect_selection(bf16_nn(32, 128, 1024, 2048), 6116, "split_last_wave");
        passed &= expect_selection(bf16_nn(32, 127, 1024, 2048), 5019, "split_last_wave_fallback");
        passed &= expect_selection(bf16_nn(32, 256, 1536, 2048), 5016, "decode_tail256");
        passed &= expect_selection(bf16_nn(64, 64, 256, 512), 6110, "decode_splitk4");
#endif
    }
    else if(target == ck_tile::hcu_target_enum::gfx938)
    {
        auto selected = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                     CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                     1,
                                     512,
                                     512,
                                     512);
        passed &= expect_selection(selected, 3001, "gfx938_default");
        auto large = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                  CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                  4,
                                  8192,
                                  2048,
                                  2048);
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_RDC_BUILD)
        passed &= expect_selection(large, 4000, "gfx938_large_rdc_fallback");
#else
        passed &= expect_selection(large, 3000, "gfx938_large");
#endif
        selected.policy_disable_flags =
            CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX938_MLS_V1;
        passed &= expect_selection(selected, 4000, "gfx938_v4_rollback");

        auto p1_family_a = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                        CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                        392,
                                        392 * 33,
                                        1232,
                                        1536);
#if !defined(CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX938_DISABLE)
        passed &= expect_selection(p1_family_a, 4009, "gfx938_p1_family_a_default");
#else
        passed &= expect_selection(p1_family_a, 4003, "gfx938_p1_family_a_rollback");
#endif

        auto p2_fc2_nn = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                              CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                              8,
                                              2052,
                                              2048,
                                              7168);
        passed &= expect_selection(p2_fc2_nn, 3000, "gfx938_p2_gfx936_fc2_nn_isolated");

        auto p3_homogeneous = make_homogeneous_tn_problem(16, 1024, 4096, 4096);
#if !defined(CK_TILE_GROUPED_GEMM_P3_FP16_TN_M1024_K4096_ROUTE_DISABLE)
        passed &= expect_selection(p3_homogeneous, 3000, "gfx938_p3_homogeneous_default");
#else
        passed &= expect_selection(p3_homogeneous, 4000, "gfx938_p3_homogeneous_rollback");
#endif
        auto p3_ragged = p3_homogeneous;
        p3_ragged.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
        passed &= expect_selection(p3_ragged, 4000, "gfx938_p3_ragged_rejected");
        auto p3_empty = p3_homogeneous;
        p3_empty.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
        passed &= expect_selection(p3_empty, 4000, "gfx938_p3_empty_rejected");
    }
    else if(target == ck_tile::hcu_target_enum::gfx946)
    {
        auto aligned = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                    1,
                                    64,
                                    128,
                                    128);
        passed &= expect_selection(aligned, 4002, "gfx946_generic_aligned_n");
        auto padded = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                   CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                   1,
                                   65,
                                   129,
                                   129);
        passed &= expect_selection(padded, 4003, "gfx946_generic_padding");
    }
    else
    {
        std::cerr << "QUERY_CASE result=FAIL reason=unsupported_test_arch\n";
        return 1;
    }

    auto invalid = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                1,
                                64,
                                128,
                                128);
    invalid.n.kind =
        CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1;
    auto invalid_selection = make_selection();
    passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(
                  &invalid, &invalid_selection) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;

    invalid = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                           CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                           1,
                           64,
                           128,
                           128);
    invalid.abi_version = 99;
    passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(
                  &invalid, &invalid_selection) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1;

    invalid = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                           CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                           1,
                           64,
                           128,
                           128);
    invalid.struct_size = sizeof(invalid) - 1;
    passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(
                  &invalid, &invalid_selection) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1;

    auto accumulate = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                   CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1,
                                   4, 2048, 4096, 65536);
    accumulate.problem_flags |= CK_TILE_HCU_GROUPED_GEMM_PROBLEM_FP32_TRANSPOSED_ACCUMULATE_V1;
    passed &= expect_selection(
        accumulate,
        CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_TN_FP32_TRANSPOSED_ACCUMULATE_V1,
        "fp32_transposed_accumulate");
    accumulate.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1;
    passed &= expect_selection(
        accumulate,
        CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_TN_FP32_TRANSPOSED_ACCUMULATE_V1,
        "fp16_fp32_transposed_accumulate");
    accumulate.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INVALID_V1;
    passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(
                  &accumulate, &invalid_selection) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    accumulate.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
    accumulate.n.extent = 4095;
    passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(
                  &accumulate, &invalid_selection) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;

    auto run_problem = make_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                    1,
                                    target == ck_tile::hcu_target_enum::gfx936 ? 2048 : 512,
                                    target == ck_tile::hcu_target_enum::gfx936 ? 2048 : 512,
                                    target == ck_tile::hcu_target_enum::gfx936 ? 2048 : 512);
    ck_tile_hcu_grouped_gemm_launch_v1 launch{};
    launch.struct_size = sizeof(launch);
    launch.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    passed &= ck_tile_hcu_grouped_gemm_run_device_args_v1(
                  &run_problem, &launch, nullptr) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
    launch.device_args = reinterpret_cast<const void*>(1);
    launch.expected_instance_id = 999999;
    passed &= ck_tile_hcu_grouped_gemm_run_device_args_v1(
                  &run_problem, &launch, nullptr) ==
              CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1;

    // Tuning enumeration & probing checks across v1, v2 (INT8 NN), and ext_v2 (INT8 NT).
    bool tuning_passed = true;
    {
        std::size_t v1_count = 0;
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v1(nullptr, 0, &v1_count) == 0 && v1_count > 0;
        std::vector<std::uint32_t> v1_ids(v1_count);
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v1(v1_ids.data(), v1_ids.size(), &v1_count) == 0;
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v1(v1_ids.data(), 1, nullptr) ==
                  CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v1(nullptr, 1, &v1_count) ==
                  CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;

        auto v1_prob = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1,
                                            1, 64, 128, 128);
        ck_tile_hcu_grouped_gemm_candidate_probe_v1 v1_probe{};
        v1_probe.struct_size = sizeof(v1_probe);
        v1_probe.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v1(
                      &v1_prob, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_NONPADDING_V1, &v1_probe) == 0 &&
                  v1_probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1 &&
                  v1_probe.canonical_name[0] != '\0';
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v1(
                      &v1_prob, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_V1, &v1_probe) == 0 &&
                  v1_probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v1(
                      &v1_prob, 999999u, &v1_probe) == 0 &&
                  v1_probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }

    if(target == ck_tile::hcu_target_enum::gfx936)
    {
#if defined(CK_TILE_TEST_W16A16_NT_PROVIDERS)
        const auto check_fp16_nt = [&](int g, int m, int n, int k, std::uint32_t id) {
            auto p = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                          CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1, g, m, n, k);
            tuning_passed &= check_probe(p, id, false);
            p.problem_flags = m <= 256
                ? CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1
                : CK_TILE_HCU_GROUPED_GEMM_PROBLEM_PREFILL_WASP_INPUTS_COMPATIBLE_V1;
            tuning_passed &= expect_selection(p, id, "gfx936_fp16_nt");
            tuning_passed &= check_probe(p, id, true);
            p.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
            tuning_passed &= check_probe(p, id, false);
        };
        check_fp16_nt(2, 128, 256, 512, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_FP16_NT_SMALL_M_V1);
        check_fp16_nt(8, 2048, 2048, 512,
                      CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_FP16_NT_PREFILL_WASP_V1);
        check_fp16_nt(64, 2048, 256, 512,
                      CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_FP16_NT_PREFILL_UNIFORM256_V1);
#endif
        const auto check_nn_v7 = check_probe;
        // Builds may omit the gfx936 provider. Use the existing V7 provider's
        // availability to set expectations for the compiled FP16 V7 routes.
        auto fp16 = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 256, 256, 128);
        auto bf16       = fp16;
        bf16.data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
        const bool v7_built = check_nn_v7(bf16, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_V1, true);
        const auto check_bf16_shape = [&](std::uint32_t id, int groups, int m, int n, int k) {
            auto p = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                          CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, groups, m, n, k);
            tuning_passed &= check_nn_v7(p, id, v7_built);
            p.m.extent = m + 1;
            tuning_passed &= check_nn_v7(p, id, false);
            p.m.extent = m;
            p.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1;
            tuning_passed &= check_nn_v7(p, id, false);
        };
        check_bf16_shape(6191, 64, 64, 2048, 4096);
        check_bf16_shape(6196, 32, 128, 1024, 2048);
        for(const auto id : {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_UNIFORM_V1,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_PACKED_TAIL_V1,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_SMALL_M_K32_V1,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_SWIZZLE_NOSLC_V1,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_TAIL256_V1,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_LONG_K64_V1})
        {
            tuning_passed &= check_nn_v7(fp16, id, v7_built);
            tuning_passed &= check_nn_v7(bf16, id, false);
            auto ragged = fp16;
            ragged.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
            tuning_passed &= check_nn_v7(ragged, id, false);
            ragged.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
            tuning_passed &= check_nn_v7(ragged, id, false);
            auto nt = fp16;
            nt.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
            tuning_passed &= check_nn_v7(nt, id, false);
        }
        const auto check_decode_bounds = [&](std::uint32_t id, int m, int n, int k) {
            auto p = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                          CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, m, n, k);
            tuning_passed &= check_nn_v7(p, id, v7_built);
            auto edge = p;
            edge.m.extent = m + 1;
            tuning_passed &= check_nn_v7(edge, id, false);
            edge = p;
            edge.n.extent = n + 8;
            tuning_passed &= check_nn_v7(edge, id, false);
            edge = p;
            edge.k.extent = k + 8;
            tuning_passed &= check_nn_v7(edge, id, false);
            edge = p;
            edge.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
            tuning_passed &= check_nn_v7(edge, id, false);
            edge = p;
            edge.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
            tuning_passed &= check_nn_v7(edge, id, false);
            edge = p;
            edge.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
            tuning_passed &= check_nn_v7(edge, id, false);
            edge.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
            tuning_passed &= check_nn_v7(edge, id, false);
        };
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_RECT_K16_W8_V1, 128, 256, 128);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_M64_K32_PGR4_V1, 64, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_M128_K32_PGR4_V1, 128, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_M64_K32_STEADY_V1, 64, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_M128_K32_STEADY_V1, 128, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_SMALL_M_K32_EXACT_V1, 64, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_SMALL_M_PACKED_EPI_V1, 64, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_COOP_K32_PACKED_V1, 64, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_M128_PACKED_TAIL_V1, 128, 128, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_SPLITK_N64_MMAC_V1, 64, 64, 256);
        check_decode_bounds(CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_COOP_DIRECT_V1, 4, 128, 256);
        const auto long_k = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_LONG_K64_V1;
        auto long_edge = fp16;
        long_edge.m.extent = 255;
        tuning_passed &= check_nn_v7(long_edge, long_k, false);
        long_edge = fp16;
        long_edge.k.extent = 144;
        tuning_passed &= check_nn_v7(long_edge, long_k, false);

        const auto coop_id = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP16_NN_COOP_K32_V1;
        auto coop = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 32, 1024, 2048);
        auto bf_coop = coop;
        bf_coop.data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
        const bool coop_built = check_nn_v7(bf_coop, 6113, true);
        tuning_passed &= check_nn_v7(coop, coop_id, coop_built);
        tuning_passed &= check_nn_v7(bf_coop, coop_id, false);
        auto coop_edge = coop;
        coop_edge.m.extent = 65;
        tuning_passed &= check_nn_v7(coop_edge, coop_id, false);
        coop_edge = coop;
        coop_edge.n.extent = 1032;
        tuning_passed &= check_nn_v7(coop_edge, coop_id, false);
        coop_edge = coop;
        coop_edge.k.extent = 272;
        tuning_passed &= check_nn_v7(coop_edge, coop_id, false);
        coop_edge = coop;
        coop_edge.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
        tuning_passed &= check_nn_v7(coop_edge, coop_id, false);
        coop_edge = coop;
        coop_edge.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
        tuning_passed &= check_nn_v7(coop_edge, coop_id, false);
        coop_edge.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
        tuning_passed &= check_nn_v7(coop_edge, coop_id, false);
        fp16.m.extent = 63;
        tuning_passed &= check_nn_v7(fp16, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_SMALL_M_K32_V1, v7_built);
        tuning_passed &= check_nn_v7(fp16, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_PACKED_TAIL_V1, false);
        const auto tail256 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_TAIL256_V1;
        auto tail = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1,
                                         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 8, 1, 1232, 1536);
        tuning_passed &= check_nn_v7(tail, tail256, v7_built);
        tail.n.extent = 1233;
        tuning_passed &= check_nn_v7(tail, tail256, false);
        tail.n.extent = 3072;
        tail.k.extent = 1232;
        tuning_passed &= check_nn_v7(tail, tail256, v7_built);
        tail.k.extent = 1240;
        tuning_passed &= check_nn_v7(tail, tail256, false);
        fp16.n.extent = 1232;
        tuning_passed &= check_nn_v7(fp16, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_FP16_NN_SMALL_M_K32_V1, false);

        std::size_t v2_count = 0;
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &v2_count) == 0 && v2_count > 0;
        std::vector<std::uint32_t> v2_ids(v2_count);
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v2(v2_ids.data(), v2_ids.size(), &v2_count) == 0;

        ck_tile_hcu_grouped_gemm_problem_v2 p2{};
        p2.struct_size  = sizeof(p2);
        p2.abi_version  = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
        p2.a_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
        p2.b_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
        p2.c_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
        p2.layout       = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
        p2.quant_mode   = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
        p2.group_count  = 4;
        p2.k_batch      = 1;
        p2.quant_flags  = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2 |
                         CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
        p2.m            = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, 32};
        p2.n            = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, 1024};
        p2.k            = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, 2048};
        p2.max_m        = 32;
        p2.max_stride_a = 2048;
        p2.max_stride_b = 1024;
        p2.max_stride_c = 1024;

        ck_tile_hcu_grouped_gemm_selection_v2 s2{};
        s2.struct_size = sizeof(s2);
        s2.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
        tuning_passed &= ck_tile_hcu_grouped_gemm_select_device_args_v2(&p2, &s2) == 0;

        ck_tile_hcu_grouped_gemm_candidate_probe_v2 pr2{};
        pr2.struct_size = sizeof(pr2);
        pr2.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&p2, s2.instance_id, &pr2) == 0 &&
                  pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(
                      &p2, CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2 + 109u, &pr2) == 0 &&
                  pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

        // W4A16 BF16 NN uses only original K-packed weights and per-channel scales.
        {
            auto w4 = p2;
            w4.a_data_type = w4.c_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
            w4.b_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT4_V2;
            w4.quant_mode = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_B_V2;
            w4.quant_flags = 0;
            w4.m.extent = w4.max_m = 16384;
            w4.k.extent = w4.max_stride_a = 1232;
            w4.n.extent = w4.max_stride_b = w4.max_stride_c = 1232;
            const auto id = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_K32_V2;
            const auto wide = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N256_V2;
            auto sel = s2;
            tuning_passed &= std::count(v2_ids.begin(), v2_ids.end(), id) == 1;
            tuning_passed &= ck_tile_hcu_grouped_gemm_select_device_args_v2(&w4, &sel) == 0 &&
                             sel.instance_id == wide;
            ck_tile_hcu_grouped_gemm_candidate_info_v2 meta{};
            meta.struct_size = sizeof(meta);
            meta.abi_version = w4.abi_version;
            tuning_passed &= ck_tile_hcu_grouped_gemm_query_instance_v2(id, &meta) == 0 &&
                             meta.b_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT4_V2 &&
                             meta.quant_mode_mask == CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_B_V2 &&
                             (meta.contract_flags & CK_TILE_HCU_GROUPED_GEMM_CONTRACT_INT4_NIBBLE_K_PACKED_V2);
            tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&w4, id, &pr2) == 0 &&
                             pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1 &&
                             pr2.contract_flags == meta.contract_flags;
            tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&p2, id, &pr2) == 0 &&
                             pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
            tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&w4, s2.instance_id, &pr2) == 0 &&
                             pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
            const auto id16 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N256_V2;
            const auto id32 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N256_V2;
            const auto narrow = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M128_N128_V2;
            const auto square = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M256_N256_V2;
            const auto half16 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N128_V2;
            const auto quarter16 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M16_N64_V2;
            const auto half32 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M32_N128_V2;
            const auto wide64 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N256_V2;
            const auto mid64 = CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A16_NN_BF16_M64_N128_V2;
            for(const auto candidate :
                {id16, id32, narrow, wide, square, half16, quarter16, half32, wide64, mid64})
            {
                tuning_passed &= std::count(v2_ids.begin(), v2_ids.end(), candidate) == 1;
                tuning_passed &= ck_tile_hcu_grouped_gemm_query_instance_v2(candidate, &meta) == 0 &&
                                 meta.instance_id == candidate && meta.workspace_bytes == 0 &&
                                 meta.a_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2 &&
                                 meta.c_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2 &&
                                 meta.layout_mask == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1 &&
                                 meta.b_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT4_V2 &&
                                 (meta.contract_flags & CK_TILE_HCU_GROUPED_GEMM_CONTRACT_INT4_NIBBLE_K_PACKED_V2);
            }
            auto decode = w4;
            decode.group_count = 64;
            decode.n.extent = decode.max_stride_b = decode.max_stride_c = 4096;
            auto supports = [&](uint32_t candidate) {
                return ck_tile_hcu_grouped_gemm_probe_instance_v2(&decode, candidate, &pr2) == 0 &&
                       pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
            };
            for(const auto m : {1, 16, 17, 32, 33})
            {
                decode.m.extent = decode.max_m = m;
                tuning_passed &= ck_tile_hcu_grouped_gemm_select_device_args_v2(&decode, &sel) == 0 &&
                                 sel.instance_id == (m <= 16 ? id16 : (m <= 32 ? id32 : id));
                tuning_passed &= supports(id) && supports(id16) == (m <= 16) &&
                                 supports(id32) == (m <= 32);
            }
            decode.m.extent = decode.max_m = 32;
            decode.n.extent = decode.max_stride_b = decode.max_stride_c = 256;
            for(const auto groups : {32, 33})
            {
                decode.group_count = groups;
                tuning_passed &= ck_tile_hcu_grouped_gemm_select_device_args_v2(&decode, &sel) == 0 &&
                                 sel.instance_id == (groups <= 32 ? id : id32) &&
                                 supports(id) && supports(id32) && !supports(id16);
            }
            auto check_split = [&](int groups, int m, int n, int k, uint32_t expected_split) {
                decode.group_count = groups;
                decode.m.extent = decode.max_m = m;
                decode.n.extent = decode.max_stride_b = decode.max_stride_c = n;
                decode.k.extent = decode.max_stride_a = k;
                const bool halves = n % 128 == 0 && k % 256 == 0;
                return ck_tile_hcu_grouped_gemm_select_device_args_v2(&decode, &sel) == 0 &&
                       sel.instance_id == expected_split && supports(id) &&
                       supports(half16) == (halves && m <= 16) &&
                       supports(half32) == (halves && m <= 32) &&
                       supports(quarter16) == (m <= 16 && n % 64 == 0 && k % 512 == 0);
            };
            tuning_passed &= check_split(32, 16, 256, 256, half16);
            tuning_passed &= check_split(32, 17, 256, 768, half32);
            tuning_passed &= check_split(33, 16, 256, 2048, quarter16);
            tuning_passed &= check_split(16, 16, 192, 1024, id16);
            tuning_passed &= check_split(16, 16, 128, 512, id16);
            tuning_passed &= check_split(17, 16, 256, 1232, id16);
            tuning_passed &= check_split(96, 32, 256, 1024, half32);
            tuning_passed &= check_split(192, 16, 2048, 2048, id16);
            tuning_passed &= check_split(64, 16, 1024, 2048, quarter16);
            auto check_tile = [&](int groups, int m, int n, int k, uint32_t expected_tile_id) {
                decode.group_count = groups;
                decode.m.extent = decode.max_m = m;
                decode.n.extent = decode.max_stride_b = decode.max_stride_c = n;
                decode.k.extent = decode.max_stride_a = k;
                const bool full = m % 128 == 0 && n % 128 == 0 && k % 64 == 0;
                return ck_tile_hcu_grouped_gemm_select_device_args_v2(&decode, &sel) == 0 &&
                       sel.instance_id == expected_tile_id && supports(id) && !supports(id16) &&
                       !supports(id32) && supports(narrow) == full &&
                       supports(wide) == (m % 128 == 0 && k >= 64) &&
                       supports(mid64) == (m % 64 == 0 && k >= 64) &&
                       supports(wide64) == (m % 64 == 0 && k >= 64) &&
                       supports(square) == (full && m % 256 == 0 && n % 256 == 0);
            };
            tuning_passed &= check_tile(16, 128, 512, 64, id);
            tuning_passed &= check_tile(17, 128, 512, 64, narrow);
            tuning_passed &= check_tile(40, 128, 512, 128, narrow);
            tuning_passed &= check_tile(41, 128, 512, 128, wide);
            tuning_passed &= check_tile(32, 256, 512, 2048, wide);
            tuning_passed &= check_tile(64, 256, 512, 2048, wide);
            tuning_passed &= check_tile(65, 256, 512, 2048, wide);
            tuning_passed &= check_tile(32, 2048, 256, 512, wide);
            tuning_passed &= check_tile(32, 2048, 384, 512, narrow);
            tuning_passed &= check_tile(32, 2049, 256, 512, id);
            tuning_passed &= check_tile(32, 2048, 1232, 512, wide);
            tuning_passed &= check_tile(32, 2048, 256, 1232, wide);
            tuning_passed &= check_tile(128, 64, 1536, 1232, mid64);
            tuning_passed &= check_tile(16, 64, 1536, 1024, mid64);
            tuning_passed &= check_tile(16, 64, 1536, 48, id);
            tuning_passed &= check_tile(16, 65, 1536, 1024, id);
            tuning_passed &= check_tile(32, 64, 1024, 2048, mid64);
            tuning_passed &= check_tile(64, 64, 4096, 1024, mid64);
            tuning_passed &= check_tile(16, 256, 1536, 2048, wide);
            tuning_passed &= check_tile(4, 2048, 1536, 2048, wide);
            tuning_passed &= check_tile(16, 64, 2048, 4096, mid64);
            tuning_passed &= check_tile(128, 256, 512, 2048, wide);
            tuning_passed &= check_tile(129, 256, 512, 2048, square);
            tuning_passed &= check_tile(16, 128, 272, 48, id);
            tuning_passed &= check_tile(33, 128, 272, 80, wide);
            auto reject = [&](auto unsupported_problem) {
                return ck_tile_hcu_grouped_gemm_select_device_args_v2(&unsupported_problem, &sel) ==
                       CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
            };
            auto bad_w4 = w4;
            bad_w4.max_stride_b *= 2;
            tuning_passed &= reject(bad_w4);
            bad_w4 = w4;
            bad_w4.quant_flags = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_PACKED_B_AVAILABLE_V2;
            tuning_passed &= reject(bad_w4);
            bad_w4 = w4;
            bad_w4.c_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;
            tuning_passed &= reject(bad_w4);
            bad_w4.a_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;
            tuning_passed &= reject(bad_w4);
            tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&bad_w4, id, &pr2) == 0 &&
                             pr2.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
            bad_w4 = w4;
            bad_w4.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
            tuning_passed &= reject(bad_w4);
            bad_w4 = w4;
            bad_w4.k.extent = bad_w4.max_stride_a = 1233;
            tuning_passed &= reject(bad_w4);
            bad_w4 = w4;
            bad_w4.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
            tuning_passed &= reject(bad_w4);
        }

        std::size_t ext_count = 0;
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &ext_count) == 0 && ext_count > 0;
        std::vector<std::uint32_t> ext_ids(ext_count);
        tuning_passed &= ck_tile_hcu_grouped_gemm_list_candidates_v2(ext_ids.data(), ext_ids.size(), &ext_count) == 0;

        ck_tile_hcu_grouped_gemm_problem_v2 ep{};
        ep.struct_size  = sizeof(ep);
        ep.abi_version  = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
        ep.a_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
        ep.b_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
        ep.c_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
        ep.layout       = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
        ep.quant_mode   = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
        ep.group_count  = 4;
        ep.k_batch      = 1;
        ep.m            = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, 256};
        ep.n            = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, 1024};
        ep.k            = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, 2048};
        ep.max_m        = 256;
        ep.max_stride_a = 2048;
        ep.max_stride_b = 2048;
        ep.max_stride_c = 1024;

        ck_tile_hcu_grouped_gemm_selection_v1 es{};
        es.struct_size = sizeof(es);
        es.abi_version = 1;
        tuning_passed &= ck_tile_hcu_grouped_gemm_select_device_args_v2(&ep, &es) == 0;

        ck_tile_hcu_grouped_gemm_candidate_probe_v2 epr{};
        epr.struct_size = sizeof(epr);
        epr.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&ep, es.instance_id, &epr) == 0 &&
                  epr.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
        // WASP 256x256 with MasksInactiveN=false requires n%256==0 and m%256==0; m=17 must reject instead of scalar fallback.
        auto ep_unaligned = ep;
        ep_unaligned.m.extent = 17;
        ep_unaligned.max_m    = 17;
        tuning_passed &= ck_tile_hcu_grouped_gemm_probe_instance_v2(&ep_unaligned, es.instance_id, &epr) == 0 &&
                  epr.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;
    }

    std::cout << "TUNING_ABI_QUERY=" << (tuning_passed ? "PASS" : "FAIL") << "\n";
    passed &= tuning_passed;

    std::cout << "DEVICE_ARGS_QUERY_" << (passed ? "PASS" : "FAIL")
              << " registry=" << expected.size() << "\n";
    return passed ? 0 : 1;
}
