// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>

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
    constexpr std::array<CandidateExpected, 77> expected{{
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
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_M01_8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M128_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M64_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_A_NOSLC_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_A_NOSLC_M01_8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_DRAIN_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_K32_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_SQUARE128_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_K32N64_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_CACHE_M01_5_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_CACHE_NOSLC_M01_5_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_TAIL128_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_K32_STEADY_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_K16_STEADY_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_TAIL256_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SMALL_M_NOSLC_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},

        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DEPTH8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_WAVE_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_BVECTOR2_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_BVECTOR4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_MAINLINE_D4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_MAINLINE_D8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_MAINLINE_SERIAL_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_SHORT_N64_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_SHORT_N32_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_SHARED_K16_D4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_SHARED_K16_D8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_SHARED_K32_D4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_SHORT_SHARED_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DIRECT_MAIN_XOR_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DIRECT_MAIN_EARLY_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DIRECT_MAIN_BOTH_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DIRECT_SHORT_XOR_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DIRECT_SHORT_EARLY_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_DIRECT_SHORT_BOTH_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K16_D4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K16_D8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K32_D4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K32_D5_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K32_A2_B3_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K32_D4_W8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K32_A2_B3_PHASE_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K32_D4_W8_PHASE_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K64_D2_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_K64_D2_W8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_N256_K32_D2_W8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_N256_K32_D3_W8_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_N256_B_REUSE_D2_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_COOP_N256_B_REUSE_D3_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_LOW_LDS_N128_D2_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BF16_NN_DECODE_LOW_LDS_N128_D2_W4_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_DECODE_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SWIZZLE_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_SWIZZLE_NOSLC_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_WASP_K64_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_WASP_K64_SLC_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_PACKED_TAIL_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
         CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1},
        {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_WAVE_ALIGNED_V1,
         CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1,
         CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1,
         CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1,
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

    // Query-only boundary checks: no giant buffers or GEMM launch is needed.
    // This block is last so its process-local opt-ins cannot affect default cases.
    if(target == ck_tile::hcu_target_enum::gfx936)
    {
        for(const char* key : {"CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN",
                               "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_M01_8",
                               "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_SMALL_M",
                               "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_SMALL_M_EXPERIMENT",
                               "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_A_NOSLC",
                               "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_SMALL_M",
                               "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_A_NOSLC"})
            passed &= ::setenv(key, "0", 1) == 0;
        passed &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN", "1", 1) == 0;
        passed &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_SMALL_M_EXPERIMENT", "2", 1) == 0;
        auto probe = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                          CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,4,1,256,512);
        auto selected = make_selection();
        const int status = ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &selected);
        if(status == 0 && selected.instance_id == 5008)
        {
            bool boundaries = expect_selection(probe, 5008, "v7_k32_byte_normal");
            probe.k.extent = 4096;
            probe.n.extent = 262016;
            boundaries &= expect_selection(probe, 5008, "v7_k32_byte_below_limit");
            probe.n.extent = 262144;
            boundaries &= expect_selection(probe, 5000, "v7_k32_byte_limit_rejected");
            probe.n.extent = 1048576;
            boundaries &= expect_selection(probe, 5000, "v7_k32_byte_overflow_rejected");
            passed &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_SMALL_M_EXPERIMENT", "0", 1) == 0;
            passed &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_A_NOSLC", "1", 1) == 0;
            probe.m.extent = 2048;probe.n.extent = 4096;probe.k.extent = 8192;
            boundaries &= expect_selection(probe, 5006, "v7_cache_byte_normal");
            probe.m.extent = 131072;
            boundaries &= expect_selection(probe, 5002, "v7_cache_a_byte_limit_rejected");
            probe.m.extent = 2048;probe.n.extent = 131072;
            boundaries &= expect_selection(probe, 5002, "v7_cache_b_byte_limit_rejected");
            passed &= boundaries;
            std::cout << "QUERY_V7_BYTE_RANGE_" << (boundaries ? "PASS" : "FAIL") << " cases=7\n";
        }
        else
            std::cout << "QUERY_V7_BYTE_RANGE_SKIP reason=v7_not_available_in_this_build\n";
    }

    if(target == ck_tile::hcu_target_enum::gfx936)
    {
        const char* enable = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_DEPTH8";
        const char* disable = "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_DEPTH8";
        passed &= ::setenv(enable, "1", 1) == 0;
        passed &= ::setenv(disable, "0", 1) == 0;
        for(int m = 1; m <= 32; ++m)
        {
            auto probe = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 64, m, 256, 512);
            passed &= expect_selection(probe, 6003, "depth8_all_integer_m");
        }
        auto probe = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 64, 32, 256, 512);
        passed &= ::setenv(disable, "1", 1) == 0;
        auto disabled = make_selection();
        passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &disabled) == 0;
        passed &= disabled.instance_id != 6003;
        passed &= ::setenv(enable, "yes", 1) == 0;
        passed &= ::setenv(disable, "0", 1) == 0;
        auto malformed = make_selection();
        passed &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &malformed) == 0;
        passed &= malformed.instance_id == disabled.instance_id;
        passed &= ::unsetenv(enable) == 0;
        passed &= ::unsetenv(disable) == 0;
        std::cout << "QUERY_DEPTH8_PASS cases=34\n";
    }

    if(target == ck_tile::hcu_target_enum::gfx936)
    {
        bool decode_pass = true;
        int cases = 0;
        for(bool short_path : {false, true})
        {
            const char* enable = short_path ? "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_SHORT" :
                                               "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_MAINLINE";
            const char* disable = short_path ? "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_SHORT" :
                                                "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE";
            const char* variant = short_path ? "CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_SHORT_VARIANT" :
                                                "CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_MAINLINE_VARIANT";
            decode_pass &= ::setenv(enable, "1", 1) == 0;
            for(int v = 0; v < (short_path ? 6 : 43); ++v)
            {
                const std::string value = std::to_string(v);
                decode_pass &= ::setenv(variant, value.c_str(), 1) == 0;
                for(int m = 1; m <= 64; ++m)
                {
                    auto probe = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                        CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 32, m, 1024, short_path ? 768 : 2048);
                    int expected_decode = short_path ? (v >= 3 ? 6016 + v - 3 : v == 2 ? 6012 : 6007 + v) :
                        (v >= 41 ? 6035 : v >= 37 ? 6034 : v == 35 || v == 36 ? 6033 : v == 33 || v == 34 ? 6032 : v == 31 || v == 32 ? 6031 : v == 29 || v == 30 ? 6030 : v == 25 || v == 28 ? 6028 : v == 26 ? 6029 : v == 27 ? (m <= 16 ? 6028 : 6029) : v == 21 || v == 24 ? 6026 : v == 22 ? 6027 : v == 23 ? (m <= 16 ? 6026 : 6027) : v == 17 || v == 18 ? 6024 : v == 19 ? 6025 : v == 20 ? (m <= 16 ? 6024 : 6025) : v == 12 || v == 14 ? 6023 : v == 13 ? 6022 : v == 15 ? 6013 : v == 16 ? 6015 :
                         v >= 9 ? 6020 + v - 9 : v >= 6 ? 6013 + v - 6 :
                         v >= 3 ? 6009 + v - 3 : 6004 + v);
                    if(!short_path && ((v >= 13 && v <= 16) || v == 18 || v == 19 || v == 22 || v == 23 || v == 24 || v == 26 || v == 27 || v == 28 || v == 30 || v == 32 || v == 34 || v == 36 || v == 38 || v == 40 || v == 42) && m < 17)
                    {
                        decode_pass &= ::setenv(disable, "1", 1) == 0;
                        auto scoped_fallback_selection = make_selection();
                        decode_pass &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &scoped_fallback_selection) == 0;
                        expected_decode = static_cast<int>(scoped_fallback_selection.instance_id);
                        decode_pass &= ::setenv(disable, "0", 1) == 0;
                    }
                    decode_pass &= expect_selection(probe, expected_decode, "decode_full_m_variants");
                    ++cases;
                }
            }
            auto probe = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 32, 16, 1024, short_path ? 768 : 2048);
            decode_pass &= ::setenv(disable, "1", 1) == 0;
            auto off = make_selection();
            decode_pass &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &off) == 0;
            decode_pass &= off.instance_id < 6004 || off.instance_id > 6035;
            decode_pass &= ::setenv(disable, "0", 1) == 0;
            decode_pass &= ::setenv(variant, "invalid", 1) == 0;
            auto invalid_decode_variant = make_selection();
            decode_pass &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &invalid_decode_variant) == 0;
            decode_pass &= invalid_decode_variant.instance_id == off.instance_id;
            for(const char* value : {"", "01", "001", "-1", "+1", "1x", "100", "43", "99"})
            {
                decode_pass &= ::setenv(variant, value, 1) == 0;
                auto malformed_variant_selection = make_selection();
                decode_pass &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &malformed_variant_selection) == 0;
                decode_pass &= malformed_variant_selection.instance_id == off.instance_id;
                ++cases;
            }
            decode_pass &= ::setenv(enable, "yes", 1) == 0;
            decode_pass &= ::setenv(variant, "0", 1) == 0;
            auto malformed = make_selection();
            decode_pass &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&probe, &malformed) == 0;
            decode_pass &= malformed.instance_id == off.instance_id;
            decode_pass &= ::unsetenv(enable) == 0;
            decode_pass &= ::unsetenv(disable) == 0;
            decode_pass &= ::unsetenv(variant) == 0;
            cases += 3;
        }
        for(bool fast_short : {false, true})
        {
            const char* fast_family_enable = fast_short ? "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_SHORT" : "CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_MAINLINE";
            const char* fast_family_disable = fast_short ? "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_SHORT" : "CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE";
            const char* fast_family_variant = fast_short ? "CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_SHORT_VARIANT" : "CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_MAINLINE_VARIANT";
            decode_pass &= ::setenv(fast_family_enable, "1", 1) == 0;
            decode_pass &= ::setenv(fast_family_disable, "0", 1) == 0;
            decode_pass &= ::setenv(fast_family_variant, fast_short ? "3" : "12", 1) == 0;
            auto fast_policy_probe = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 8, 17, 1024, fast_short ? 768 : 2048);
            for(const char* fast_enable_value : {"0", "1", "yes"})
            for(const char* fast_disable_value : {"0", "1"})
            {
                decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_FAST_POLICY", fast_enable_value, 1) == 0;
                decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_FAST_POLICY", fast_disable_value, 1) == 0;
                decode_pass &= expect_selection(fast_policy_probe, fast_short ? 6016 : 6023, "decode_fast_policy_selection_equivalence");
                ++cases;
            }
            decode_pass &= ::unsetenv(fast_family_enable) == 0;
            decode_pass &= ::unsetenv(fast_family_disable) == 0;
            decode_pass &= ::unsetenv(fast_family_variant) == 0;
        }
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_FAST_POLICY") == 0;
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_FAST_POLICY") == 0;
        // Check new resource route selection with fast parsing enabled,
        // disabled and malformed; these switches must not alter the GPU ID.
        decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_MAINLINE", "1", 1) == 0;
        decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE", "0", 1) == 0;
        for(int resource_variant : {17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42})
        for(int resource_m : {1, 17, 32, 64})
        {
            const std::string resource_value = std::to_string(resource_variant);
            decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_MAINLINE_VARIANT", resource_value.c_str(), 1) == 0;
            auto resource_problem = make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 8, resource_m, 1024, 2048);
            decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE", "1", 1) == 0;
            auto resource_fallback = make_selection();
            decode_pass &= ck_tile_hcu_grouped_gemm_select_device_args_v1(&resource_problem, &resource_fallback) == 0;
            decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE", "0", 1) == 0;
            const int resource_expected = ((resource_variant == 18 || resource_variant == 19 || resource_variant == 22 || resource_variant == 23 || resource_variant == 24 || resource_variant == 26 || resource_variant == 27 || resource_variant == 28 || resource_variant == 30 || resource_variant == 32 || resource_variant == 34 || resource_variant == 36 || resource_variant == 38 || resource_variant == 40 || resource_variant == 42) && resource_m < 17) ?
                static_cast<int>(resource_fallback.instance_id) :
                resource_variant >= 41 ? 6035 :
                resource_variant >= 39 ? 6034 :
                resource_variant >= 37 ? 6034 :
                resource_variant == 35 || resource_variant == 36 ? 6033 :
                resource_variant == 33 || resource_variant == 34 ? 6032 :
                resource_variant == 31 || resource_variant == 32 ? 6031 :
                resource_variant == 29 || resource_variant == 30 ? 6030 :
                resource_variant == 26 || (resource_variant == 27 && resource_m >= 17) ? 6029 :
                resource_variant == 25 || resource_variant == 28 || resource_variant == 27 ? 6028 :
                resource_variant == 22 || (resource_variant == 23 && resource_m >= 17) ? 6027 :
                resource_variant >= 21 ? 6026 :
                resource_variant == 19 || (resource_variant == 20 && resource_m >= 17) ? 6025 : 6024;
            for(const char* resource_fast_enable : {"0", "1", "yes"})
            for(const char* resource_fast_disable : {"0", "1"})
            {
                decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_FAST_POLICY", resource_fast_enable, 1) == 0;
                decode_pass &= ::setenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_FAST_POLICY", resource_fast_disable, 1) == 0;
                decode_pass &= expect_selection(resource_problem, resource_expected, "decode_resource_fast_selection");
                ++cases;
            }
        }
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_MAINLINE") == 0;
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_MAINLINE") == 0;
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_BF16_NN_DECODE_MAINLINE_VARIANT") == 0;
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_ENABLE_BF16_NN_DECODE_FAST_POLICY") == 0;
        decode_pass &= ::unsetenv("CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_DECODE_FAST_POLICY") == 0;
        passed &= decode_pass;
        std::cout << "QUERY_DECODE_MAINLINE_" << (decode_pass ? "PASS" : "FAIL") << " cases=" << cases << '\n';

        // Zero-env unified Prefill + Decode defaults + Prefill swizzle/wasp/remaining-pair env tests.
        bool swizzle_pass   = true;
        int swizzle_cases   = 0;
        const char* v7_en   = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN";
        const char* v7_dis  = "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN";
        const char* enable  = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_SWIZZLE";
        const char* disable = "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_SWIZZLE";
        const char* cache   = "CK_TILE_GROUPED_GEMM_BF16_V7_NN_SWIZZLE_CACHE";
        const char* walk    = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_CACHE_WALK";
        const char* noslc   = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_A_NOSLC";
        swizzle_pass &= ::unsetenv(v7_en) == 0;
        swizzle_pass &= ::unsetenv(v7_dis) == 0;
        swizzle_pass &= ::unsetenv(enable) == 0;
        swizzle_pass &= ::unsetenv(disable) == 0;
        swizzle_pass &= ::unsetenv(cache) == 0;
        swizzle_pass &= ::unsetenv(walk) == 0;
        swizzle_pass &= ::unsetenv(noslc) == 0;

        auto slc_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 16384, 4096, 1536);
        auto noslc_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 12, 4096, 7168, 3072);
        auto prefill_m300_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 16, 300, 4096, 7168);
        auto decode_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 16, 256, 4096, 7168);
        auto decode_k6022_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 32, 16, 1024, 2048);

        // Zero-env defaults: Prefill > 256 routes cleanly without ENABLE_BF16_V7_NN=1,
        // and M <= 256 keeps Decode optimizer routing.
        swizzle_pass &= expect_selection(slc_probe, 7040, "v7_swizzle_zero_env_slc");
        swizzle_pass &= expect_selection(noslc_probe, 7041, "v7_swizzle_zero_env_noslc");
        swizzle_pass &= expect_selection(prefill_m300_probe, 5002, "v7_swizzle_m_below_512_fallback");
        swizzle_pass &= expect_selection(decode_probe, 5006, "v7_decode_boundary_m256_stays_decode");
        swizzle_pass &= expect_selection(decode_k6022_probe, 6113, "v7_decode_zero_env_mainline");
        swizzle_cases += 5;

        const auto dense_bf16_nn = [](int groups, int m, int n, int k) {
            return make_fixed_m_problem(CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
                                        CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1,
                                        groups, m, n, k);
        };
        swizzle_pass &= expect_selection(
            dense_bf16_nn(32, 32, 1024, 2048), 6117, "decode_m32_four_stage_cooperative");
        swizzle_pass &= expect_selection(
            dense_bf16_nn(32, 31, 1024, 2048), 6113, "decode_m31_cooperative_fallback");
        swizzle_pass &= expect_selection(
            dense_bf16_nn(32, 128, 1024, 2048), 6116, "decode_m128_split_last_wave");
        swizzle_pass &= expect_selection(
            dense_bf16_nn(32, 127, 1024, 2048), 5019, "decode_m127_split_last_wave_fallback");
        swizzle_pass &= expect_selection(
            dense_bf16_nn(32, 256, 1536, 2048), 5016, "decode_m256_tail256");
        swizzle_cases += 5;

        swizzle_pass &= ::setenv(enable, "1", 1) == 0;
        swizzle_pass &= ::setenv(disable, "0", 1) == 0;
        swizzle_pass &= expect_selection(slc_probe, 7040, "v7_swizzle_auto_slc");
        swizzle_pass &= expect_selection(noslc_probe, 7041, "v7_swizzle_auto_noslc");
        swizzle_cases += 2;

        swizzle_pass &= ::setenv(cache, "1", 1) == 0;
        swizzle_pass &= expect_selection(noslc_probe, 7040, "v7_swizzle_cache_force_slc");
        swizzle_pass &= ::setenv(cache, "2", 1) == 0;
        swizzle_pass &= expect_selection(slc_probe, 7041, "v7_swizzle_cache_force_noslc");
        swizzle_pass &= ::unsetenv(cache) == 0;
        swizzle_cases += 2;

        swizzle_pass &= ::setenv(disable, "1", 1) == 0;
        swizzle_pass &= expect_selection(slc_probe, 5000, "v7_swizzle_disabled_slc");
        swizzle_pass &= expect_selection(noslc_probe, 5000, "v7_swizzle_disabled_noslc");
        swizzle_pass &= ::setenv(disable, "0", 1) == 0;
        swizzle_cases += 2;

        for(const char* bad : {"0", "2", "01", "-1", "yes"})
        {
            swizzle_pass &= ::setenv(enable, bad, 1) == 0;
            swizzle_pass &= expect_selection(slc_probe, 5000, "v7_swizzle_explicit_off_slc");
            swizzle_pass &= expect_selection(noslc_probe, 5000, "v7_swizzle_explicit_off_noslc");
            swizzle_cases += 2;
        }
        swizzle_pass &= ::unsetenv(enable) == 0;
        swizzle_pass &= ::unsetenv(disable) == 0;
        swizzle_pass &= ::unsetenv(cache) == 0;
        swizzle_pass &= ::unsetenv(walk) == 0;
        swizzle_pass &= ::unsetenv(noslc) == 0;
        passed &= swizzle_pass;
        std::cout << "QUERY_V7_SWIZZLE_ENV_" << (swizzle_pass ? "PASS" : "FAIL")
                  << " cases=" << swizzle_cases << '\n';

        bool wasp_pass         = true;
        int wasp_cases         = 0;
        const char* w_enable   = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_WASP_K64";
        const char* w_disable  = "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_WASP_K64";
        const char* w_cache    = "CK_TILE_GROUPED_GEMM_BF16_V7_NN_WASP_CACHE";
        wasp_pass &= ::unsetenv(w_enable) == 0;
        wasp_pass &= ::unsetenv(w_disable) == 0;
        wasp_pass &= ::unsetenv(w_cache) == 0;

        auto k8192_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 64, 2048, 4096, 8192);
        auto pilot_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 3, 300, 4096, 128);

        wasp_pass &= expect_selection(k8192_probe, 7050, "v7_wasp_default_on_k8192");
        wasp_pass &= ::setenv(w_enable, "1", 1) == 0;
        wasp_pass &= expect_selection(k8192_probe, 7050, "v7_wasp_k8192_noslc");
        wasp_pass &= expect_selection(noslc_probe, 7041, "v7_wasp_mode1_skips_k3072");
        wasp_pass &= expect_selection(pilot_probe, 5000, "v7_wasp_mode1_skips_m300_k128");
        wasp_cases += 4;

        wasp_pass &= ::setenv(w_cache, "1", 1) == 0;
        wasp_pass &= expect_selection(k8192_probe, 7051, "v7_wasp_k8192_slc");
        wasp_pass &= ::setenv(w_cache, "2", 1) == 0;
        wasp_pass &= expect_selection(k8192_probe, 7050, "v7_wasp_k8192_noslc_explicit");
        wasp_pass &= ::unsetenv(w_cache) == 0;
        wasp_cases += 2;

        wasp_pass &= ::setenv(w_enable, "2", 1) == 0;
        wasp_pass &= expect_selection(pilot_probe, 7050, "v7_wasp_pilot_m300_k128");
        wasp_cases += 1;

        wasp_pass &= ::setenv(w_disable, "1", 1) == 0;
        wasp_pass &= expect_selection(k8192_probe, 7041, "v7_wasp_disabled_fallback");
        wasp_pass &= ::unsetenv(w_disable) == 0;
        wasp_cases += 1;

        for(const char* bad : {"0", "3", "01", "-1", "yes"})
        {
            wasp_pass &= ::setenv(w_enable, bad, 1) == 0;
            wasp_pass &= expect_selection(k8192_probe, 7041, "v7_wasp_invalid");
            ++wasp_cases;
        }
        wasp_pass &= ::unsetenv(w_enable) == 0;
        passed &= wasp_pass;
        std::cout << "QUERY_V7_WASP_K64_ENV_" << (wasp_pass ? "PASS" : "FAIL")
                  << " cases=" << wasp_cases << '\n';

        bool pair_pass          = true;
        int pair_cases          = 0;
        const char* p_enable    = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_PACKED_TAIL";
        const char* p_disable   = "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_PACKED_TAIL";
        const char* wa_enable   = "CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN_WAVE_ALIGNED";
        const char* wa_disable  = "CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_WAVE_ALIGNED";
        pair_pass &= ::unsetenv(p_enable) == 0;
        pair_pass &= ::unsetenv(p_disable) == 0;
        pair_pass &= ::unsetenv(wa_enable) == 0;
        pair_pass &= ::unsetenv(wa_disable) == 0;

        auto id93_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 2048, 4096, 1024);
        auto id97_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 2048, 2048, 768);
        auto id97_m1792_g3 = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 3, 1792, 2048, 768);
        auto id97_m1792_g4 = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 1792, 2048, 768);
        auto id97_m2049 = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 4, 2049, 2048, 768);
        auto id1126_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 8, 16384, 4096, 7168);
        auto id1130_probe = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 12, 16384, 4096, 7168);
        auto id1126_m13824 = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 2, 13824, 4096, 7168);
        auto id1126_m15360 = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 2, 15360, 4096, 7168);
        auto id1126_g1 = make_fixed_m_problem(
            CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1, 1, 16384, 4096, 7168);

        pair_pass &= expect_selection(id97_probe, 7070, "v7_packed_tail_default_on");
        pair_pass &= expect_selection(id93_probe, 7040, "v7_id93_stays_7040");
        pair_pass &= expect_selection(id1126_probe, 7072, "v7_wave_aligned_default_on");
        pair_pass &= expect_selection(id1130_probe, 7041, "v7_id1130_stays_7041");
        pair_pass &= ::setenv(p_enable, "1", 1) == 0;
        pair_pass &= expect_selection(id97_probe, 7070, "v7_packed_tail_id97");
        pair_pass &= expect_selection(id97_m1792_g3, 7070, "v7_packed_tail_m1792_g3");
        pair_pass &= expect_selection(id97_m1792_g4, 7040, "v7_packed_tail_m1792_g4_fallback");
        pair_pass &= expect_selection(id97_m2049, 7040, "v7_packed_tail_m2049_fallback");
        pair_pass &= ::setenv(p_disable, "1", 1) == 0;
        pair_pass &= expect_selection(id97_probe, 7040, "v7_packed_tail_disable_rollback");
        pair_pass &= ::unsetenv(p_disable) == 0;
        pair_pass &= ::setenv(p_enable, "0", 1) == 0;
        pair_pass &= expect_selection(id97_probe, 7040, "v7_packed_tail_explicit_off");
        pair_pass &= ::unsetenv(p_enable) == 0;

        pair_pass &= ::setenv(wa_enable, "1", 1) == 0;
        pair_pass &= expect_selection(id1126_probe, 7072, "v7_wave_aligned_id1126");
        pair_pass &= expect_selection(id1126_m13824, 7072, "v7_wave_aligned_m13824");
        pair_pass &= expect_selection(id1126_m15360, 7041, "v7_wave_aligned_m15360_fallback");
        pair_pass &= expect_selection(id1126_g1, 7041, "v7_wave_aligned_g1_fallback");
        pair_pass &= ::setenv(wa_disable, "1", 1) == 0;
        pair_pass &= expect_selection(id1126_probe, 7041, "v7_wave_aligned_disable_rollback");
        pair_pass &= ::unsetenv(wa_disable) == 0;
        pair_pass &= ::setenv(wa_enable, "0", 1) == 0;
        pair_pass &= expect_selection(id1126_probe, 7041, "v7_wave_aligned_explicit_off");
        pair_pass &= ::unsetenv(wa_enable) == 0;
        pair_cases += 18;
        passed &= pair_pass;
        std::cout << "QUERY_V7_REMAINING_PAIR_ENV_" << (pair_pass ? "PASS" : "FAIL")
                  << " cases=" << pair_cases << '\n';
    }

    std::cout << "DEVICE_ARGS_QUERY_" << (passed ? "PASS" : "FAIL")
              << " registry=" << expected.size() << "\n";
    return passed ? 0 : 1;
}
