// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

int main(void)
{
    ck_tile_hcu_grouped_gemm_problem_v1 problem = {0};
    ck_tile_hcu_grouped_gemm_selection_v1 selection = {0};
    ck_tile_hcu_grouped_gemm_launch_v1 launch = {0};
    ck_tile_hcu_grouped_gemm_candidate_info_v1 candidate = {0};
    problem.struct_size = (uint32_t)sizeof(problem);
    selection.struct_size = (uint32_t)sizeof(selection);
    launch.struct_size = (uint32_t)sizeof(launch);
    candidate.struct_size = (uint32_t)sizeof(candidate);
    candidate.instance_id =
        CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_V1;
    candidate.family = CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1;
    candidate.architecture_mask = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1;
    candidate.data_type_mask = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1;
    candidate.layout_mask = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1;

    ck_tile_hcu_grouped_gemm_problem_v2 problem_v2 = {0};
    ck_tile_hcu_grouped_gemm_int8_scale_v2 scale_v2 = {0};
    ck_tile_hcu_grouped_gemm_launch_v2 launch_v2 = {0};
    ck_tile_hcu_grouped_gemm_candidate_info_v2 candidate_v2 = {0};
    problem_v2.struct_size = (uint32_t)sizeof(problem_v2);
    problem_v2.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION;
    problem_v2.a_data_type = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2;
    problem_v2.b_data_type = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2;
    problem_v2.c_data_type = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2;
    problem_v2.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    problem_v2.quant_mode = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    launch_v2.struct_size = (uint32_t)sizeof(launch_v2);
    launch_v2.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION;
    launch_v2.device_scales = &scale_v2;
    candidate_v2.struct_size = (uint32_t)sizeof(candidate_v2);
    candidate_v2.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION;
    (void)scale_v2;

    return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION == 1u &&
                   CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION == 2u &&
                   candidate.instance_id == 4009u
               ? 0
               : 1;
}
