// SPDX-License-Identifier: MIT

#include "grouped_gemm_int8_nt_device_args.h"

int ck_tile_hcu_grouped_gemm_int8_nt_device_args_c_header_smoke(void)
{
    ck_tile_hcu_grouped_gemm_problem_v2 problem = {0};
    problem.struct_size                         = (uint32_t)sizeof(problem);
    problem.abi_version                         = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION;
    problem.a_data_type                         = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2;
    problem.b_data_type                         = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2;
    problem.c_data_type                         = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2;
    problem.layout                              = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    problem.quant_mode                          = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;

    ck_tile_hcu_grouped_gemm_int8_problem_v2 legacy_problem = {0};
    legacy_problem.struct_size                              = (uint32_t)sizeof(legacy_problem);
    legacy_problem.abi_version                              = CK_TILE_HCU_GROUPED_GEMM_SCALED_ABI_VERSION;

    return problem.struct_size == 0u ||
           legacy_problem.struct_size == 0u ||
           sizeof(ck_tile_hcu_grouped_gemm_launch_v2) == 0u ||
           sizeof(ck_tile_hcu_grouped_gemm_candidate_info_v2) == 0u ||
           sizeof(ck_tile_hcu_grouped_gemm_int8_scale_v2) == 0u ||
           sizeof(ck_tile_hcu_grouped_gemm_int8_launch_v2) == 0u ||
           sizeof(ck_tile_hcu_grouped_gemm_int8_candidate_info_v2) == 0u ||
           sizeof(ck_tile_hcu_grouped_gemm_int8_pack_arg_v2) == 0u;
}
