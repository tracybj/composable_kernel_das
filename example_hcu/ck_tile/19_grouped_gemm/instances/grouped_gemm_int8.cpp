// SPDX-License-Identifier: MIT
// Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Keep the NN specialization local to the INT8 translation unit. Other dtypes
// compile the original shared example body without this hook.
#define CK_TILE_GROUPED_GEMM_INT8_NN_OPTIMIZED 1
#include "../int8_nn_optimized/int8_nn_optimized_dispatch.hpp"
#if defined(CK_TILE_GROUPED_GEMM_INT8_GPU_REFERENCE)
#include "../int8_nn_optimized/int8_nn_gpu_reference.hpp"
#endif
#include "grouped_gemm_impl.hpp"

struct GroupedGemmInt8NNConfig : GemmConfigComputeV7<ck_tile::int8_t>
{
    static constexpr bool SupportsFastRowMajorB = true;
    static constexpr bool kPadM = true;
    static constexpr bool kPadN = true;
    static constexpr bool kPadK = true;
};

// --- C ABI (uses GemmConfigComputeV7 per current code) ---
int grouped_gemm_c_run_int8(const ck_tile_hcu_grouped_gemm_desc* descs,
                            int group_count,
                            char a_layout,
                            char b_layout,
                            void* workspace,
                            hipStream_t stream)
{
    return dispatch_grouped_gemm_c_layout<GemmConfigComputeV6<ck_tile::int8_t>, ck_tile::int8_t>(
        descs, group_count, a_layout, b_layout, workspace, stream);
}

// --- Example Runner (two config variants) ---
int grouped_gemm_example_run_int8_32x32(std::string a_layout, std::string b_layout, int argc,
                                        char* argv[])
{
    return run_gemm_example_prec_type<GemmConfigComputeV6<ck_tile::int8_t>, ck_tile::int8_t>(
        a_layout, b_layout, argc, argv);
}

int grouped_gemm_example_run_int8(std::string a_layout, std::string b_layout, int argc, char* argv[])
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    auto [result, arg_parser] = create_args(argc, argv);
    const std::string out_prec = result ? arg_parser.get_str("out_prec") : "bf16";
    if(a_layout == "R" && b_layout == "R")
    {
        if(out_prec == "bf16")
        {
            return run_grouped_gemm_example_with_layouts<GroupedGemmInt8NNConfig,
                                                         ck_tile::int8_t,
                                                         ck_tile::int8_t,
                                                         ck_tile::bf16_t,
                                                         int32_t,
                                                         Row,
                                                         Row,
                                                         Row>(argc, argv);
        }
        if(out_prec == "fp16")
        {
            return run_grouped_gemm_example_with_layouts<GroupedGemmInt8NNConfig,
                                                         ck_tile::int8_t,
                                                         ck_tile::int8_t,
                                                         ck_tile::fp16_t,
                                                         int32_t,
                                                         Row,
                                                         Row,
                                                         Row>(argc, argv);
        }
        throw std::invalid_argument("Unsupported out_prec for INT8 NN: " + out_prec);
    }
    return run_gemm_example_prec_type<GemmConfigComputeV7<ck_tile::int8_t>, ck_tile::int8_t>(
        a_layout, b_layout, argc, argv);
}
