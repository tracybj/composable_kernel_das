// SPDX-License-Identifier: MIT
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_selector.hpp"

#include <cstdlib>
#include <iostream>

namespace {
void require_cond(bool cond, const char* expr, int line)
{
    if(!cond)
    {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
} // namespace
#define CHECK_FP8_SEL(cond) require_cond((cond), #cond, __LINE__)

int main()
{
    using ck_tile::GroupedGemmArch;
    using ck_tile::GroupedGemmDimensionSummary;
    using ck_tile::GroupedGemmLayout;
    using ck_tile::GroupedGemmProblem;
    using ck_tile::Int8NNInstanceId;
    using ck_tile::Int8NtInstanceKey;
    using ck_tile::Int8NtSelectionDomain;
    using ck_tile::W8a8NtDataType;
    using ck_tile::is_valid_w8a8_nt_problem;
    using ck_tile::select_w8a8_nn_instance;
    using ck_tile::select_w8a8_nt_instance;
    using ck_tile::w8a8_nt_instance_dtype;
    using ck_tile::w8a8_nt_instance_key;
    using ck_tile::w8a8_nt_public_id;

    // 1. Problem validation checks arch/dtype compatibility
    GroupedGemmProblem prob{};
    prob.arch        = GroupedGemmArch::gfx938;
    prob.layout      = GroupedGemmLayout::nt;
    prob.group_count = 8;
    prob.m           = GroupedGemmDimensionSummary::Common(2048);
    prob.n           = GroupedGemmDimensionSummary::Common(4096);
    prob.k           = GroupedGemmDimensionSummary::Common(1536);

    CHECK_FP8_SEL(is_valid_w8a8_nt_problem(prob, W8a8NtDataType::fp8_e4m3));
    CHECK_FP8_SEL(is_valid_w8a8_nt_problem(prob, W8a8NtDataType::fp8_e5m2));
    CHECK_FP8_SEL(!is_valid_w8a8_nt_problem(prob, W8a8NtDataType::int8));

    GroupedGemmProblem prob946 = prob;
    prob946.arch               = GroupedGemmArch::gfx946;
    CHECK_FP8_SEL(is_valid_w8a8_nt_problem(prob946, W8a8NtDataType::fp8_e4m3));

    GroupedGemmProblem prob936 = prob;
    prob936.arch               = GroupedGemmArch::gfx936;
    CHECK_FP8_SEL(!is_valid_w8a8_nt_problem(prob936, W8a8NtDataType::fp8_e4m3));
    CHECK_FP8_SEL(is_valid_w8a8_nt_problem(prob936, W8a8NtDataType::int8));

    // 2. NT selector public ID encoding round-trip (E4M3 vs E5M2, BF16 vs FP16, works on arbitrary CU counts on gfx938)
    Int8NtSelectionDomain fp8_domain{};
    fp8_domain.native_wasp         = true;
    fp8_domain.uniform_nonempty    = true;
    fp8_domain.raw_transposed      = true;
    fp8_domain.dense_scalar_a      = true;
    fp8_domain.fp16_output         = false;
    fp8_domain.contiguous_operands = true;
    fp8_domain.is_fp8_arch         = true;

    const auto e4m3_bf16 =
        select_w8a8_nt_instance(prob, 2048, 80, fp8_domain, W8a8NtDataType::fp8_e4m3);
    const auto e5m2_bf16 =
        select_w8a8_nt_instance(prob, 2048, 80, fp8_domain, W8a8NtDataType::fp8_e5m2);
    CHECK_FP8_SEL(e4m3_bf16 != 0 && e5m2_bf16 != 0 && e4m3_bf16 != e5m2_bf16);
    CHECK_FP8_SEL(w8a8_nt_instance_dtype(e4m3_bf16) == W8a8NtDataType::fp8_e4m3);
    CHECK_FP8_SEL(w8a8_nt_instance_dtype(e5m2_bf16) == W8a8NtDataType::fp8_e5m2);
    CHECK_FP8_SEL(w8a8_nt_instance_key(e4m3_bf16) == w8a8_nt_instance_key(e5m2_bf16));

    // Verify gfx938 CU counts != 80 (e.g. 64 or 128 CUs) do not lose FP8 WASP routes
    const auto e4m3_128cu =
        select_w8a8_nt_instance(prob, 2048, 128, fp8_domain, W8a8NtDataType::fp8_e4m3);
    CHECK_FP8_SEL(e4m3_128cu == e4m3_bf16);

    Int8NtSelectionDomain fp8_fp16 = fp8_domain;
    fp8_fp16.fp16_output           = true;
    const auto e4m3_fp16 =
        select_w8a8_nt_instance(prob, 2048, 80, fp8_fp16, W8a8NtDataType::fp8_e4m3);
    CHECK_FP8_SEL((e4m3_fp16 & ck_tile::Int8NtFp16Bit) != 0);
    CHECK_FP8_SEL(w8a8_nt_instance_dtype(e4m3_fp16) == W8a8NtDataType::fp8_e4m3);

    // K-parallel decode route on gfx938
    GroupedGemmProblem dec = prob;
    dec.group_count        = 1;
    dec.m                  = GroupedGemmDimensionSummary::Common(1);
    dec.n                  = GroupedGemmDimensionSummary::Common(4608);
    dec.k                  = GroupedGemmDimensionSummary::Common(5120);
    const auto dec_id =
        select_w8a8_nt_instance(dec, 1, 96, fp8_domain, W8a8NtDataType::fp8_e4m3);
    CHECK_FP8_SEL(dec_id == w8a8_nt_public_id(Int8NtInstanceKey::KParallelDecode_m1,
                                              W8a8NtDataType::fp8_e4m3,
                                              false));

    // 3. NN selector on gfx938
    CHECK_FP8_SEL(select_w8a8_nn_instance(GroupedGemmArch::gfx938, 8, 512, 4096, 1536) ==
                  Int8NNInstanceId::prefill_slc_a);
    CHECK_FP8_SEL(select_w8a8_nn_instance(GroupedGemmArch::gfx938, 8, 16, 4096, 1536) ==
                  Int8NNInstanceId::decode32_bk64_no_priority);
    CHECK_FP8_SEL(select_w8a8_nn_instance(GroupedGemmArch::gfx938, 8, 16, 2048, 1536) ==
                  Int8NNInstanceId::wave16_n128);

    std::cout << "W8A8_FP8_SELECTOR_TEST_PASS\n";
    return 0;
}
