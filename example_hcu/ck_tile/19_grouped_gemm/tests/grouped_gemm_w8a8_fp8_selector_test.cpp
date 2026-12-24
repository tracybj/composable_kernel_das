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

    // Only the gfx938 64-CU E4M3/BF16 row/column path uses these instances.
    auto rowcol            = fp8_domain;
    rowcol.dense_scalar_a  = false;
    auto shape = [&](int m, int n, int k, int groups) {
        auto p        = prob;
        p.m           = GroupedGemmDimensionSummary::Common(m);
        p.n           = GroupedGemmDimensionSummary::Common(n);
        p.k           = GroupedGemmDimensionSummary::Common(k);
        p.group_count = groups;
        return p;
    };
    auto select_key = [](const GroupedGemmProblem& p,
                         const Int8NtSelectionDomain& domain,
                         int cu = 64,
                         W8a8NtDataType type = W8a8NtDataType::fp8_e4m3) {
        return w8a8_nt_instance_key(select_w8a8_nt_instance(p, p.m.extent, cu, domain, type));
    };
    auto specialized = [](Int8NtInstanceKey key) {
        return ck_tile::is_gfx938_e4m3_nt_key(static_cast<std::uint32_t>(key));
    };

    const auto thin = shape(2, 2048, 2048, 64);
    auto small_domain = rowcol;
    small_domain.native_wasp = false;
    const auto key = select_key(thin, small_domain);
    CHECK_FP8_SEL(key == Int8NtInstanceKey::Fp8VPrefM16N64K256Slc);
    CHECK_FP8_SEL(select_key(shape(16, 4096, 3072, 64), small_domain) ==
                  Int8NtInstanceKey::Fp8VPref2M16N64K256Slc);
    CHECK_FP8_SEL(select_key(shape(15, 1232, 1536, 32), small_domain) ==
                  Int8NtInstanceKey::Fp8VPrefM16N64K256Slc);
    CHECK_FP8_SEL(select_key(shape(7, 3072, 1232, 32), small_domain) ==
                  Int8NtInstanceKey::Fp8VPref5M16N64K256Masked);
    CHECK_FP8_SEL(select_key(shape(4, 2048, 1264, 32), small_domain) ==
                  Int8NtInstanceKey::Fp8VPref4M16N64K256Masked);
    CHECK_FP8_SEL(select_key(shape(4, 2048, 1296, 32), small_domain) ==
                  Int8NtInstanceKey::Fp8VPrefM16N64K256Masked);
    CHECK_FP8_SEL(!specialized(select_key(shape(17, 2048, 2048, 64), small_domain)));
    CHECK_FP8_SEL(!specialized(select_key(shape(15, 1240, 1536, 32), small_domain)));
    CHECK_FP8_SEL(!specialized(select_key(shape(15, 2048, 1240, 32), small_domain)));
    CHECK_FP8_SEL(!specialized(select_key(shape(8, 2048, 256, 64), small_domain)));
    CHECK_FP8_SEL(select_key(shape(1, 4096, 7168, 24), small_domain) ==
                  Int8NtInstanceKey::KParallelDecode_m1);
    CHECK_FP8_SEL(select_key(shape(128, 4096, 2048, 16), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM128N256K256W8);
    CHECK_FP8_SEL(select_key(shape(128, 4096, 2048, 15), rowcol) ==
                  Int8NtInstanceKey::Fp8PairedM128N256Prefetch);
    CHECK_FP8_SEL(select_key(shape(128, 3072, 4096, 12), rowcol) !=
                  Int8NtInstanceKey::Fp8MixedM128N256K256W8);
    CHECK_FP8_SEL(select_key(shape(128, 4096, 6144, 8), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM128N256K256W16);
    CHECK_FP8_SEL(select_key(shape(64, 3072, 3072, 8), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM64N128K256Batch2);
    CHECK_FP8_SEL(select_key(shape(64, 3072, 4096, 12), rowcol) !=
                  Int8NtInstanceKey::Fp8MixedM64N128K256Batch2);
    CHECK_FP8_SEL(select_key(shape(128, 3072, 1536, 16), rowcol) ==
                  Int8NtInstanceKey::Fp8PairedM128N256Prefetch);
    CHECK_FP8_SEL(select_key(shape(128, 3072, 1536, 8), rowcol) ==
                  Int8NtInstanceKey::Fp8PairedM128N384);
    CHECK_FP8_SEL(select_key(shape(2048, 4096, 1536, 4), rowcol) ==
                  Int8NtInstanceKey::Fp8PairedM256N256Prefetch);
    CHECK_FP8_SEL(select_key(shape(64, 2048, 768, 4), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM64N128K256Slc);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 7168, 16), rowcol) ==
                  Int8NtInstanceKey::Fp8VPref2M32N96K256);
    CHECK_FP8_SEL(!specialized(select_key(shape(32, 4096, 7168, 15), rowcol)));
    CHECK_FP8_SEL(select_key(shape(32, 3072, 4096, 8), rowcol) ==
                  Int8NtInstanceKey::Fp8VPref2M32N96K256);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 3584, 64), rowcol) ==
                  Int8NtInstanceKey::Fp8VPref2M32N96K256);
    CHECK_FP8_SEL(select_key(shape(64, 3072, 1536, 8), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM64N128K256Slc);
    CHECK_FP8_SEL(select_key(shape(4096, 3072, 4096, 64), rowcol) ==
                  Int8NtInstanceKey::Fp8PairedM256N384G1);
    CHECK_FP8_SEL(select_key(shape(4096, 4096, 4096, 64), rowcol) ==
                  Int8NtInstanceKey::Fp8TransM384N256SnakeG4);
    CHECK_FP8_SEL(select_key(shape(32, 3072, 1232, 128), small_domain) ==
                  Int8NtInstanceKey::Fp8VPref3M32N64K256Masked);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 2048, 13), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N128K512Slc);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 2048, 14), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N64K256Triple);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 2048, 48), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N64K256Triple);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 2048, 49), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N128K512);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 1536, 16), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N64K256x6);
    CHECK_FP8_SEL(select_key(shape(32, 4096, 1024, 64), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N128K512x2);
    CHECK_FP8_SEL(select_key(shape(64, 4096, 1024, 16), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM64N128K256x4);
    CHECK_FP8_SEL(select_key(shape(128, 1232, 1536, 8), small_domain) ==
                  Int8NtInstanceKey::Fp8MixedM128N256K256MaskedN);
    CHECK_FP8_SEL(select_key(shape(128, 1024, 1264, 16), small_domain) ==
                  Int8NtInstanceKey::Fp8MixedM128N256K256MaskedK);
    CHECK_FP8_SEL(select_key(shape(64, 1024, 1248, 4), small_domain) ==
                  Int8NtInstanceKey::Fp8MixedM64N128K256MaskedK);
    CHECK_FP8_SEL(select_key(shape(64, 1232, 1536, 8), small_domain) ==
                  Int8NtInstanceKey::Fp8MixedM64N128K256MaskedN);
    CHECK_FP8_SEL(!specialized(select_key(shape(64, 1240, 1536, 4), small_domain)));
    CHECK_FP8_SEL(select_key(shape(32, 4096, 2048, 96), rowcol) ==
                  Int8NtInstanceKey::Fp8MixedM32N128K512DeferA);
    CHECK_FP8_SEL(!specialized(select_key(shape(32, 4096, 2064, 96), small_domain)));
    for(const int cu : {0, 63, 65, 80, 128})
        CHECK_FP8_SEL(!specialized(select_key(thin, small_domain, cu)));
    CHECK_FP8_SEL(!specialized(select_key(thin, small_domain, 64, W8a8NtDataType::fp8_e5m2)));
    auto other = thin;
    other.arch = GroupedGemmArch::gfx946;
    CHECK_FP8_SEL(!specialized(select_key(other, small_domain)));
    other = thin;
    other.may_have_empty_groups = true;
    CHECK_FP8_SEL(!specialized(select_key(other, small_domain)));
    other = thin;
    other.group_lengths_are_ragged = true;
    CHECK_FP8_SEL(!specialized(select_key(other, small_domain)));
    auto alt = small_domain;
    alt.contiguous_operands = false;
    CHECK_FP8_SEL(!specialized(select_key(thin, alt)));
    alt = small_domain;
    alt.dense_scalar_a = true;
    CHECK_FP8_SEL(!specialized(select_key(thin, alt)));
    alt = small_domain;
    alt.fp16_output = true;
    CHECK_FP8_SEL(!specialized(select_key(thin, alt)));

    for(auto id : ck_tile::int8_nt_instance_keys)
    {
        if(!specialized(id))
            continue;
        const auto e4 = w8a8_nt_public_id(id, W8a8NtDataType::fp8_e4m3, false);
        CHECK_FP8_SEL(e4 != 0 && w8a8_nt_instance_key(e4) == id);
        CHECK_FP8_SEL(w8a8_nt_public_id(id, W8a8NtDataType::fp8_e4m3, true) == 0);
        CHECK_FP8_SEL(w8a8_nt_public_id(id, W8a8NtDataType::fp8_e5m2, false) == 0);
        CHECK_FP8_SEL(w8a8_nt_public_id(id, W8a8NtDataType::int8, false) == 0);
        CHECK_FP8_SEL(w8a8_nt_instance_key(e4 | ck_tile::Int8NtFp16Bit) ==
                      Int8NtInstanceKey::none);
        CHECK_FP8_SEL(w8a8_nt_instance_key(ck_tile::Fp8E5m2NtInstanceBase |
                                        static_cast<std::uint32_t>(id)) == Int8NtInstanceKey::none);
    }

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
