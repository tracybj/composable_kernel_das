// SPDX-License-Identifier: MIT
#include "ck_tile/ops/group_gemm/dispatch/w4a8_int8_nt_selector.hpp"
#include <cstdlib>
#include <iostream>

namespace {
void require_policy(bool cond, const char* expr, int line)
{
    if(!cond)
    {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
} // namespace
#define CHECK_POLICY(cond) require_policy((cond), #cond, __LINE__)

int main()
{
    using ck_tile::GroupedGemmArch;
    using ck_tile::GroupedGemmDimensionSummary;
    using ck_tile::GroupedGemmLayout;
    using ck_tile::GroupedGemmProblem;
    using ck_tile::W4a8NtInstanceKey;
    using ck_tile::W4a8NtSelectionDomain;
    using ck_tile::is_valid_w4a8_int8_nt_problem;
    using ck_tile::select_w4a8_nt_instance;
    using ck_tile::w4a8_nt_instance_key;
    using ck_tile::w4a8_nt_public_id;

    auto make_problem = [](int g, int m, int n, int k, bool ragged = false) {
        GroupedGemmProblem p{};
        p.arch                     = GroupedGemmArch::gfx936;
        p.layout                   = GroupedGemmLayout::nt;
        p.group_count              = g;
        p.m                        = ragged ? GroupedGemmDimensionSummary::DeviceLengthsWithCapacity(m)
                                            : GroupedGemmDimensionSummary::Common(m);
        p.n                        = GroupedGemmDimensionSummary::Common(n);
        p.k                        = GroupedGemmDimensionSummary::Common(k);
        p.may_have_empty_groups    = ragged;
        p.group_lengths_are_ragged = ragged;
        return p;
    };

    constexpr W4a8NtSelectionDomain dense{true, true, true, false};
    constexpr W4a8NtSelectionDomain dense_fp16{true, true, true, true};
    constexpr W4a8NtSelectionDomain padded{true, false, false, false};
    constexpr W4a8NtSelectionDomain ragged{false, true, false, false};

    CHECK_POLICY(is_valid_w4a8_int8_nt_problem(make_problem(8, 128, 4096, 7168)));
    CHECK_POLICY(!is_valid_w4a8_int8_nt_problem(make_problem(0, 128, 4096, 7168)));

    // Prefill: short K -> ShortPrefill FixedK; deep K -> WaspM256N384; small-grid K=4096 -> N256.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 2048, 4096, 2048), 2048, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM128N256ShortFk2048);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 4096, 4096, 7168), 4096, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM256N384);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 2048, 1024, 4096), 2048, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM256N256);

    // Decode M=128 deep K: compact grid / ultra deep K uses WavesN=8 WideB BO5 Swizzled; moderate grid uses WavesN=4.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 128, 4096, 7168), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_BO5_EB2_Swz);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(16, 128, 4096, 6144), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W4_BO5_EB2_Swz);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(64, 128, 4096, 7168), 128, 80, dense_fp16)) ==
                 W4a8NtInstanceKey::WaspM128WideB512W12RevOdd);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 2, 3072, 1232), 2, 80, dense)) ==
                 W4a8NtInstanceKey::WaveKParts_M16N4_K2_BK256_MaskM);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 32, 3072, 1232), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WaveKParts_M32N4_K2_BK256);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 16, 3072, 1232), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WaveKParts_M16N4_K4_BK128);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 16, 1232, 1536), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M16W4_NTail);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 16, 1232, 1280), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM16MaskedNTail);

    // Ragged & padded fallback safety.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 64, 256, 512, true), 64, 80, ragged)) ==
                 W4a8NtInstanceKey::WaspRaggedMaskedFallback);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 1, 1, 1), 1, 80, padded)) ==
                 W4a8NtInstanceKey::Fallback_Elem);

    const auto fp16_id = select_w4a8_nt_instance(make_problem(8, 2048, 4096, 2048), 2048, 80, dense_fp16);
    CHECK_POLICY(fp16_id == w4a8_nt_public_id(W4a8NtInstanceKey::WaspM128N256Short, true));
    return 0;
}
