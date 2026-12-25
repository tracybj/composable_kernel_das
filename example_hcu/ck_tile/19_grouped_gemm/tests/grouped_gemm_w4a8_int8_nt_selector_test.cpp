// SPDX-License-Identifier: MIT
#include <initializer_list>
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

    // Equal total columns share the same dense BF16 route. A gap in the tuned
    // ranges, other CU counts and padded strides use the general selector.
    auto decode = [&](int groups, int n, int cus, W4a8NtSelectionDomain domain) {
        return w4a8_nt_instance_key(
            select_w4a8_nt_instance(make_problem(groups, 16, n, 2048), 16, cus, domain));
    };
    CHECK_POLICY(decode(16, 4096, 80, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_MaskM);
    CHECK_POLICY(decode(64, 1024, 80, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_MaskM);
    CHECK_POLICY(decode(8, 7168, 80, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(decode(16, 4096, 64, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(decode(16, 4096, 80, dense_fp16) == W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(decode(16, 4096, 80, {true, true, false, false}) ==
                 W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 2, 1232, 1536), 2, 80, dense)) ==
                 W4a8NtInstanceKey::CompactM2_N2_K256_NTail);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 64, 1232, 1536), 64, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M64_NTail);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 128, 1232, 1536), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128_NTail);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(16, 32, 2048, 768), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M32W4_BK256_DirectB_Slc);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(24, 64, 4096, 1536), 64, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M64W4_BO5_Swz);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(48, 64, 4096, 7168), 64, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M64W8_BO1);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(32, 8, 3072, 3072), 8, 80, dense)) ==
                 W4a8NtInstanceKey::CompactM8_N2_K256_P12);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(96, 128, 4096, 7168), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_Sub256_DirectB);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(96, 128, 4096, 7168), 128, 80, dense_fp16)) !=
                 W4a8NtInstanceKey::WideB_M128W8_Sub256_DirectB);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(64, 128, 3072, 1536), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM128N256P4Fk1536);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(48, 128, 4096, 1536), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W4_BK256_DirectB);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(24, 4, 5120, 2304), 4, 80, dense)) ==
                 W4a8NtInstanceKey::CompactM4_N2_K256_P9);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(16, 8, 4096, 4096), 8, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M16W2K2_N1_DirectB);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 16, 4096, 1536), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M16W4_N1_Sub256_DirectB_Slc);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 16, 4096, 1536), 16, 80, dense_fp16)) !=
                 W4a8NtInstanceKey::WideB_M16W4_N1_Sub256_DirectB_Slc);

    // Check interval endpoints, gaps and N guards independently of the binary search.
    using ck_tile::w4a8_nt_tuning::bf16_decode_grids;
    using ck_tile::w4a8_nt_tuning::select_bf16_decode_grid;
    const auto linear_lookup = [](int m, int n, int k, int tiles) {
        for(const auto& r : bf16_decode_grids)
            if(r.min_m <= m && m <= r.max_m && r.k == k && n >= r.min_n &&
               r.min_tiles <= tiles && tiles <= r.max_tiles)
                return r.instance;
        return W4a8NtInstanceKey::none;
    };
    for(const auto& r : bf16_decode_grids)
    {
        const int min_n = r.min_n == 0 ? 256 : r.min_n;
        for(int tiles : {r.min_tiles - 1, r.min_tiles, (r.min_tiles + r.max_tiles) / 2,
                         r.max_tiles, r.max_tiles + 1})
            for(int n : {min_n, min_n > 256 ? min_n - 256 : 512})
                for(int m : {r.min_m - 1, r.min_m, (r.min_m + r.max_m) / 2, r.max_m, r.max_m + 1})
                    CHECK_POLICY(select_bf16_decode_grid(m, n, r.k, 128LL * tiles) ==
                                 linear_lookup(m, n, r.k, tiles));
    }

    // Vary the group count and M across the same tuning intervals.
    for(int groups : {4, 6, 8, 12})
        CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(
                         make_problem(groups, 16, 4096, 1536), 16, 80, dense)) ==
                     W4a8NtInstanceKey::WideB_M16W4_N1_Sub256_DirectB_Slc);
    for(int rows : {3, 4, 8, 11, 16})
        CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(
                         make_problem(8, rows, 4096, 4096), rows, 80, dense)) ==
                     W4a8NtInstanceKey::WideB_M16W2K2_N1_DirectB_Slc);

    // A single set of 8 K partitions covers 6 to 8 full 512-element chunks.
    for(int k : {3072, 3584, 4096})
    {
        const auto compact = [&](int rows, int groups, int cus, W4a8NtSelectionDomain domain) {
            return w4a8_nt_instance_key(select_w4a8_nt_instance(
                       make_problem(groups, rows, 4096, k), rows, cus, domain)) ==
                   W4a8NtInstanceKey::CompactM2_N2_K512_DirectB;
        };
        for(int rows : {1, 2})
        {
            CHECK_POLICY(compact(rows, 8, 80, dense));
            CHECK_POLICY(compact(rows, 32, 80, dense));
            CHECK_POLICY(!compact(rows, 7, 80, dense));
            CHECK_POLICY(!compact(rows, 8, 80, dense_fp16));
            CHECK_POLICY(!compact(rows, 8, 80, padded));
            CHECK_POLICY(!compact(rows, 8, 80, ragged));
            CHECK_POLICY(!compact(rows, 8, 64, dense));
        }
        CHECK_POLICY(!compact(3, 8, 80, dense));
    }

    // 29 stages cannot be split evenly. 30 stages support two teams, not four.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 16, 512, 3712), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM16N64);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 32, 512, 3840), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WaspM32TeamK2);

    // Ragged & padded fallback safety.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 64, 256, 512, true), 64, 80, ragged)) ==
                 W4a8NtInstanceKey::WaspRaggedMaskedFallback);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 1, 1, 1), 1, 80, padded)) ==
                 W4a8NtInstanceKey::Fallback_Elem);

    const auto fp16_id = select_w4a8_nt_instance(make_problem(8, 2048, 4096, 2048), 2048, 80, dense_fp16);
    CHECK_POLICY(fp16_id == w4a8_nt_public_id(W4a8NtInstanceKey::WaspM128N256Short, true));
    return 0;
}
