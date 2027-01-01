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
                 W4a8NtInstanceKey::WideB_M128W8_PingPongA_Slc);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(16, 128, 4096, 6144), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W4_BO5_EB2_Swz);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(64, 128, 4096, 7168), 128, 80, dense_fp16)) ==
                 W4a8NtInstanceKey::WideB_M128W8_PingPongA_Slc);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 32, 4096, 6144), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M32W4_PairedB);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 32, 8192, 6144), 32, 80, dense_fp16)) ==
                 W4a8NtInstanceKey::WideB_M32W4_PairedB);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(64, 128, 4096, 4096), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_PrefetchStage);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(64, 128, 4096, 6144), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_PingPongA_Slc);

    auto small = [&](int g, int m, int n, int k, const W4a8NtSelectionDomain& domain) {
        return w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(g, m, n, k), m, 80, domain));
    };
    // K=1152 ends halfway through a 256-element register tile.
    for(int m : {2, 4, 8})
    {
        for(int k : {1152, 1408, 2176, 3200, 5248})
        {
            CHECK_POLICY(small(128, m, 256, k, dense) == W4a8NtInstanceKey::Reg_Tile4_K128);
            CHECK_POLICY(small(128, m, 256, k, dense_fp16) == W4a8NtInstanceKey::Reg_Tile4_K128);
        }
        CHECK_POLICY(small(128, m, 256, 3328, dense) == W4a8NtInstanceKey::Reg_Tile4_K256);
    }
    CHECK_POLICY(small(128, 1, 256, 5248, dense) == W4a8NtInstanceKey::OneRow_K16W2);

    for(int k : {1168, 1216, 1232, 1264})
    {
        CHECK_POLICY(small(128, 128, 2048, k, dense) == W4a8NtInstanceKey::WaspM128KTail_A4B3);
        CHECK_POLICY(small(392, 128, 3072, k, dense_fp16) == W4a8NtInstanceKey::WaspM128KTail_A4B3);
    }
    for(int k : {1136, 1296})
        CHECK_POLICY(small(128, 128, 2048, k, dense) == W4a8NtInstanceKey::WaspM128KTail);
    for(int k : {1040, 1136, 1232, 1264})
    {
        CHECK_POLICY(small(128, 64, 2048, k, dense) == W4a8NtInstanceKey::WideB_M64_KTail_A2B5);
        CHECK_POLICY(small(392, 64, 3072, k, dense_fp16) == W4a8NtInstanceKey::WideB_M64_KTail_A2B5);
    }
    for(int k : {1296, 1520, 1552, 2032})
    {
        CHECK_POLICY(small(128, 64, 2048, k, dense) == W4a8NtInstanceKey::WideB_M64_KTail8B);
        CHECK_POLICY(small(392, 64, 3072, k, dense_fp16) == W4a8NtInstanceKey::WideB_M64_KTail8B);
    }
    for(int k : {1088, 1216, 1248, 2016})
        CHECK_POLICY(small(128, 64, 2048, k, dense) == W4a8NtInstanceKey::WideB_M64_KTail);
    CHECK_POLICY(small(127, 64, 2048, 1232, dense) != W4a8NtInstanceKey::WideB_M64_KTail8B);
    CHECK_POLICY(small(196, 64, 2080, 1232, dense) != W4a8NtInstanceKey::WideB_M64_KTail8B);
    for(int k : {1216, 1232, 1248, 1264})
    {
        for(int m : {1, 2, 3, 4, 6, 8})
        {
            CHECK_POLICY(small(196, m, 3072, k, dense) == W4a8NtInstanceKey::WaveKParts_M16N2_K5_TailS2);
            CHECK_POLICY(small(128, m, 2048, k, dense_fp16) == W4a8NtInstanceKey::WaveKParts_M16N2_K5_TailS2);
        }
        CHECK_POLICY(small(128, 16, 2048, k, dense) == W4a8NtInstanceKey::WaveKParts_M16N4_K3_TailS2);
        CHECK_POLICY(small(128, 16, 1536, k, dense_fp16) ==
                     W4a8NtInstanceKey::WaveKParts_M16N3_K3_DirectTailS2);
        CHECK_POLICY(small(196, 16, 4608, k, dense) ==
                     W4a8NtInstanceKey::WaveKParts_M16N3_K3_DirectTailS2);
    }
    for(int k : {1040, 1136, 1168, 1200})
    {
        CHECK_POLICY(small(196, 1, 3072, k, dense) == W4a8NtInstanceKey::WaveKParts_M16N2_K5_TailS2);
        CHECK_POLICY(small(196, 16, 3072, k, dense) == W4a8NtInstanceKey::WaveKParts_M16N4_K4_BK128);
    }
    for(int k : {1040, 1136, 1168, 1200, 1296, 2032})
        for(int m : {2, 3, 4, 6, 8})
            CHECK_POLICY(small(196, m, 3072, k, dense) == W4a8NtInstanceKey::WaveKParts_M16N2_K4_Tail);
    for(int k : {1024, 1152, 1240, 1280})
        CHECK_POLICY(small(196, 4, 3072, k, dense) != W4a8NtInstanceKey::WaveKParts_M16N2_K5_TailS2);
    CHECK_POLICY(small(127, 4, 3072, 1232, dense) != W4a8NtInstanceKey::WaveKParts_M16N2_K5_TailS2);
    CHECK_POLICY(small(16, 4, 4096, 1536, dense) == W4a8NtInstanceKey::WideB_M8W1K3_BK256_P2);
    CHECK_POLICY(small(16, 5, 4096, 1536, dense) != W4a8NtInstanceKey::WideB_M8W1K3_BK256_P2);
    CHECK_POLICY(small(16, 9, 4096, 6144, dense) != W4a8NtInstanceKey::WideB_M8W1K4_BK512_P3);
    CHECK_POLICY(small(16, 8, 4096, 6144, ragged) != W4a8NtInstanceKey::WideB_M8W1K4_BK512_P3);
    CHECK_POLICY(small(16, 4, 4096, 3072, dense) == W4a8NtInstanceKey::WideB_M8W1K3_BK512_P2);
    CHECK_POLICY(small(24, 6, 3072, 4096, dense) == W4a8NtInstanceKey::WideB_M8W1K4_BK512_P2);
    CHECK_POLICY(small(12, 4, 4608, 5120, dense) == W4a8NtInstanceKey::WideB_M8W1K5_BK512_P2);
    CHECK_POLICY(small(12, 8, 4608, 5120, dense) == W4a8NtInstanceKey::WideB_M8W1K5_BK512_P2);
    CHECK_POLICY(small(24, 8, 4608, 5120, dense) == W4a8NtInstanceKey::WideB_M8W1K5_BK512_P2);
    CHECK_POLICY(small(16, 8, 4096, 6144, dense) == W4a8NtInstanceKey::WideB_M8W1K4_BK512_P3);
    CHECK_POLICY(small(32, 8, 4096, 6144, dense) == W4a8NtInstanceKey::WideB_M8W1K4_BK512_P3);
    for(int m : {1, 2, 4, 6, 8})
    {
        CHECK_POLICY(small(8, m, 3072, 4096, dense) == W4a8NtInstanceKey::WideB_M8W1K4_BK512_P2);
        CHECK_POLICY(small(32, m, 4096, 4096, dense) == W4a8NtInstanceKey::WideB_M8W1K4_BK512_P2);
        const auto k7_m8 = m == 8 ? W4a8NtInstanceKey::WideB_M16W7_N1_BO1_MaskM_SlcC
                                  : W4a8NtInstanceKey::WaveKParts_M16N2_K7_S2;
        CHECK_POLICY(small(8, m, 4096, 7168, dense) == k7_m8);
        CHECK_POLICY(small(12, m, 6144, 7168, dense) == W4a8NtInstanceKey::WaveKParts_M16N2_K7_S2);
        CHECK_POLICY(small(8, m, 4096, 7168, dense_fp16) == k7_m8);
    }
    for(int m = 1; m <= 8; ++m)
    {
        CHECK_POLICY(small(12, m, 4096, 7168, dense) == W4a8NtInstanceKey::WideB_M16W2K2_Pair8_Slc);
        CHECK_POLICY(small(48, m, 4608, 5120, dense_fp16) == W4a8NtInstanceKey::WideB_M8W1K5_BK512_P2);
    }
    CHECK_POLICY(small(64, 2, 4096, 6144, dense) == W4a8NtInstanceKey::WideB_M8W1K4_BK512_P3);
    CHECK_POLICY(small(12, 9, 4096, 7168, dense) != W4a8NtInstanceKey::WideB_M16W2K2_Pair8_Slc);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 32, 3072, 1232), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M32_KTail_Ring5);
    CHECK_POLICY(small(128, 32, 3072, 1040, dense_fp16) == W4a8NtInstanceKey::WideB_M32_KTail_Ring5);
    CHECK_POLICY(small(128, 32, 3072, 1264, dense) == W4a8NtInstanceKey::WideB_M32_KTail_Ring5);
    CHECK_POLICY(small(128, 32, 3072, 1296, dense) == W4a8NtInstanceKey::WideB_M32_KTail_Ring4);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 16, 3072, 1232), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WaveKParts_M16N3_K3_DirectTailS2);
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
    CHECK_POLICY(decode(16, 4096, 80, dense) == W4a8NtInstanceKey::WideB_M16W2K2_FullA_P2_Slc);
    CHECK_POLICY(decode(64, 1024, 80, dense) == W4a8NtInstanceKey::WideB_M16W2K2_FullA_P2_Slc);
    CHECK_POLICY(decode(8, 7168, 80, dense) == W4a8NtInstanceKey::WideB_M16W2K2_FullA_P2_Slc);
    CHECK_POLICY(decode(16, 4096, 64, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(decode(16, 4096, 80, dense_fp16) == W4a8NtInstanceKey::WideB_M16W2K2_FullA_P2_Slc);
    CHECK_POLICY(decode(16, 4096, 80, {true, true, false, false}) ==
                 W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 2, 1232, 1536), 2, 80, dense)) ==
                 W4a8NtInstanceKey::CompactM2_N2_K256_NTail);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 64, 1232, 1536), 64, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M64_NTail);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(196, 128, 1232, 1536), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128_NTail_F3);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(16, 32, 2048, 768), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M32W4_BK256_DirectB_Slc);
    CHECK_POLICY(small(32, 32, 2048, 768, dense) == W4a8NtInstanceKey::WideB_M32W4_BK256_P3);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(24, 64, 4096, 1536), 64, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M64W4_LdsPair_F3);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(48, 64, 4096, 7168), 64, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M64W8_BO1);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(32, 8, 3072, 3072), 8, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M8W1K3_BK512_P2);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(96, 128, 4096, 7168), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_PingPongA_Slc);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(96, 128, 4096, 7168), 128, 80, dense_fp16)) ==
                 W4a8NtInstanceKey::WideB_M128W8_PingPongA_Slc);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(64, 128, 3072, 1536), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_Ring2_F12);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(48, 128, 4096, 1536), 128, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M128W8_Ring2_F12);

    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(24, 4, 5120, 2304), 4, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M8W1K3_BK256_P3);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(16, 8, 4096, 4096), 8, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M8W1K4_BK512_P2);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 16, 4096, 1536), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M16W4_BK512_P3_Slc);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 16, 4096, 1536), 16, 80, dense_fp16)) ==
                 W4a8NtInstanceKey::WideB_M16W4_BK512_P3_Slc);

    CHECK_POLICY(small(32, 16, 4096, 512, dense) == W4a8NtInstanceKey::WideB_M16W2_BK256_P2);
    CHECK_POLICY(small(16, 32, 4096, 512, dense) == W4a8NtInstanceKey::WideB_M32W4_BK256_P2_Slc);
    CHECK_POLICY(small(16, 16, 4096, 1024, dense) == W4a8NtInstanceKey::WideB_M16W4_BK512_P2);
    CHECK_POLICY(small(20, 16, 4096, 1536, dense) == W4a8NtInstanceKey::WideB_M16W4_BK512_P3_Slc);
    CHECK_POLICY(small(21, 16, 4096, 1536, dense) == W4a8NtInstanceKey::WideB_M16W4_BK512_P3);
    CHECK_POLICY(small(8, 15, 4096, 1536, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_Sub256_DirectB_Slc);
    CHECK_POLICY(small(8, 16, 4096, 1536, ragged) != W4a8NtInstanceKey::WideB_M16W4_BK512_P3_Slc);

    for(int m : {1, 2, 3, 4, 6, 8})
    {
        CHECK_POLICY(small(8, m, 3072, 2304, dense) == W4a8NtInstanceKey::WideB_M8W1K3_BK256_P3);
        CHECK_POLICY(small(20, m, 4096, 2304, dense) == W4a8NtInstanceKey::WideB_M8W1K3_BK256_P3);
        CHECK_POLICY((small(21, m, 4096, 2304, dense) == W4a8NtInstanceKey::WideB_M8W1K3_BK256_P3) == (m <= 4));
        CHECK_POLICY(small(12, m, 4096, 2304, dense_fp16) == W4a8NtInstanceKey::WideB_M8W1K3_BK256_P3);
    }
    for(int m : {8, 16})
        CHECK_POLICY(small(40, m, 3072, 2304, dense) == W4a8NtInstanceKey::WideB_M16W7_N1_FixedHalf);
    CHECK_POLICY(small(16, 16, 4096, 2304, dense_fp16) == W4a8NtInstanceKey::WideB_M16W4_N2_FixedHalf);
    CHECK_POLICY(small(16, 8, 4096, 2304, dense) != W4a8NtInstanceKey::WideB_M16W4_N2_FixedHalf);
    CHECK_POLICY(small(40, 8, 3072, 2304, ragged) != W4a8NtInstanceKey::WideB_M16W7_N1_FixedHalf);
    for(int k : {4096, 6144, 7168})
        CHECK_POLICY(small(48, 128, 4096, k, dense) == W4a8NtInstanceKey::WideB_M128W8_BO5_FourRows);
    CHECK_POLICY(small(16, 4, 4096, 2048, dense) == W4a8NtInstanceKey::WideB_M8W1K2_BK512_P2);
    CHECK_POLICY(small(16, 8, 4096, 2048, dense) != W4a8NtInstanceKey::WideB_M8W1K2_BK512_P2);
    CHECK_POLICY(small(16, 4, 4096, 2048, ragged) != W4a8NtInstanceKey::WideB_M8W1K2_BK512_P2);

    // Check interval endpoints, gaps and N guards independently of the binary search.
    using ck_tile::w4a8_nt_tuning::dense_decode_grids;
    using ck_tile::w4a8_nt_tuning::select_dense_decode_grid;
    const auto linear_lookup = [](int m, int n, int k, int tiles) {
        for(const auto& r : dense_decode_grids)
            if(r.min_m <= m && m <= r.max_m && r.k == k &&
               r.min_tiles <= tiles && tiles <= r.max_tiles)
                return n < r.min_n ? r.narrow_instance : r.instance;
        return W4a8NtInstanceKey::none;
    };
    for(const auto& r : dense_decode_grids)
    {
        const int min_n = r.min_n == 0 ? 256 : r.min_n;
        for(int tiles : {r.min_tiles - 1, r.min_tiles, (r.min_tiles + r.max_tiles) / 2,
                         r.max_tiles, r.max_tiles + 1})
            for(int n : {min_n, min_n > 256 ? min_n - 256 : 512})
                for(int m : {r.min_m - 1, r.min_m, (r.min_m + r.max_m) / 2, r.max_m, r.max_m + 1})
                    CHECK_POLICY(select_dense_decode_grid(m, n, r.k, 128LL * tiles) ==
                                 linear_lookup(m, n, r.k, tiles));
    }

    // Vary the group count and M across the same tuning intervals.
    for(int groups : {4, 6, 8, 12})
        CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(
                         make_problem(groups, 16, 4096, 1536), 16, 80, dense)) ==
                     W4a8NtInstanceKey::WideB_M16W4_BK512_P3_Slc);
    for(int rows : {3, 4, 8, 11, 15})
        CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(
                         make_problem(8, rows, 4096, 4096), rows, 80, dense)) ==
                     (rows <= 8 ? W4a8NtInstanceKey::WideB_M8W1K4_BK512_P2
                                : W4a8NtInstanceKey::WideB_M16W2K2_N1_DirectB_Slc));

    CHECK_POLICY(decode(12, 4096, 80, dense) == W4a8NtInstanceKey::WideB_M16W4_BK512_P4_Slc);
    CHECK_POLICY(decode(20, 4096, 80, dense) == W4a8NtInstanceKey::WideB_M16W2K2_FullA_P2);
    CHECK_POLICY(small(16, 16, 3072, 3072, dense) == W4a8NtInstanceKey::WideB_M16W7_N1_Sub256_Slc);
    CHECK_POLICY(small(8, 16, 4096, 4096, dense) == W4a8NtInstanceKey::WideB_M16W2K2_FullA_P4_Slc);
    for(int k : {6144, 7168})
    {
        CHECK_POLICY(small(8, 16, 4096, k, dense) == W4a8NtInstanceKey::WideB_M16W7_N1_BO1_SlcC);
        CHECK_POLICY(small(16, 16, 4096, k, dense) == W4a8NtInstanceKey::WideB_M16W7_N1_Sub256);
        CHECK_POLICY(small(16, 16, 4096, k, ragged) != W4a8NtInstanceKey::WideB_M16W7_N1_Sub256);
        CHECK_POLICY(small(16, 16, 4096, k, dense_fp16) == W4a8NtInstanceKey::WideB_M16W7_N1_Sub256);
        CHECK_POLICY(small(12, 16, 6144, k, dense) == W4a8NtInstanceKey::WideB_M16W4_Sub256_BO1);
        const auto key = k == 6144 ? W4a8NtInstanceKey::WideB_M32W6_N1_BO1_SlcC_S1
                                   : W4a8NtInstanceKey::WideB_M32W7_N2_Sub128;
        CHECK_POLICY(small(16, 32, 4096, k, dense) == key);
        CHECK_POLICY(small(16, 32, 4096, k, dense_fp16) == key);
        CHECK_POLICY(small(16, 32, 4096, k, ragged) != key);
    }

    for(int k : {4096, 6144, 7168})
    {
        const auto key = k == 4096 ? W4a8NtInstanceKey::WideB_M32W4_LdsB_E2
                                   : W4a8NtInstanceKey::WideB_M32W4_LdsB_E4;
        CHECK_POLICY(small(14, 32, 3072, k, dense) == key);
        const auto key384 = k == 7168 ? W4a8NtInstanceKey::WideB_M32W5_N1_BO1_SlcC_S1 : key;
        CHECK_POLICY(small(12, 32, 4096, k, dense_fp16) == key384);
        CHECK_POLICY(small(13, 32, 3072, k, dense) != key);
        CHECK_POLICY(small(17, 32, 3072, k, dense) != key);
        CHECK_POLICY(small(16, 32, 3072, k, ragged) != key);
    }
    for(int g : {128, 130, 141, 144})
        CHECK_POLICY(small(g, 32, 1024, 4096, dense) == W4a8NtInstanceKey::WideB_M32W4_LdsB_E2);
    for(int g : {131, 132, 140})
        CHECK_POLICY(small(g, 32, 1024, 4096, dense) != W4a8NtInstanceKey::WideB_M32W4_LdsB_E2);
    CHECK_POLICY(small(31, 32, 2048, 6144, dense) == W4a8NtInstanceKey::WideB_M32W7_N2_Sub128);
    CHECK_POLICY(small(32, 32, 2048, 6144, dense) == W4a8NtInstanceKey::WideB_M32W6_N1_BO1_SlcC_S1);
    for(int g : {64, 96, 128})
        CHECK_POLICY(small(g, 32, 4096, 8192, dense) == W4a8NtInstanceKey::WideB_M32W4_LdsB_E2);

    for(int k : {4096, 6144, 7168})
    {
        const auto wide_key = k == 7168 ? W4a8NtInstanceKey::WideB_M64W8_N2_BO5_Half_SlcC_S3
                                        : W4a8NtInstanceKey::WideB_M64W8_N2_BO13_Half_SlcC_S3;
        CHECK_POLICY(small(8, 64, 4096, k, dense) == wide_key);
        CHECK_POLICY(small(16, 64, 2048, k, dense_fp16) == W4a8NtInstanceKey::WideB_M64W8_OverlapB_Half);
        CHECK_POLICY(small(8, 64, 4096, k, ragged) != wide_key);
    }
    CHECK_POLICY(small(8, 32, 3072, 4096, dense) == W4a8NtInstanceKey::WideB_M32W5_N1_Slc);
    CHECK_POLICY(small(15, 32, 2048, 4096, dense_fp16) == W4a8NtInstanceKey::WideB_M32W5_N1_Slc);
    CHECK_POLICY(small(16, 32, 2048, 4096, dense) != W4a8NtInstanceKey::WideB_M32W5_N1_Slc);
    CHECK_POLICY(small(13, 32, 4096, 2048, dense) == W4a8NtInstanceKey::WideB_M32W4_OverlapB);
    CHECK_POLICY(small(15, 32, 4096, 2048, dense) != W4a8NtInstanceKey::WideB_M32W4_OverlapB);
    CHECK_POLICY(small(12, 64, 4096, 7168, dense) == W4a8NtInstanceKey::WideB_M64W4_OverlapB);
    CHECK_POLICY(small(24, 64, 6144, 7168, dense) == W4a8NtInstanceKey::WideB_M64W4_OverlapB_Half);

    CHECK_POLICY(small(32, 16, 1024, 6144, dense) == W4a8NtInstanceKey::WideB_M16W2K2_Sub256_Slc);
    CHECK_POLICY(small(56, 16, 1536, 3072, dense) == W4a8NtInstanceKey::WideB_M16W4_N1_BO1);
    CHECK_POLICY(small(16, 16, 2048, 6144, dense) == W4a8NtInstanceKey::WideB_M16W7_N1_BO1_SlcC);
    CHECK_POLICY(small(12, 16, 7168, 3072, dense) == W4a8NtInstanceKey::WideB_M16W7_N1_Sub256);
    CHECK_POLICY(small(8, 32, 6144, 2048, dense) == W4a8NtInstanceKey::WideB_M32W4_BO1);

    CHECK_POLICY(small(12, 128, 4096, 1536, dense_fp16) == W4a8NtInstanceKey::WideB_M128W4_Ring2_F12);
    CHECK_POLICY(small(6, 64, 4096, 1536, dense) == W4a8NtInstanceKey::WideB_M64W4_N1_Ring2_F12);
    CHECK_POLICY(small(64, 64, 2048, 512, dense) == W4a8NtInstanceKey::WideB_M64W4_BK256_BO5_SlcC_S4);
    CHECK_POLICY(small(196, 128, 1232, 2048, dense) == W4a8NtInstanceKey::WideB_M128_NTail);
    CHECK_POLICY(small(128, 64, 512, 1024, dense) == W4a8NtInstanceKey::WideB_M64W4_BK256_BO5_Swz);
    CHECK_POLICY(small(256, 64, 512, 1024, dense) == W4a8NtInstanceKey::WideB_M64W4_Sub256_BO5_Swz);
    CHECK_POLICY(small(96, 32, 512, 3072, dense) == W4a8NtInstanceKey::WideB_M32W4_N1_BO1);
    CHECK_POLICY(small(32, 64, 4096, 1024, dense) == W4a8NtInstanceKey::WideB_M64W4_BK256_DirectB_F4);
    CHECK_POLICY(small(64, 64, 4096, 1024, dense) == W4a8NtInstanceKey::WideB_M64W4_Sub256_F2);
    CHECK_POLICY(small(64, 64, 3072, 1536, dense) == W4a8NtInstanceKey::WideB_M64W4_Sub256_F3);
    CHECK_POLICY(small(48, 64, 4096, 2048, dense) == W4a8NtInstanceKey::WideB_M64W4_Sub256_BO5_Swz);
    CHECK_POLICY(small(16, 32, 3072, 3072, dense) == W4a8NtInstanceKey::WideB_M32W4_BO1);
    CHECK_POLICY(small(16, 32, 3072, 3072, ragged) != W4a8NtInstanceKey::WideB_M32W4_BO1);
    CHECK_POLICY(small(16, 32, 3072, 3072, dense_fp16) == W4a8NtInstanceKey::WideB_M32W4_BO1);
    for(int k : {3584, 4096})
        CHECK_POLICY(small(48, 64, 4096, k, dense) == W4a8NtInstanceKey::WideB_M64W4_Sub256_LdsPrefetch);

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
            CHECK_POLICY(compact(rows, 8, 80, dense) == (k == 3584));
            CHECK_POLICY(compact(rows, 32, 80, dense) == (k == 3584));
            CHECK_POLICY(compact(rows, 33, 80, dense) == (k == 3584));
            CHECK_POLICY(!compact(rows, 7, 80, dense));
            CHECK_POLICY(compact(rows, 8, 80, dense_fp16) == (k == 3584));
            CHECK_POLICY(!compact(rows, 8, 80, padded));
            CHECK_POLICY(!compact(rows, 8, 80, ragged));
            CHECK_POLICY(!compact(rows, 8, 64, dense));
        }
        CHECK_POLICY(!compact(3, 8, 80, dense));
    }

    // 29 stages cannot be split evenly. 30 stages support two teams, not four.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 16, 512, 3712), 16, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M16W4_Sub256_BO1);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(8, 32, 512, 3840), 32, 80, dense)) ==
                 W4a8NtInstanceKey::WideB_M32W4_BO1);

    // Ragged & padded fallback safety.
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 64, 256, 512, true), 64, 80, ragged)) ==
                 W4a8NtInstanceKey::WaspRaggedMaskedFallback);
    CHECK_POLICY(w4a8_nt_instance_key(select_w4a8_nt_instance(make_problem(4, 1, 1, 1), 1, 80, padded)) ==
                 W4a8NtInstanceKey::Fallback_Elem);

    const auto fp16_id = select_w4a8_nt_instance(make_problem(8, 2048, 4096, 2048), 2048, 80, dense_fp16);
    CHECK_POLICY(fp16_id == w4a8_nt_public_id(W4a8NtInstanceKey::WaspM128N256ShortFk2048, true));
    return 0;
}
