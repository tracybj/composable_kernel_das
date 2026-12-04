#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_selector.hpp"
#include <array>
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
    using namespace ck_tile::int8_routes;
    using ck_tile::Int8CachedPlanRouteDomain;
    using ck_tile::int8_cached_bn384_beats_bn256;
    using ck_tile::int8_cached_maybe_upgrade_paired_store;
    using ck_tile::int8_cached_select_plan;
    using ck_tile::int8_cached_select_plan_route;

    constexpr Int8CachedPlanRouteDomain dense{true, true, true, true, true, false};
    constexpr Int8CachedPlanRouteDomain dense_fp16{true, true, true, true, true, true};
    constexpr Int8CachedPlanRouteDomain non_dense{true, true, true, false, false, false};
    constexpr Int8CachedPlanRouteDomain padded_a{true, true, false, false, false, false};
    constexpr Int8CachedPlanRouteDomain ragged{false, false, true, true, true, false};

    // 1. Decode regime (M <= 16)
    CHECK_POLICY(int8_cached_select_plan_route(1, 4608, 5120, 96, true, 80, dense) == KParallelDecode);
    CHECK_POLICY(int8_cached_select_plan_route(2, 4608, 5120, 96, true, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(2, 4096, 7168, 8, true, 80, dense) == KParallelDecode);
    CHECK_POLICY(int8_cached_select_plan_route(2, 4096, 7168, 16, false, 80, non_dense) ==
           KParallelDecode);
    CHECK_POLICY(int8_cached_select_plan_route(1, 4096, 6144, 16, true, 80, non_dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(1, 4096, 8192, 8, true, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(1, 4096, 6144, 8, true, 96, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(4, 2048, 512, 16, true, 80, dense) == RawSmallM16N32K512);
    CHECK_POLICY(int8_cached_select_plan_route(4, 2048, 512, 64, false, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(4, 2048, 512, 64, true, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(4, 4096, 1152, 8, true, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(16, 8192, 2048, 128, true, 80, dense) ==
           RawAlignedM16N32K512);
    CHECK_POLICY(int8_cached_select_plan_route(16, 4096, 7168, 8, true, 80, non_dense) ==
           RawAlignedM16N32K512);
    CHECK_POLICY(int8_cached_select_plan_route(16, 4080, 6144, 8, false, 80, non_dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(15, 4096, 6144, 8, false, 80, non_dense) == LegacyRaw);

    // 2. Small-M regime (M == 32, 64)
    CHECK_POLICY(int8_cached_select_plan_route(32, 8192, 2048, 128, true, 80, dense) ==
           RawM32N64K256W4);
    CHECK_POLICY(int8_cached_select_plan_route(32, 8192, 2048, 128, true, 80, ragged) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(32, 8192, 2048, 128, true, 96, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(32, 1216, 1536, 196, false, 80, dense) ==
           RawM32N64K256W4);
    CHECK_POLICY(int8_cached_select_plan_route(32, 1232, 1536, 196, false, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(32, 4096, 8192, 64, false, 80, non_dense) ==
           RawM32N64K256W4);
    CHECK_POLICY(int8_cached_select_plan_route(32, 4096, 8192, 16, true, 80, non_dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(32, 3072, 4096, 4, true, 80, non_dense) == NativeM32N64);
    CHECK_POLICY(int8_cached_select_plan_route(32, 4096, 7168, 8, true, 80, non_dense) == NativeM32N256);
    CHECK_POLICY(int8_cached_select_plan_route(32, 4096, 7168, 16, true, 80, non_dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(64, 4096, 4096, 8, true, 80, non_dense) == NativeM64N256);
    CHECK_POLICY(int8_cached_select_plan_route(64, 4096, 4096, 8, true, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(64, 2048, 2048, 8, true, 80, dense) == NativeM64N64);

    // 3. Medium-M regime (M == 128, 256)
    CHECK_POLICY(int8_cached_select_plan_route(128, 4096, 4096, 8, true, 80, dense) == PairedM128N256);
    CHECK_POLICY(int8_cached_select_plan_route(128, 256, 512, 64, true, 80, non_dense) == NativeM128N128);
    CHECK_POLICY(int8_cached_select_plan_route(256, 256, 512, 64, true, 80, non_dense) == NativeM64N256);
    CHECK_POLICY(int8_cached_select_plan_route(256, 256, 512, 64, false, 80, dense) ==
           LinearTransposedRaw);
    CHECK_POLICY(int8_cached_select_plan_route(256, 256, 512, 64, false, 80, padded_a) == LegacyRaw);
    for(int groups : {8, 32, 64})
        CHECK_POLICY(int8_cached_select_plan_route(256, 3072, 1536, groups, true, 80, dense) ==
               PairedM256N384MaskedM4);
    CHECK_POLICY(int8_cached_select_plan_route(256, 3072, 1536, 4, true, 80, dense) == NativeM128N128);

    // 4. BN384 vs BN256 scheduling cost & paired-store epilogue upgrades
    CHECK_POLICY(int8_cached_bn384_beats_bn256(2048, 1536, 2048, 4, 80, 147));
    CHECK_POLICY(!int8_cached_bn384_beats_bn256(2048, 1536, 2048, 4, 96, 147));
    CHECK_POLICY(!int8_cached_bn384_beats_bn256(2048, 3072, 4096, 4, 80, 147));
    CHECK_POLICY(int8_cached_bn384_beats_bn256(2048, 3072, 4096, 6, 80, 147));
    CHECK_POLICY(int8_cached_maybe_upgrade_paired_store(NativeM256N384, 2048, 1536, 2048, 4, 80, true) ==
           PairedM128N256);
    CHECK_POLICY(int8_cached_maybe_upgrade_paired_store(NativeM256N256, 4096, 1536, 2048, 8, 80, true) ==
           PairedM128N256);
    CHECK_POLICY(int8_cached_maybe_upgrade_paired_store(NativeM256N256, 2048, 1536, 2048, 8, 80, true) ==
           PairedM256N256);
    CHECK_POLICY(int8_cached_maybe_upgrade_paired_store(NativeM256N384, 16384, 1536, 2048, 4, 80, true) ==
           PairedM256N384);
    CHECK_POLICY(int8_cached_maybe_upgrade_paired_store(NativeM256N256, 8192, 1536, 2048, 4, 80, false) ==
           NativeM256N256);

    // 5. Prefill regime (M >= 512)
    CHECK_POLICY(int8_cached_select_plan_route(4096, 2048, 512, 64, true, 80, dense) == PairedM128N256);
    CHECK_POLICY(int8_cached_select_plan_route(2048, 4096, 1536, 4, true, 80, dense) ==
           PairedM256N384MaskedM4);
    CHECK_POLICY(int8_cached_select_plan_route(2048, 4096, 1536, 4, true, 80, non_dense) ==
           NativeM256N384MaskedM4);
    CHECK_POLICY(int8_cached_select_plan_route(14336, 1536, 2048, 4, true, 80, dense) ==
           PairedM256N384MaskedM4);
    for(auto domain : {dense, dense_fp16})
    {
        CHECK_POLICY(int8_cached_select_plan_route(16384, 1536, 2048, 4, true, 80, domain) ==
               PairedM256N384MaskedM4Lds);
        for(int groups : {4, 6, 8, 12})
            CHECK_POLICY(int8_cached_select_plan_route(8192, 3072, 4096, groups, true, 80, domain) ==
                   (domain.fp16_output ? PairedM256N384MaskedM4Lds : PairedM256N384));
        for(int groups : {6, 8})
            CHECK_POLICY(int8_cached_select_plan_route(16384, 3072, 4096, groups, true, 80, domain) ==
                   (domain.fp16_output ? PairedM256N384MaskedM4Lds : PairedM256N384));
        CHECK_POLICY(int8_cached_select_plan_route(4096, 6144, 7168, 12, true, 80, domain) ==
               (domain.fp16_output ? PairedM256N384MaskedM4Lds : PairedM256N384));
        CHECK_POLICY(int8_cached_select_plan_route(8192, 4608, 5120, 8, true, 80, domain) ==
               (domain.fp16_output ? PairedM256N384MaskedM4Lds : PairedM256N384));
        CHECK_POLICY(int8_cached_select_plan_route(2048, 3072, 4096, 4, true, 80, domain) ==
               PairedM256N256);
        CHECK_POLICY(int8_cached_select_plan_route(2048, 4096, 4096, 8, true, 80, domain) ==
               PairedM256N384MaskedM8);
        for(int m_tail : {4096, 8192, 16384})
            CHECK_POLICY(int8_cached_select_plan_route(m_tail, 4096, 7168, 8, true, 80, domain) ==
                   PairedM256N384MaskedM16);
        CHECK_POLICY(int8_cached_select_plan_route(16384, 4096, 7168, 12, true, 80, domain) ==
               PairedM256N384MaskedM16);
    }
    CHECK_POLICY(int8_cached_select_plan_route(8192, 1536, 2048, 4, true, 80, dense) ==
           PairedM256N384MaskedM8);
    CHECK_POLICY(int8_cached_select_plan_route(16384, 1536, 2048, 8, true, 80, dense) ==
           PairedM256N384);
    CHECK_POLICY(int8_cached_select_plan_route(16384, 1536, 2048, 4, true, 80, non_dense) ==
           NativeM256N384);
    CHECK_POLICY(int8_cached_select_plan_route(16384, 4096, 7168, 8, false, 80, dense) == LegacyRaw);
    CHECK_POLICY(int8_cached_select_plan_route(2048, 4608, 5120, 12, true, 80, non_dense) ==
           NativeM256N384);
    CHECK_POLICY(int8_cached_select_plan_route(2048, 256, 512, 64, true, 80, non_dense) ==
           NativeM128N256);
    CHECK_POLICY(int8_cached_select_plan_route(1024, 256, 512, 64, true, 80, non_dense) ==
           NativeM64N256);

    // 6. Full plan fallback integration
    ck_tile::GroupedGemmProblem small{};
    small.arch        = ck_tile::GroupedGemmArch::gfx936;
    small.layout      = ck_tile::GroupedGemmLayout::nt;
    small.m           = ck_tile::GroupedGemmDimensionSummary::Common(4);
    small.n           = ck_tile::GroupedGemmDimensionSummary::Common(256);
    small.k           = ck_tile::GroupedGemmDimensionSummary::Common(512);
    small.group_count = 64;
    const auto bf     = int8_cached_select_plan(small, 4, 80, dense);
    const auto fp     = int8_cached_select_plan(small, 4, 80, dense_fp16);
    using Instance    = ck_tile::W8A8Int8NtLegacyId;
    CHECK_POLICY(bf.route == RawSmallM16N32K512 && bf.legacy_instance == Instance::int8_nt_small_m_n64_k128);
    CHECK_POLICY(fp.route == RawSmallM16N32K512 && fp.legacy_instance == Instance::int8_nt_small_m_n64_k128);
    CHECK_POLICY(int8_cached_select_plan(small, 4, 80, non_dense).legacy_instance ==
           ck_tile::select_w8a8_int8_nt_legacy_instance(small));
    CHECK_POLICY(int8_cached_select_plan(small, 4, 96, dense).legacy_instance ==
           ck_tile::select_w8a8_int8_nt_legacy_instance(small));
    small.n           = ck_tile::GroupedGemmDimensionSummary::Common(4096);
    small.k           = ck_tile::GroupedGemmDimensionSummary::Common(1024);
    small.group_count = 16;
    CHECK_POLICY(int8_cached_select_plan(small, 4, 80, dense).route == RawSmallM16N32K512);
    CHECK_POLICY(int8_cached_select_plan(small, 4, 80, dense_fp16).route == RawSmallM16N32K512);

    std::cout << "SCALED_TAIL_POLICY_PASS\n";
}
