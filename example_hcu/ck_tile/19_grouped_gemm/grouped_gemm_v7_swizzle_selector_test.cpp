// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "instances/grouped_gemm_v7_swizzle_policy.hpp"

#include <iostream>
#include <vector>

namespace {

std::pair<std::int32_t, std::int32_t> reference_ck_partitioner(
    std::int32_t tile_id, std::int32_t M0, std::int32_t N0, std::int32_t M01)
{
    if(M0 == 1)
        return {0, tile_id};
    if(N0 == 1)
        return {tile_id, 0};
    const auto idx_M0    = tile_id / N0;
    const auto idx_N0    = tile_id - idx_M0 * N0;
    const auto M0_tmp    = M0 / M01;
    const auto M0_mod    = M0 - M0_tmp * M01;
    const auto M01_adapt = (idx_M0 < M0 - M0_mod) ? M01 : M0_mod;
    const auto idx_M00   = idx_M0 / M01;
    const auto idx_M01   = idx_M0 - idx_M00 * M01;
    const auto local     = idx_N0 + idx_M01 * N0;
    const auto N_out     = local / M01_adapt;
    const auto M_out     = (local - N_out * M01_adapt) + idx_M00 * M01;
    return {M_out, N_out};
}

} // namespace

int main()
{
    using namespace ck_tile;
    using namespace v7_swizzle_launch;

    int checks = 0;
    bool pass  = true;
    auto check = [&](bool ok, const char* why) {
        ++checks;
        if(!ok)
        {
            pass = false;
            std::cerr << why << '\n';
        }
    };

    // 1. Exact equivalence with GemmSpatiallyLocalTilePartitioner when n01=N0, absorb_rem=0.
    for(std::int32_t M0 = 1; M0 <= 24; ++M0)
    {
        for(std::int32_t N0 = 1; N0 <= 20; ++N0)
        {
            for(std::int32_t m01 : {1, 2, 4, 5, 8, 16})
            {
                for(std::int32_t t = 0; t < M0 * N0; ++t)
                {
                    const auto got = map_tile_2d_swizzle(t, M0, N0, m01, N0, 0);
                    const auto ref = reference_ck_partitioner(t, M0, N0, m01);
                    check(got.m == ref.first && got.n == ref.second,
                          "ck partitioner equivalence");
                }
            }
        }
    }

    // 2. Exhaustive bijection over M0=1..64 x N0=1..32 subset + 2D + tail-absorption.
    for(std::int32_t M0 : {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 20, 24, 28, 32, 33, 64})
    {
        for(std::int32_t N0 : {1, 2, 4, 8, 12, 16, 18, 20, 24, 28, 32})
        {
            for(std::int32_t m01 : {1, 2, 5, 7, 8, 10, 12, 16})
            {
                for(std::int32_t n01 :
                    {std::int32_t{4}, std::int32_t{8}, std::int32_t{10}, std::int32_t{16}, N0})
                {
                    for(std::int32_t absorb : {0, 1, 2, 3})
                    {
                        const std::int32_t total = M0 * N0;
                        std::vector<int> seen(static_cast<std::size_t>(total), 0);
                        bool ok = true;
                        for(std::int32_t t = 0; t < total; ++t)
                        {
                            const auto xy         = map_tile_2d_swizzle(t, M0, N0, m01, n01, absorb);
                            const std::int32_t im = xy.m;
                            const std::int32_t jn = xy.n;
                            if(im < 0 || im >= M0 || jn < 0 || jn >= N0)
                            {
                                ok = false;
                                break;
                            }
                            const auto idx = static_cast<std::size_t>(im * N0 + jn);
                            if(++seen[idx] != 1)
                            {
                                ok = false;
                                break;
                            }
                        }
                        check(ok, "2D swizzle bijection");
                    }
                }
            }
        }
    }

    // 3. Zero M0%m01==1 degenerate tail strips on continuous M0 >= 6 across target N/K domains.
    for(std::int64_t m = 1536; m <= 16384; m += 256)
    {
        const std::int32_t M0 = static_cast<std::int32_t>((m + 255) / 256);
        for(auto [n, k] : {std::pair<std::int64_t, std::int64_t>{4096, 7168},
                           std::pair<std::int64_t, std::int64_t>{6144, 7168},
                           std::pair<std::int64_t, std::int64_t>{7168, 3072},
                           std::pair<std::int64_t, std::int64_t>{4096, 6144},
                           std::pair<std::int64_t, std::int64_t>{4096, 1536}})
        {
            const auto spec = select_v7_nn_swizzle_spec(m, n, k, 80);
            check(spec.m01 >= 1 && spec.n01 >= 1 && spec.absorb_rem >= 0, "valid swizzle spec");
            const std::int32_t rem = M0 % spec.m01;
            const bool has_degenerate_1row_tail =
                spec.m01 > 1 && rem == 1 && spec.absorb_rem < 1;
            check(!has_degenerate_1row_tail, "no unabsorbed 1-row M tail");
            const auto packed   = pack_v7_nn_swizzle_spec(spec);
            const auto unpacked = unpack_v7_nn_swizzle_spec(packed);
            check(unpacked.m01 == spec.m01 && unpacked.n01 == spec.n01 &&
                      unpacked.absorb_rem == spec.absorb_rem,
                  "pack/unpack roundtrip");
        }
    }

    // 4. Spec override parser validation.
    {
        V7NnSwizzleSpec parsed{};
        check(parse_v7_nn_swizzle_spec_override("10,8,2", parsed) && parsed.m01 == 10 &&
                  parsed.n01 == 8 && parsed.absorb_rem == 2,
              "parse valid spec");
        check(!parse_v7_nn_swizzle_spec_override("auto", parsed), "ignore auto");
        check(!parse_v7_nn_swizzle_spec_override("0,8,1", parsed), "reject m01=0");
        check(!parse_v7_nn_swizzle_spec_override("8,8", parsed), "reject 2 fields");
        check(!parse_v7_nn_swizzle_spec_override("8,8,1,2", parsed), "reject 4 fields");
        check(!parse_v7_nn_swizzle_spec_override("8,8,33", parsed), "reject absorb>32");
    }

    // 5. Selector contracts & fallbacks.
    GroupedGemmProblem base;
    base.arch        = GroupedGemmArch::gfx936;
    base.data_type   = GroupedGemmDataType::bf16;
    base.layout      = GroupedGemmLayout::nn;
    base.group_count = 12;
    base.m           = GroupedGemmDimensionSummary::Common(4096);
    base.n           = GroupedGemmDimensionSummary::Common(7168);
    base.k           = GroupedGemmDimensionSummary::Common(3072);

    GroupedGemmSelectorPolicy q;
    check(q.enable_bf16_v7_nn_swizzle, "enable_bf16_v7_nn_swizzle defaults to true");
    q.enable_bf16_v7_nn = true;

    // Auto cache routing:
    {
        auto p = base;
        check(select_grouped_gemm_candidate(p, q).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
              "N7168 K3072 -> 7041 NoSLC");
        p.n.extent = 4096;
        p.k.extent = 1536;
        check(select_grouped_gemm_candidate(p, q).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle,
              "N4096 K1536 -> 7040 SLC");
        p.k.extent = 4096;
        check(select_grouped_gemm_candidate(p, q).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle,
              "N4096 K4096 -> 7040 SLC");
        p.k.extent = 6144;
        check(select_grouped_gemm_candidate(p, q).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
              "N4096 K6144 -> 7041 NoSLC");
    }

    // Precedence of explicit CACHE_WALK over swizzle.
    {
        auto q_walk                   = q;
        q_walk.bf16_v7_nn_cache_walk  = 8;
        q_walk.enable_bf16_v7_nn_a_noslc = true;
        check(select_grouped_gemm_candidate(base, q_walk).instance_id ==
                  GroupedGemmInstanceId::v7_bf16_nn_a_noslc_m01_8,
              "explicit cache_walk keeps precedence over swizzle");
    }

    // Fallbacks when contract is violated or M < 512.
    auto fallback = [&](GroupedGemmProblem p, const char* why) {
        auto normal                         = q;
        normal.enable_bf16_v7_nn_swizzle    = false;
        check(select_grouped_gemm_candidate(p, q).instance_id ==
                  select_grouped_gemm_candidate(p, normal).instance_id,
              why);
    };
    {
        auto p = base;
        p.m.extent = 256;
        fallback(p, "M < 512");
    }
    {
        auto p   = base;
        p.m.kind = GroupedGemmDimensionKind::device_lengths_with_capacity;
        fallback(p, "device M");
    }
    {
        auto p   = base;
        p.k.kind = GroupedGemmDimensionKind::device_lengths_with_capacity;
        fallback(p, "device K");
    }
    {
        auto p                     = base;
        p.group_lengths_are_ragged = true;
        fallback(p, "ragged");
    }
    {
        auto p                  = base;
        p.may_have_empty_groups = true;
        fallback(p, "empty");
    }
    for(int n : {1232, 4095, 4097})
    {
        auto p     = base;
        p.n.extent = n;
        fallback(p, "N tail");
    }
    for(int k : {16, 32, 48, 65, 7169})
    {
        auto p     = base;
        p.k.extent = k;
        fallback(p, "K tail");
    }
    for(auto arch : {GroupedGemmArch::gfx938, GroupedGemmArch::gfx946})
    {
        auto p = base;
        p.arch = arch;
        fallback(p, "arch");
    }
    for(auto layout : {GroupedGemmLayout::nt, GroupedGemmLayout::tn})
    {
        auto p   = base;
        p.layout = layout;
        fallback(p, "layout");
    }
    {
        auto p      = base;
        p.data_type = GroupedGemmDataType::fp16;
        fallback(p, "dtype");
    }
    {
        auto p        = base;
        p.group_count = 1025;
        fallback(p, "G bound");
    }
    for(char dim : {'m', 'n', 'k'})
    {
        auto p = base;
        (dim == 'm' ? p.m.extent : dim == 'n' ? p.n.extent : p.k.extent) = std::int64_t{1} << 32;
        fallback(p, "overflow");
    }
    {
        auto q_off              = q;
        q_off.enable_bf16_v7_nn = false;
        check(select_grouped_gemm_candidate(base, q_off).instance_id !=
                  GroupedGemmInstanceId::v7_bf16_nn_swizzle_noslc,
              "master V7 off");
    }
    {
        const auto s1 = v7_swizzle_launch::select_v7_nn_wasp_swizzle_spec(2048, 4096, 80);
        const auto s2 = v7_swizzle_launch::select_v7_nn_wasp_swizzle_spec(2048, 7168, 80);
        const auto s3 = v7_swizzle_launch::select_v7_nn_wasp_swizzle_spec(4096, 7168, 80);
        check(s1.m01 == 5 && s1.n01 == 16 && s1.absorb_rem == 0, "wasp spec 2048x4096");
        check(s2.m01 == 5 && s2.n01 == 14 && s2.absorb_rem == 0, "wasp spec 2048x7168");
        check(s3.m01 == 4 && s3.n01 == 14 && s3.absorb_rem == 0, "wasp spec 4096x7168");
    }

    std::cout << "V7_SWIZZLE_SELECTOR checks=" << checks << " result=" << (pass ? "PASS" : "FAIL")
              << '\n';
    return pass ? 0 : 1;
}
