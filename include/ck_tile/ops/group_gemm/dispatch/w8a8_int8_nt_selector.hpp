// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"

namespace ck_tile {

namespace int8_tuning_config {
constexpr int GFX936_DEFAULT_NUM_CU               = 80;
constexpr unsigned WAVE_EFFICIENCY_RATIO_PCT      = 147u;
constexpr unsigned WAVE_HIGH_OCCUPANCY_RATIO_PCT  = 144u;
constexpr unsigned BATCH_EFFICIENCY_RATIO_PCT     = 146u;
constexpr unsigned HIGH_WAVE_COUNT_THRESHOLD      = 24u;
constexpr unsigned HIGH_BATCH_COUNT_THRESHOLD     = 20u;
} // namespace int8_tuning_config

// Shape envelope used to select vectorized WASP NT routes on gfx936.
inline bool int8_nt_vector_domain(int n, int k)
{
    return n % 256 == 0 && k % 128 == 0 && k >= 512 && k < 16384;
}

// Four-wave cooperative tile requires exact N/64 and K/256 alignment (no bounds checks).
inline bool int8_nt_raw_w4_exact_tile(int n, int k)
{
    constexpr int block_n = 64, block_k = 256;
    return n % block_n == 0 && k % block_k == 0;
}

// Domain constraints shared across cached-weight and device-args callers.
struct Int8NtSelectionDomain
{
    bool native_wasp;
    bool uniform_nonempty;
    bool raw_transposed;
    bool dense_scalar_a;
    bool dense_channel_scales;
    bool fp16_output = false;
    bool contiguous_operands = false;
};

// Compares CU scheduling batches between BN384 and BN256 (both use 1 CTA/CU at 64 KiB LDS).
inline bool int8_nt_bn384_beats_bn256(int m,
                                          int n,
                                          int k,
                                          int groups,
                                          int compute_units,
                                          unsigned ratio_pct,
                                          std::uint64_t min_standard_batches = 0)
{
    if(compute_units <= 0 || m < 2048 || k < 1024)
        return false;
    constexpr std::uint64_t tile_m          = 256;
    constexpr std::uint64_t standard_tile_n = 256;
    constexpr std::uint64_t wide_tile_n     = 384;
    constexpr std::uint64_t m_cluster       = 4;
    const std::uint64_t mt                  = (std::uint64_t(m) + tile_m - 1u) / tile_m;
    const std::uint64_t padded_m            = (mt + m_cluster - 1u) / m_cluster * m_cluster;
    const std::uint64_t old_ctas =
        padded_m * ((std::uint64_t(n) + standard_tile_n - 1u) / standard_tile_n) * groups;
    const std::uint64_t wide_ctas =
        padded_m * ((std::uint64_t(n) + wide_tile_n - 1u) / wide_tile_n) * groups;
    const std::uint64_t standard_batches = (old_ctas + compute_units - 1u) / compute_units;
    const std::uint64_t wide_batches     = (wide_ctas + compute_units - 1u) / compute_units;
    if(standard_batches < min_standard_batches)
        return false;
    const unsigned effective_ratio =
        min_standard_batches == 0 &&
                standard_batches >= int8_tuning_config::HIGH_WAVE_COUNT_THRESHOLD
            ? int8_tuning_config::WAVE_HIGH_OCCUPANCY_RATIO_PCT
            : ratio_pct;
    return standard_batches * 100u >= wide_batches * effective_ratio;
}

// Upgrades standard WASP routes to paired-store epilogues within the measured dense domain.
inline Int8NtInstanceKey select_int8_nt_paired_store(
    Int8NtInstanceKey instance, int m, int n, int k, int groups, int compute_units, bool dense_scalar)
{
    using Instance = Int8NtInstanceKey;
    if(!dense_scalar || compute_units != int8_tuning_config::GFX936_DEFAULT_NUM_CU || m < 2048 ||
       m > 16384 || n < 256 || n > 8192 || k < 512 || k > 8192 || groups < 4 || groups > 224)
        return instance;

    // Narrow N=1536, K=2048 benefits from smaller M128 tiles at low group counts (M <= 8192).
    if((instance == Instance::NativeM256N256 || instance == Instance::NativeM256N384) &&
       n == 1536 && k == 2048 && (groups == 4 || (groups == 8 && m == 4096)) && m <= 8192 &&
       (m & (m - 1)) == 0)
        return Instance::PairedM128N256;

    if(instance == Instance::NativeM256N256)
        return Instance::PairedM256N256;
    if(instance == Instance::NativeM128N256)
        return Instance::PairedM128N256;
    if(instance == Instance::NativeM256N384)
        return Instance::PairedM256N384;
    if(instance == Instance::NativeM256N384MaskedM4)
        return Instance::PairedM256N384MaskedM4;
    if(instance == Instance::NativeM256N384MaskedM8)
        return Instance::PairedM256N384MaskedM8;
    return instance;
}


// Common requirements for W8A8 INT8 NT on gfx936.
constexpr bool is_valid_w8a8_int8_nt_problem(const GroupedGemmProblem& problem)
{
    return problem.arch == GroupedGemmArch::gfx936 && problem.layout == GroupedGemmLayout::nt &&
           problem.group_count > 0 && problem.group_count <= 65535 &&
           problem.n.kind == GroupedGemmDimensionKind::common &&
           problem.k.kind == GroupedGemmDimensionKind::common &&
           problem.k.extent >= 256 && problem.k.extent <= 131056 && problem.k.extent % 16 == 0 &&
           problem.m.extent > 0 && problem.m.extent <= 1048560 &&
           problem.n.extent > 0 && problem.n.extent <= 1048576 && problem.n.extent % 4 == 0;
}

// Base instances cover general shapes and tuned cases that prefer smaller tiles.
constexpr Int8NtInstanceKey select_int8_nt_base_instance(const GroupedGemmProblem& problem)
{
    using Id = Int8NtInstanceKey;
    const auto m = grouped_gemm_selector_m_extent(problem);
    const bool uniform = problem.m.kind == GroupedGemmDimensionKind::common &&
                         problem.n.kind == GroupedGemmDimensionKind::common &&
                         !problem.may_have_empty_groups && !problem.group_lengths_are_ragged;

    if(m <= 16)
    {
        if(!uniform)
            return Id::int8_nt_direct_m16;
        if(problem.k.extent >= 4096)
            return Id::int8_nt_small_m_n32_k512_direct;
        if(problem.k.extent < 1024)
            return Id::int8_nt_small_m_n64_k128;
        return problem.group_count <= 16 ? Id::int8_nt_small_m_n64_k256
                                         : Id::int8_nt_small_m_n128_k256;
    }
    if(m <= 32)
    {
        if(!uniform)
            return Id::int8_nt_m32;
        if(problem.k.extent < 1024 || problem.group_count <= 4)
            return Id::int8_nt_m32_n64_k128;
        const bool wide_tile = m == 32 && problem.n.extent == 4096 &&
                               problem.k.extent == 7168 &&
                               (problem.group_count == 12 || problem.group_count == 24);
        return problem.group_count <= 32 && !wide_tile ? Id::int8_nt_m32_n64_k256
                                                       : Id::int8_nt_m32_n128_k256;
    }
    if(m <= 64)
    {
        if(!uniform)
            return Id::int8_nt_m64;
        const bool full_k256_tile = m % 64 == 0 && problem.n.extent % 128 == 0 &&
                                   problem.k.extent >= 2048 && problem.k.extent % 256 == 0;
        return full_k256_tile ? Id::int8_nt_m64_n128_k256 : Id::int8_nt_m64_n128_k128;
    }
    auto id = Id::int8_nt_m128;
    const bool aligned = uniform && problem.k.extent % 64 == 0 &&
                         m % 128 == 0 && problem.n.extent % 128 == 0;
    if(aligned)
    {
        if(m >= 4096 && (problem.k.extent <= 2048 ||
            (m % 256 == 0 && problem.n.extent % 256 == 0)))
            id = problem.k.extent <= 2048 ? Id::int8_nt_m128_mgroup8
                                          : Id::int8_nt_m256_n256_ngroup;
        else if(problem.k.extent < 2048)
            id = Id::int8_nt_m128_aligned;
        else if(m % 256 == 0 && problem.n.extent % 256 == 0)
            id = Id::int8_nt_m256_n256_aligned;
        else if(problem.n.extent % 256 == 0)
            id = Id::int8_nt_m128_n256_aligned;
    }
    else if(uniform)
        id = m >= 4096 && problem.k.extent < 2048 ? Id::int8_nt_m128_padded_mgroup8
           : problem.k.extent < 2048 ? Id::int8_nt_m128_padded
                                     : Id::int8_nt_m256_n256_padded;
    if(uniform && m >= 256 && m % 256 == 0 && problem.n.extent % 32 == 0 &&
       problem.k.extent % 128 == 0 && problem.k.extent < 16384)
    {
        const auto k = problem.k.extent;
        if((k & (k - 1)) != 0)
            id = (m <= 256 || k < 1024)
                     ? Int8NtInstanceKey::int8_nt_wasp_record1024_a4_transposed
                     : Int8NtInstanceKey::int8_nt_wasp_record1024_a4;
        else
            id = m <= 2048 ? Int8NtInstanceKey::int8_nt_wasp_a4_transposed
                 : k <= 768 ? Int8NtInstanceKey::int8_nt_wasp_a8_transposed
                            : Int8NtInstanceKey::int8_nt_wasp_a4;
    }
    else if(uniform && m >= 128 && m % 128 == 0 && problem.n.extent % 32 == 0 &&
            problem.k.extent % 128 == 0 && problem.k.extent < 16384)
    {
        const auto k = problem.k.extent;
        id           = ((k & (k - 1)) != 0)
                           ? Int8NtInstanceKey::int8_nt_wasp_m128_record1024_a2
                           : Int8NtInstanceKey::int8_nt_wasp_m128_a2;
    }
    return id;
}

namespace int8_selector_detail {

inline bool fits_tuned_dense_domain(int compute_units, const Int8NtSelectionDomain& domain)
{
    return compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU &&
           domain.uniform_nonempty && (domain.dense_channel_scales || domain.contiguous_operands);
}

// Decode regime: M <= 16 (K-parallel split-K for M<=2, narrow cooperative tiles for M<=16).
inline Int8NtInstanceKey select_decode_instance(int m,
                                                int n,
                                                int k,
                                                int groups,
                                                bool vector_nt_domain,
                                                int compute_units,
                                                const Int8NtSelectionDomain& domain)
{
    using Instance = Int8NtInstanceKey;
    if(!domain.uniform_nonempty || compute_units != int8_tuning_config::GFX936_DEFAULT_NUM_CU)
        return Instance::none;

    if(m <= 2 && n % 256 == 0 && k % 128 == 0)
    {
        if((domain.dense_channel_scales || domain.contiguous_operands) && m == 1 && n >= 2048 && n <= 4608 && k >= 4096 &&
           k <= 6144)
            return Instance::KParallelDecode_m1;
        if(n >= 4096 && n <= 6144 && k >= 7168 && k <= 8192 &&
           (groups >= 12 || (groups == 8 && n == 4096 && k == 7168)))
            return m == 2 ? Instance::KParallelDecode_m2 : Instance::KParallelDecode_m1;
    }

    if(m <= 8)
    {
        // Preserve the small-M fallback on the short-K row-scaled shapes where
        // the cooperative tile loses. K=768 is confined to the measured BF16 family.
        const bool prefer_small_m =
            k == 512 || (n == 4096 && k >= 1024 && k <= 1536) ||
            (!domain.fp16_output && n == 2048 && k == 768 && groups == 32);
        if(!domain.dense_scalar_a && domain.contiguous_operands && prefer_small_m)
            return Instance::none;
        if(vector_nt_domain && n % 64 == 0 && k % 256 == 0)
        {
            const bool short_k_coop =
                (domain.dense_channel_scales || domain.contiguous_operands) &&
                ((k == 512 && (groups <= 16 || n <= 256 || m <= 2)) || (k == 768 && groups >= 24) ||
                 (n == 4096 && k >= 1024 && k <= 2048 && groups <= 16));
            const bool long_k_g8 = n == 4096 && (k == 6144 || k == 7168) && groups == 8;
            if(short_k_coop || long_k_g8)
                return Instance::RawSmallM16N32K512;
        }
        return Instance::none;
    }

    // M == 16: aligned 16x32x512 cooperative tile.
    if(m == 16 && n % 32 == 0 && k % 512 == 0)
    {
        if(!domain.fp16_output && !domain.dense_scalar_a && domain.contiguous_operands &&
           n == 6144 && k == 3584)
            return Instance::none;
        if(!domain.dense_scalar_a && domain.contiguous_operands && n >= 1536 && k >= 2048)
            return Instance::RawAlignedM16N32K512;
        if((domain.dense_channel_scales || domain.contiguous_operands) &&
           ((k >= 1024 && k <= 1536) || (k == 2048 && groups >= 24) || (k == 4096 && groups <= 16)))
            return Instance::RawAlignedM16N32K512;
        if(n == 4096 && (k == 6144 || k == 7168) && groups == 8)
            return Instance::RawAlignedM16N32K512;
    }
    return Instance::none;
}

// Small-M regime: M == 32 or M == 64 (4-wave BN64 cooperative vs WASP vs legacy fallback).
inline Int8NtInstanceKey select_small_m_instance(int m,
                                                 int n,
                                                 int k,
                                                 int groups,
                                                 bool vector_nt_domain,
                                                 int compute_units,
                                                 const Int8NtSelectionDomain& domain)
{
    using Instance = Int8NtInstanceKey;
    const bool dense_80cu = fits_tuned_dense_domain(compute_units, domain);

    if(m == 32)
    {
        const bool use_legacy_wide_tile = groups >= 48 && k >= 3072 && k % 2048 != 0;
        const bool contiguous_row_scales =
            !domain.dense_scalar_a && domain.contiguous_operands && n >= 1024 && k >= 1024 &&
            !use_legacy_wide_tile;
        const bool high_group_unaligned = !vector_nt_domain && groups >= 128 &&
                                          k >= 1024 && k <= 2048;
        const bool wide_n_medium_k = vector_nt_domain && k == 2048 && n >= 7168 &&
                                     groups >= 8 && groups <= 128;
        const bool wide_n_long_k = n >= 2048 && n <= 7168 && k >= 3072 && k <= 7168 &&
                                  groups >= 6 && groups <= 32;
        if(dense_80cu && int8_nt_raw_w4_exact_tile(n, k) &&
           (contiguous_row_scales || high_group_unaligned || wide_n_medium_k || wide_n_long_k))
            return Instance::RawM32N64K256W4;
        if(domain.uniform_nonempty && compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU &&
           n == 4096 && k == 8192 && (groups == 64 || groups == 128))
            return Instance::RawM32N64K256W4;

        if(!domain.native_wasp || !vector_nt_domain)
            return Instance::none;
        if(k <= 2048)
            return dense_80cu ? Instance::NativeM32N64 : Instance::none;
        if(k < 3072 || groups > 12)
            return Instance::none;
        return (n >= 4096 && k >= 4096) ? Instance::NativeM32N256 : Instance::NativeM32N64;
    }

    // M == 64
    if(!domain.native_wasp || !vector_nt_domain)
        return Instance::none;
    constexpr int legacy_tile_n = 128;
    const auto legacy_ctas = static_cast<std::int64_t>(groups) * (n / legacy_tile_n);
    const bool thin_second_wave = n % legacy_tile_n == 0 && legacy_ctas > compute_units &&
                                  legacy_ctas <= compute_units + compute_units / 5;
    if(dense_80cu && !domain.dense_scalar_a && domain.contiguous_operands && n >= 1024 && k >= 2048 &&
       !thin_second_wave)
        return Instance::none;
    if(dense_80cu && ((n == 7168 && k >= 2048) || (n >= 4096 && k >= 4096)))
        return Instance::none;
    return (n >= 4096 && k >= 4096 && groups <= 12) ? Instance::NativeM64N256 : Instance::NativeM64N64;
}

// Medium-M regime: M == 128 or M == 256.
inline Int8NtInstanceKey select_medium_m_instance(int m,
                                                  int n,
                                                  int k,
                                                  int groups,
                                                  bool vector_nt_domain,
                                                  int compute_units,
                                                  const Int8NtSelectionDomain& domain)
{
    using Instance = Int8NtInstanceKey;
    if(!domain.native_wasp)
        return Instance::none;

    const bool dense_80cu = fits_tuned_dense_domain(compute_units, domain);

    if(m == 128)
    {
        if(!vector_nt_domain)
            return Instance::none;
        const auto n_tiles = static_cast<std::int64_t>(groups) * (n / 128);
        const bool short_k = k <= 768 && n_tiles >= compute_units;
        const bool low_group_mid_k = k == 1536 && groups <= 12;
        if(dense_80cu && !domain.dense_scalar_a && domain.contiguous_operands && n >= 2048 &&
           (short_k || low_group_mid_k))
            return Instance::PairedM128N256;
        if(dense_80cu && domain.dense_scalar_a && n == 4096 && k == 4096 && groups == 8)
            return Instance::PairedM128N256;
        if(dense_80cu && !domain.dense_scalar_a && n >= 4096 && k >= 4096 &&
           groups >= 8 && groups <= 12)
            return Instance::PairedM128N256;
        if(dense_80cu && !domain.dense_scalar_a && n == 3072 && k >= 4096 && groups <= 4)
            return Instance::PairedM128N256;
        return Instance::NativeM128N128;
    }

    // M == 256. Prefer an original-orientation tile for short K when the
    // activation is not declared scalar. Transposed output uses scalar stores
    // with per-row scales.
    if(vector_nt_domain)
    {
        if(dense_80cu && !domain.dense_scalar_a)
        {
            if(n == 2048 && (k == 512 || k == 768))
                return domain.contiguous_operands ? Instance::PairedM128N256 : Instance::NativeM128N256;
            if(n <= 1536 && k == 2048 && !(n == 1536 && groups == 8))
                return domain.contiguous_operands ? Instance::PairedM128N256 : Instance::NativeM128N256;
            if(n == 3072 && k >= 3072 && groups >= 24)
                return Instance::PairedM256N384;
        }
        if(n == 256 && k == 512)
            return Instance::NativeM64N256;
        if(dense_80cu && n == 3072 && k == 1536 && groups >= 8 && groups <= 64)
            return Instance::PairedM256N384MaskedM4;
        if(dense_80cu && (domain.dense_scalar_a || domain.contiguous_operands))
        {
            if(n == 3072 && k == 4096 && (groups == 8 || groups == 16 || groups == 48))
                return Instance::PairedM256N384;
            if(n == 4096 && k == 7168 && groups == 12)
                return Instance::PairedM256N384;
        }
        if((n == 3072 && k == 1536) || (k == 2048 && (n <= 1024 || (n <= 1536 && groups >= 16))))
            return Instance::NativeM128N128;
    }

    const bool power_of_two_k = (k & (k - 1)) == 0;
    if(vector_nt_domain && dense_80cu && !power_of_two_k && n >= 2048 && n <= 4096 && k >= 768 &&
       k <= 7168 && groups >= 4 && groups <= 48 && !(n == 3072 && k >= 3072) &&
       !(n == 4096 && k >= 6144 && groups == 8))
        return Instance::PairedM128N256;

    if(vector_nt_domain && dense_80cu && !domain.dense_scalar_a &&
       n >= 1536 && k >= 1024 && !(n == 1536 && k == 2048 && groups == 8) &&
       !(n == 3072 && k == 4096) && !(n == 4096 && k >= 6144 && groups == 8))
        return Instance::PairedM128N256;
    if(!domain.raw_transposed)
        return Instance::none;
    return power_of_two_k ? Instance::LinearTransposedRaw : Instance::LinearTransposedRecord1024;
}

// Prefill regime: M >= 512 (mostly M >= 2048). Evaluates geometry tiers cleanly then paired store.
inline Int8NtInstanceKey select_prefill_instance(int m,
                                                 int n,
                                                 int k,
                                                 int groups,
                                                 bool vector_nt_domain,
                                                 int compute_units,
                                                 const Int8NtSelectionDomain& domain)
{
    using Instance = Int8NtInstanceKey;
    if(!domain.native_wasp)
        return Instance::none;

    const bool dense_80cu = fits_tuned_dense_domain(compute_units, domain);

    Int8NtInstanceKey instance = Instance::none;

    // 1. Short-K / narrow-N fast paths.
    if(vector_nt_domain)
    {
        if(n == 256 && k == 512)
            instance = m <= 1024 ? Instance::NativeM64N256 : Instance::NativeM128N256;
        else if(m >= 2048 && n == 2048 && k == 768)
            instance = Instance::NativeM128N256;
        else if(dense_80cu && m >= 2048 && n == 2048 && k == 512 && groups >= 8 && groups <= 64)
            return Instance::PairedM128N256;
        else if(dense_80cu && domain.dense_scalar_a && groups == 4 && n == 1536 && k == 2048 &&
                m >= 14336 && m <= 16384 && m % 2048 == 0)
            return m == 16384 ? Instance::PairedM256N384MaskedM4Lds : Instance::PairedM256N384MaskedM4;
        else if(dense_80cu && n == 1024 && k == 2048 &&
                ((domain.dense_scalar_a && m == 4096 && groups == 8) ||
                 (!domain.dense_scalar_a && m >= 4096 && m <= 8192 &&
                  groups >= 8 && groups <= 16)))
            return Instance::PairedM256N384MaskedM4;
        else if(dense_80cu && domain.dense_scalar_a && m == 8192 && n == 1536 && k == 2048 &&
                groups == 4)
            return Instance::PairedM256N384MaskedM8;
        else if(m >= 8192 && k == 512)
            instance = Instance::NativeM128N256;
        else if(m >= 8192 && k == 768)
            instance = Instance::NativeM128N128;
        else if(m >= 2048 && k == 2048 && n <= 1024)
            instance = Instance::NativeM128N256;
    }

    // 2. General short-K (<1024) and low-N fallback via linear transposed WASP.
    if(instance == Instance::none)
    {
        if(k < 1024 || (k == 2048 && n <= 1024 && (m <= 4096 || groups <= 16)))
        {
            if(!domain.raw_transposed)
                return Instance::none;
            instance = (k & (k - 1)) == 0 ? Instance::LinearTransposedRaw : Instance::LinearTransposedRecord1024;
        }
        else if(!vector_nt_domain)
        {
            return Instance::none;
        }
        else if(domain.raw_transposed && !domain.dense_scalar_a && dense_80cu &&
                !domain.fp16_output && m >= 2048 && m % 32 == 0 && n % 256 == 0 &&
                ((n == 1536 && k == 2048 && m >= 8192) ||
                 (n == 3072 && (k == 1536 || k == 3072 || k == 4096) && m >= 8192) ||
                 (n == 4096 && (k == 1536 || k == 7168) && m >= 16384) ||
                 (n == 7168 && k == 2048 && m >= 16384 && groups == 8) ||
                 (n == 6144 && k == 2048 && m >= 4096 && groups >= 8 && groups <= 16) ||
                 (n == 5120 && k == 2304 && m >= 2048 && groups >= 12) ||
                 (n == 2048 && k == 4096 && m == 4096 && groups == 16)))
        {
            if(m == 8192 && n == 3072 && k == 4096 && groups == 4)
                return Instance::PairedM256N384MaskedM4NoSnake;
            // Alternate the order of effective M tiles for the long-K,
            // 256-row-tail family. Keep the same tile and K-loop.
            if(n == 4096 && k == 7168 && m % 384 == 256)
                return Instance::TransM384N256Snake;
            return Instance::TransM384N256;
        }
        else if(m >= 2048 && m % 256 == 0 && n >= 3072 && n % 384 == 0 && k >= 4096 &&
                dense_80cu &&
                std::int64_t(m / 256) * (n / 384) * groups > 4 * std::int64_t(compute_units))
        {
            // Full-BN384 high-occupancy long-K prefill: BF16 uses MGroup=2, FP16 uses MGroup=4 LDS.
            return domain.fp16_output ? Instance::PairedM256N384MaskedM4Lds : Instance::PairedM256N384;
        }
        else if(compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU && m >= 2048 &&
                m % 256 == 0 && n >= 3584 && n <= 8192 && n % 256 == 0 && n % 384 != 0 &&
                k >= 1024)
        {
            // Partial-BN384 tail: long-K / large-M uses MGroup=8 64B-aligned LDS epilogue.
            if(dense_80cu && ((m >= 4096 && k >= 4096) || k > 4096))
                return Instance::PairedM256N384MaskedM16;
            instance = (k >= 4096 || n % 384 == 128) ? Instance::NativeM256N384MaskedM8
                                                  : Instance::NativeM256N384MaskedM4;
        }
        else
        {
            // Full-BN384 vs BN256 scheduling cost comparison.
            const bool wide_ctas_win =
                int8_nt_bn384_beats_bn256(
                    m, n, k, groups, compute_units, int8_tuning_config::WAVE_EFFICIENCY_RATIO_PCT) ||
                (compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU && m <= 4096 &&
                 m % 256 == 0 && n == 4608 && k == 5120 &&
                 int8_nt_bn384_beats_bn256(m,
                                               n,
                                               k,
                                               groups,
                                               compute_units,
                                               int8_tuning_config::BATCH_EFFICIENCY_RATIO_PCT,
                                               int8_tuning_config::HIGH_BATCH_COUNT_THRESHOLD));
            instance = wide_ctas_win ? Instance::NativeM256N384 : Instance::NativeM256N256;
        }
    }

    return select_int8_nt_paired_store(
        instance, m, n, k, groups, compute_units,
        domain.dense_scalar_a || domain.contiguous_operands);
}

inline Int8NtInstanceKey select_optimized_instance(int m,
                                                   int n,
                                                   int k,
                                                   int groups,
                                                   bool vector_nt_domain,
                                                   int compute_units,
                                                   const Int8NtSelectionDomain& domain)
{
    if(m <= 0 || n <= 0 || k <= 0 || groups <= 0)
        return Int8NtInstanceKey::none;
    if(m <= 16)
        return select_decode_instance(m, n, k, groups, vector_nt_domain, compute_units, domain);
    if(m == 32 || m == 64)
        return select_small_m_instance(m, n, k, groups, vector_nt_domain, compute_units, domain);
    if(m == 128 || m == 256)
        return select_medium_m_instance(m, n, k, groups, vector_nt_domain, compute_units, domain);
    return select_prefill_instance(m, n, k, groups, vector_nt_domain, compute_units, domain);
}

} // namespace int8_selector_detail

inline std::uint32_t select_int8_nt_instance(const GroupedGemmProblem& problem,
                                             int max_m,
                                             int compute_units,
                                             const Int8NtSelectionDomain& domain)
{
    const int n = problem.n.extent;
    const int k = problem.k.extent;
    const auto optimized = int8_selector_detail::select_optimized_instance(
        max_m, n, k, problem.group_count, int8_nt_vector_domain(n, k), compute_units, domain);
    const auto selected = optimized == Int8NtInstanceKey::none
                              ? select_int8_nt_base_instance(problem)
                              : optimized;
    return int8_nt_public_id(selected, domain.fp16_output);
}

} // namespace ck_tile
