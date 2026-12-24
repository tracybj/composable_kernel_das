// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"

namespace ck_tile {

namespace int8_tuning_config {
constexpr int GFX936_DEFAULT_NUM_CU = 80;
} // namespace int8_tuning_config

// Vectorized WASP NT alignment envelope on gfx936.
constexpr bool int8_nt_vector_domain(int n, int k)
{
    return n % 256 == 0 && k % 128 == 0 && k >= 512 && k < 16384;
}

// Host-side layout and scale guarantees for the supplied device arguments.
struct Int8NtSelectionDomain
{
    bool native_wasp;
    bool uniform_nonempty;
    bool raw_transposed;
    bool dense_scalar_a;
    bool fp16_output         = false;
    bool contiguous_operands = false;
    bool is_fp8_arch         = false;
};

// Compares CU scheduling batches between BN=384 and BN=256 (both run 1 CTA/CU at 64 KiB LDS).
constexpr bool int8_nt_bn384_beats_bn256(
    int m,
    int n,
    int k,
    int groups,
    int compute_units)
{
    if(compute_units <= 0 || m < 2048 || k < 1024)
        return false;
    constexpr unsigned wave_efficiency_ratio_pct = 147u;
    constexpr std::uint64_t tile_m          = 256;
    constexpr std::uint64_t standard_tile_n = 256;
    constexpr std::uint64_t wide_tile_n     = 384;
    constexpr std::uint64_t m_cluster       = 4;
    const std::uint64_t mt                  = (std::uint64_t(m) + tile_m - 1u) / tile_m;
    const std::uint64_t padded_m            = (mt + m_cluster - 1u) / m_cluster * m_cluster;
    const std::uint64_t standard_ctas =
        padded_m * ((std::uint64_t(n) + standard_tile_n - 1u) / standard_tile_n) * groups;
    const std::uint64_t wide_ctas =
        padded_m * ((std::uint64_t(n) + wide_tile_n - 1u) / wide_tile_n) * groups;
    const std::uint64_t standard_batches = (standard_ctas + compute_units - 1u) / compute_units;
    const std::uint64_t wide_batches     = (wide_ctas + compute_units - 1u) / compute_units;
    return standard_batches * 100u >= wide_batches * wave_efficiency_ratio_pct;
}

// Upgrades standard WASP routes to paired-store epilogues within the dense 80-CU domain.
constexpr Int8NtInstanceKey select_int8_nt_paired_store(Int8NtInstanceKey instance,
                                                        int m,
                                                        int n,
                                                        int k,
                                                        int groups,
                                                        int compute_units,
                                                        bool eligible_scales,
                                                        bool is_fp8_arch = false)
{
    using Instance = Int8NtInstanceKey;
    const bool valid_cu = is_fp8_arch
                              ? (compute_units > 0)
                              : (compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU);
    if(!eligible_scales || !valid_cu ||
       m < 2048 || m > 16384 || n < 256 || n > 8192 || k < 512 || k > 8192 || groups < 4 ||
       groups > 224)
        return instance;

    struct StoreVariant
    {
        Instance native;
        Instance paired;
    };
    constexpr StoreVariant variants[] = {
        {Instance::NativeM256N256, Instance::PairedM256N256},
        {Instance::NativeM128N256, Instance::PairedM128N256},
        {Instance::NativeM256N384, Instance::PairedM256N384},
        {Instance::NativeM256N384MaskedM4, Instance::PairedM256N384MaskedM4},
    };
    for(const auto& v : variants)
        if(instance == v.native)
            return v.paired;
    return instance;
}

// Common problem validity requirements for W8A8 INT8/FP8 NT on gfx936/gfx938/gfx946.
constexpr bool is_valid_w8a8_nt_problem(const GroupedGemmProblem& problem,
                                        W8a8NtDataType dtype = W8a8NtDataType::int8)
{
    const bool arch_ok = dtype == W8a8NtDataType::int8
                             ? (problem.arch == GroupedGemmArch::gfx936)
                             : (problem.arch == GroupedGemmArch::gfx938 ||
                                problem.arch == GroupedGemmArch::gfx946);
    return arch_ok && problem.layout == GroupedGemmLayout::nt &&
           problem.group_count > 0 && problem.group_count <= 65535 &&
           problem.n.kind == GroupedGemmDimensionKind::common &&
           problem.k.kind == GroupedGemmDimensionKind::common &&
           problem.k.extent >= 256 && problem.k.extent <= 131056 && problem.k.extent % 16 == 0 &&
           problem.m.extent > 0 && problem.m.extent <= 1048560 &&
           problem.n.extent > 0 && problem.n.extent <= 1048576 && problem.n.extent % 4 == 0;
}

constexpr bool is_valid_w8a8_int8_nt_problem(const GroupedGemmProblem& problem)
{
    return is_valid_w8a8_nt_problem(problem, W8a8NtDataType::int8);
}

namespace int8_selector_detail {

using Instance = Int8NtInstanceKey;

constexpr bool between(int value, int lower, int upper)
{
    return value >= lower && value <= upper;
}

constexpr bool power_of_two(int value) { return (value & (value - 1)) == 0; }

struct Selection
{
    int m, n, k, groups;
    int compute_units;
    bool vector_aligned;
    const Int8NtSelectionDomain& domain;

    constexpr bool has_80_cu() const
    {
        return domain.is_fp8_arch
                   ? (compute_units > 0)
                   : (compute_units == int8_tuning_config::GFX936_DEFAULT_NUM_CU);
    }
    constexpr bool dense_or_contiguous() const
    {
        return domain.dense_scalar_a || domain.contiguous_operands;
    }
    constexpr bool tuned_dense() const { return has_80_cu() && dense_or_contiguous(); }
};

constexpr Instance select_linear_transposed(const Selection& s)
{
    if(!s.domain.raw_transposed)
        return Instance::none;
    return power_of_two(s.k) ? Instance::LinearTransposedRaw
                             : Instance::LinearTransposedRecord1024;
}

// 1. Decode tier (M <= 16)
constexpr Instance select_decode(const Selection& s)
{
    if(!s.tuned_dense())
        return Instance::none;
    if(s.m <= 2 && s.vector_aligned && (s.m == 1 ? s.k >= 4096 : s.k >= 7168))
        return s.m == 1 ? Instance::KParallelDecode_m1 : Instance::KParallelDecode_m2;
    if(s.m <= 8)
        return s.vector_aligned && s.n == 4096 && s.k >= 6144 && s.groups <= 8
                   ? Instance::RawSmallM16N32K512
                   : Instance::none;
    return s.m == 16 && s.n % 32 == 0 && s.k >= 1024 && s.k % 512 == 0
               ? Instance::RawAlignedM16N32K512
               : Instance::none;
}

// 2. Medium-M tier (M == 256)
constexpr Instance select_m256(const Selection& s)
{
    if(!s.domain.native_wasp)
        return Instance::none;
    if(!s.vector_aligned || !s.tuned_dense())
        return select_linear_transposed(s);

    if(s.n >= 3072 && s.k >= 3072)
    {
        const int ctas_384 = ((s.n + 383) / 384) * s.groups;
        return (ctas_384 >= 128 || between(ctas_384, 64, s.compute_units))
                   ? Instance::PairedM256N384
                   : select_linear_transposed(s);
    }

    const int ctas_128 = 2 * ((s.n + 255) / 256) * s.groups;
    return between(ctas_128, s.compute_units + 1, s.compute_units + 16)
               ? select_linear_transposed(s)
               : Instance::PairedM128N256;
}

// 3. Prefill tier (M >= 512)
constexpr Instance select_large_m(const Selection& s)
{
    if(!s.domain.native_wasp)
        return Instance::none;
    if(!s.vector_aligned)
        return s.k < 1024 ? select_linear_transposed(s) : Instance::none;

    const bool tuned = s.tuned_dense();
    if(tuned && !s.domain.dense_scalar_a && between(s.m, 4096, 8192) &&
       between(s.groups, 8, 16))
    {
        // Narrow N still benefits from the masked wide tile with per-row A scales.
        if(s.n == 1024 && s.k == 2048)
            return Instance::PairedM256N384MaskedM4;

        // On narrow output panels, a 256-row M tail favors the transposed M384 tile.
        if(!s.domain.fp16_output && s.domain.raw_transposed &&
           between(s.n, 1536, 2048) && s.k == 4096 && s.m % 384 == 256)
            return Instance::TransM384N256;
    }

    // Short-K or narrow-N: smaller M128xN256 tiles expose more concurrent output CTAs.
    if(s.k <= 768 || (s.k <= 2048 && s.n <= 1024))
        return s.m <= 1024 && s.n == 256 ? Instance::NativeM64N256 : Instance::NativeM128N256;

    // Large-M BF16 logical-transpose M384xN256 tiles reuse weight stripes across output rows.
    if(tuned && !s.domain.fp16_output && s.domain.raw_transposed && s.m >= 8192 && s.m % 32 == 0)
    {
        if(s.n % 384 == 0 && s.k <= 4096)
            return (s.m == 8192 && s.n == 3072 && s.k == 4096 && s.groups == 4)
                       ? Instance::PairedM256N384MaskedM4NoSnake
                       : Instance::TransM384N256;
        if(s.m % 384 == 256 && s.n == 4096 && s.k >= 7168)
            return Instance::TransM384N256Snake;
    }

    // Wide M256xN384 (masked tail or full tile) vs standard M256xN256.
    constexpr int WideN = 384;
    const bool wide_m   = s.m >= 2048 && s.m % 256 == 0;
    const bool full_n   = s.n % WideN == 0;
    if(wide_m && !full_n && between(s.n, 3584, 8192) && s.k >= 1024 && s.has_80_cu())
        return tuned && s.k >= 4096 ? Instance::PairedM256N384MaskedM16
                                    : Instance::NativeM256N384MaskedM4;

    if(wide_m && full_n && s.n >= 3072 && s.k >= 4096 && tuned &&
       std::int64_t(s.m / 256) * (s.n / WideN) * s.groups > 4 * std::int64_t(s.compute_units))
        return s.domain.fp16_output ? Instance::PairedM256N384MaskedM4Lds
                                    : Instance::PairedM256N384;

    return int8_nt_bn384_beats_bn256(s.m, s.n, s.k, s.groups, s.compute_units)
               ? Instance::NativeM256N384
               : Instance::NativeM256N256;
}

constexpr Instance select_optimized_instance(int m,
                                             int n,
                                             int k,
                                             int groups,
                                             bool vector_aligned,
                                             int compute_units,
                                             const Int8NtSelectionDomain& domain)
{
    if(!domain.uniform_nonempty || m <= 0 || n <= 0 || k <= 0 || groups <= 0)
        return Instance::none;

    const Selection s{m, n, k, groups, compute_units, vector_aligned, domain};
    if(m <= 16)
        return select_decode(s);
    if(m == 32)
    {
        if(s.tuned_dense() && n >= 1024 && n % 64 == 0 && k >= 1024 && k % 256 == 0)
            return Instance::RawM32N64K256W4;
        return s.tuned_dense() && domain.native_wasp && vector_aligned && k < 1024
                   ? Instance::NativeM32N64
                   : Instance::none;
    }
    if(m == 64)
        return domain.native_wasp && vector_aligned && k < 2048 ? Instance::NativeM64N64
                                                                : Instance::none;
    if(m == 128)
    {
        if(!domain.native_wasp || !vector_aligned)
            return Instance::none;
        const bool prefer_paired =
            (n >= 2048 && k <= 768) || (n >= 3072 && k >= 4096 && groups <= 12);
        return s.tuned_dense() && prefer_paired ? Instance::PairedM128N256
                                                : Instance::NativeM128N128;
    }
    if(m == 256)
        return select_m256(s);

    return select_int8_nt_paired_store(
        select_large_m(s), m, n, k, groups, compute_units, s.dense_or_contiguous(), domain.is_fp8_arch);
}

} // namespace int8_selector_detail

// Base fallback selection covering ragged, non-80-CU, strided, and unaligned problems.
constexpr Int8NtInstanceKey select_int8_nt_base_instance(const GroupedGemmProblem& problem,
                                                         bool dense_or_contiguous = true)
{
    using Instance    = Int8NtInstanceKey;
    const auto m      = grouped_gemm_selector_m_extent(problem);
    const int n       = problem.n.extent;
    const int k       = problem.k.extent;
    const int groups  = problem.group_count;
    const bool uniform = problem.m.kind == GroupedGemmDimensionKind::common &&
                         problem.n.kind == GroupedGemmDimensionKind::common &&
                         !problem.may_have_empty_groups && !problem.group_lengths_are_ragged;
    if(!uniform)
    {
        if(m <= 16)
            return Instance::int8_nt_direct_m16;
        if(m <= 32)
            return Instance::int8_nt_m32;
        return m <= 64 ? Instance::int8_nt_m64 : Instance::int8_nt_m128;
    }
    if(m <= 16)
    {
        if(k >= 4096)
            return Instance::int8_nt_small_m_n32_k512_direct;
        if(k < 1024)
            return Instance::int8_nt_small_m_n64_k128;
        return groups <= 16 ? Instance::int8_nt_small_m_n64_k256
                            : Instance::int8_nt_small_m_n128_k256;
    }
    if(m <= 32)
    {
        if(k < 1024 || groups <= 4)
            return Instance::int8_nt_m32_n64_k128;
        return groups <= 32 ? Instance::int8_nt_m32_n64_k256 : Instance::int8_nt_m32_n128_k256;
    }
    if(m <= 64)
    {
        const bool full_k256_tile =
            dense_or_contiguous && m % 64 == 0 && n % 128 == 0 && k >= 2048 && k % 256 == 0;
        return full_k256_tile ? Instance::int8_nt_m64_n128_k256 : Instance::int8_nt_m64_n128_k128;
    }

    const bool power_of_two_k = int8_selector_detail::power_of_two(k);
    if(m % 128 == 0 && n % 32 == 0 && k % 128 == 0 && k < 16384)
    {
        if(m >= 256 && m % 256 == 0)
        {
            if(!power_of_two_k)
                return m <= 256 || k < 1024 ? Instance::int8_nt_wasp_record1024_a4_transposed
                                            : Instance::int8_nt_wasp_record1024_a4;
            if(m <= 2048 || k <= 768)
                return m <= 2048 ? Instance::int8_nt_wasp_a4_transposed
                                 : Instance::int8_nt_wasp_a8_transposed;
            return Instance::int8_nt_wasp_a4;
        }
        return power_of_two_k ? Instance::int8_nt_wasp_m128_a2
                              : Instance::int8_nt_wasp_m128_record1024_a2;
    }

    if(!dense_or_contiguous || m % 128 != 0 || n % 128 != 0 || k % 64 != 0)
    {
        if(k >= 2048)
            return Instance::int8_nt_m256_n256_padded;
        return m >= 4096 ? Instance::int8_nt_m128_padded_mgroup8 : Instance::int8_nt_m128_padded;
    }
    const bool wide = m % 256 == 0 && n % 256 == 0;
    if(m >= 4096 && (k <= 2048 || wide))
        return k <= 2048 ? Instance::int8_nt_m128_mgroup8 : Instance::int8_nt_m256_n256_ngroup;
    if(k < 2048)
        return Instance::int8_nt_m128_aligned;
    if(wide)
        return Instance::int8_nt_m256_n256_aligned;
    return n % 256 == 0 ? Instance::int8_nt_m128_n256_aligned : Instance::int8_nt_m128;
}

namespace int8_selector_detail {

// Measured on 64-CU gfx938 with uniform E4M3 row/column-scaled inputs.
// The v2 NT entry point has already checked k_batch == 1.
constexpr Instance select_gfx938_e4m3_nt(const GroupedGemmProblem& problem,
                                          int m,
                                          int compute_units,
                                          const Int8NtSelectionDomain& domain,
                                          W8a8NtDataType dtype)
{
    if(dtype != W8a8NtDataType::fp8_e4m3 || problem.arch != GroupedGemmArch::gfx938 ||
       compute_units != 64 || !domain.is_fp8_arch || domain.fp16_output ||
       domain.dense_scalar_a || !domain.uniform_nonempty || !domain.contiguous_operands ||
       !domain.raw_transposed || problem.m.kind != GroupedGemmDimensionKind::common ||
       problem.m.extent != m || problem.may_have_empty_groups || problem.group_lengths_are_ragged ||
       !is_valid_w8a8_nt_problem(problem, dtype))
        return Instance::none;

    const int n = problem.n.extent;
    const int k = problem.k.extent;
    const int g = problem.group_count;
    if(n < 256 || n > 8192 || k < 512 || k > 8192)
        return Instance::none;

    const int columns = n * g;
    if(m <= 16 && m > 0 && n % 16 == 0 && k % 16 == 0)
    {
        if(m == 1 && k >= 7168 && int8_nt_vector_domain(n, k))
            return Instance::KParallelDecode_m1;
        if(k > 1024 && k < 1280)
            return m > 4 ? Instance::Fp8VPref5M16N64K256Masked
                         : Instance::Fp8VPref4M16N64K256Masked;
        if(k % 256 != 0)
            return Instance::Fp8VPrefM16N64K256Masked;
        // Keep the old small-grid paths when extra LDS barriers cost more
        // than the transposed store saves.
        const int blocks = columns / 64;
        if((m > 8 && blocks <= 4 * compute_units) ||
           (m > 4 && blocks == 4 * compute_units && k >= 2048))
            return Instance::none;
        // With a long grid, keeping two groups of vector loads in
        // flight hides more of the short K-loop startup cost.
        if(m >= 8 && n % 64 == 0 && (k % 512 == 0 || k >= 1536) && blocks >= 8 * compute_units &&
           (blocks <= 32 * compute_units || k <= 2048 ||
            (k <= 4096 && blocks <= 256 * compute_units)))
            return Instance::Fp8VPref2M16N64K256Slc;
        if(n % 64 != 0 || blocks >= 8 * compute_units)
            return Instance::Fp8VPrefM16N64K256Slc;
        return Instance::Fp8DirectM16N64K256Slc;
    }

    // Partial N tiles need masked scales and stores. On a short K
    // tail the mixed kernel can also mask the last A and B vectors.
    const bool short_tail = k > 1024 && k < 1280 && k % 128 != 0 && n % 256 == 0;
    const bool narrow_n   = n % 16 == 0 && n % 256 != 0 && k == 1536;
    if(short_tail || narrow_n)
    {
        if(m == 32)
            return short_tail ? Instance::Fp8VPref3M32N64K256Masked
                              : Instance::Fp8MixedM32N64K256MaskedN;
        if(m == 64)
            return short_tail ? Instance::Fp8MixedM64N128K256MaskedK
                              : Instance::Fp8MixedM64N128K256MaskedN;
        if(m == 128)
            return short_tail ? Instance::Fp8MixedM128N256K256MaskedK
                              : Instance::Fp8MixedM128N256K256MaskedN;
    }
    if(!int8_nt_vector_domain(n, k))
        return Instance::none;

    if(!domain.native_wasp)
        return Instance::none;
    if(m == 32)
    {
        // With 16 columns per wave, double-buffer the shared A panel
        // while each wave keeps its B fragments in registers.
        if(k == 512 || k == 768)
            return Instance::Fp8MixedM32N64K256Slc;
        // Short, fixed K loops avoid the generic drain on long grids.
        // For K2048 the third stage only pays off at intermediate sizes.
        if(k == 1024 && columns >= 4096 * compute_units)
            return Instance::Fp8MixedM32N128K512x2;
        if(k == 1536 && columns >= 512 * compute_units)
            return Instance::Fp8MixedM32N64K256x6;
        if(k == 2048 && columns >= 896 * compute_units && columns <= 3072 * compute_units)
            return Instance::Fp8MixedM32N64K256Triple;
        if(k == 1536 || (k == 2048 && columns < 512 * compute_units))
            return Instance::Fp8MixedM32N64K256Slc;
        if(k == 1024 || k == 2048)
        {
            if(k == 1024 || columns < 1536 * compute_units)
                return Instance::Fp8MixedM32N128K512Slc;
            return columns <= 4096 * compute_units ? Instance::Fp8MixedM32N128K512
                                                  : Instance::Fp8MixedM32N128K512DeferA;
        }
        // A 96-column block can amortize the second prefetch slot on
        // long grids. For shorter grids prefer complete consumer stripes.
        if(k >= 3072 && k % 256 == 0 &&
           (columns >= 1024 * compute_units || (n % 96 == 0 && k <= 4096)))
        {
            if(k % 512 == 0 && columns <= 16384 * compute_units)
                return Instance::Fp8VPref2M32N96K256;
            return Instance::Fp8VPrefM32N96K256;
        }
    }
    if(m == 64)
    {
        if(k == 1024 && columns >= 1024 * compute_units)
            return Instance::Fp8MixedM64N128K256x4;
        if(k <= 2048 && (k % 512 == 0 || k == 768))
        {
            if(k <= 1024 || columns <= 2048 * compute_units)
                return Instance::Fp8MixedM64N128K256Slc;
            return Instance::Fp8MixedM64N128K256;
        }
        // Keep the old partial-wave path when the wide tile leaves
        // a short tail. On long K, use narrower stripes to hide latency.
        const int grid = columns / 256;
        if(k == 3072 && grid == 3 * compute_units / 2)
            return Instance::Fp8MixedM64N128K256Batch2;
        if(k == 4096 && grid >= 2 * compute_units && grid <= 4 * compute_units &&
           grid % compute_units == 0)
            return Instance::Fp8MixedM64N256K256Triple;
        if(k % 256 == 0 &&
           ((k >= 3072 && k <= 3584 && grid >= 3 * compute_units) ||
            (k >= 6144 && grid >= 2 * compute_units && grid <= 4 * compute_units)))
            return Instance::Fp8MixedM64N128K256Triple;
        if(k >= 3072 && n % 384 == 0 && columns > 256 * compute_units &&
           columns < 384 * compute_units)
            return Instance::Fp8PairedM64N384Slc;
    }
    if(m == 128)
    {
        const int tiles = g * (n / 256);
        // Limit the number of live A fragments by reading four at
        // a time. Use more waves per block for long K loops.
        if(k >= 6144 && k % 256 == 0 && tiles >= 2 * compute_units)
            return Instance::Fp8MixedM128N256K256W16;
        if((k == 2048 && tiles >= 4 * compute_units) ||
           (k >= 3072 && k <= 4096 && k % 256 == 0 &&
            (tiles >= 3 * compute_units || tiles == 2 * compute_units)))
            return Instance::Fp8MixedM128N256K256W8;
        // Use one CTA wave for the short 384-column grid. For an
        // underfilled grid of 192-column blocks, retain the narrow tile.
        if(k >= 1024 && n % 384 == 0)
        {
            if(columns > 256 * compute_units && columns <= 384 * compute_units)
                return Instance::Fp8PairedM128N384;
            if(columns < 768 * compute_units && (columns / 192) % compute_units == 0 &&
               tiles % compute_units != 0)
                return Instance::Fp8PairedM128N192Slc;
        }
        if(k <= 1024 || (k <= 2048 && tiles >= compute_units))
            return Instance::Fp8PairedM128N256Prefetch;
        if(k >= 6144 && tiles >= compute_units && tiles % compute_units == 0)
            return Instance::Fp8PairedM128N256;
        if(k == 2048 && tiles * 4 == 3 * compute_units)
            return Instance::PairedM128N256Decode;
        if(((k >= 3072 && k <= 3584) || k >= 6144) && tiles >= 2 * compute_units)
            return Instance::PairedM128N256;
    }
    if(m >= 2048 && m % 256 == 0 && n >= 1024 && g >= 4)
    {
        // Pair columns in the original orientation when a short grid
        // would leave the last 384-row tile mostly empty.
        if(k <= 2048 && ((n == 1024 && (m == 2048 || (m == 4096 && g <= 8))) ||
                         (m == 2048 && n >= 4096 && n % 384 != 0 && g <= 6)))
            return Instance::Fp8PairedM256N256Prefetch;
        if(n % 384 == 0 && (m == 2048 || m == 8192 || k >= 3072 ||
                           (n <= 1536 && g <= 32) || (n <= 3072 && g <= 6)))
            return Instance::Fp8PairedM256N384G1;
        if(m == 2048 && n >= 4096 && k >= 4096 && g <= 16)
            return Instance::Fp8PairedM256N384G1;
        if(m >= 8192 && k <= 2048 && (n % 384 != 0 || m >= 16384))
            return Instance::Fp8TransM384N256SnakeSlcA;
        return Instance::Fp8TransM384N256SnakeG4;
    }
    return Instance::none;
}

constexpr Instance select_fp8_nt_instance(const GroupedGemmProblem& problem,
                                          int m,
                                          int compute_units,
                                          const Int8NtSelectionDomain& domain,
                                          W8a8NtDataType dtype = W8a8NtDataType::int8)
{
    const auto tuned = select_gfx938_e4m3_nt(problem, m, compute_units, domain, dtype);
    if(tuned != Instance::none)
        return tuned;

    const int n      = problem.n.extent;
    const int k      = problem.k.extent;
    const int groups = problem.group_count;
    const bool uniform = problem.m.kind == GroupedGemmDimensionKind::common &&
                         problem.n.kind == GroupedGemmDimensionKind::common &&
                         !problem.may_have_empty_groups && !problem.group_lengths_are_ragged;
    const bool dense_or_contiguous = domain.dense_scalar_a || domain.contiguous_operands;
    const bool vector_aligned      = int8_nt_vector_domain(n, k);
    const int cu                   = compute_units > 0 ? compute_units : 64;

    if(!uniform || !domain.uniform_nonempty || m <= 0 || n <= 0 || k <= 0 || groups <= 0)
        return select_int8_nt_base_instance(problem, dense_or_contiguous);

    // 1. Tiny decode (M <= 8)
    if(m <= 8)
    {
        if(dense_or_contiguous && m == 1 && vector_aligned &&
           (k >= 8192 || (k >= 4096 && groups * ((n + 63) / 64) < 192)))
            return Instance::KParallelDecode_m1;
        const int ctas_n64 = groups * ((n + 63) / 64);
        if(k == 512 && m > 1 && n % 64 == 0 && ctas_n64 >= 2048)
            return Instance::int8_nt_small_m_n64_k128;
        if(dense_or_contiguous && n % 4 == 0)
        {
            if(k < 1024 && k >= 128 && k % 128 == 0 && (ctas_n64 >= 256 || k == 512))
                return Instance::VPrefLdsM16N64K128;
            if(k < 1024 && k >= 16)
                return Instance::VPrefLdsM16N32K256;
            if(ctas_n64 == 256 && k <= 2048 && k % 128 == 0)
                return Instance::VPrefLdsM16N64K128;
            if(k == 1232 || ctas_n64 < 2 * cu)
                return Instance::VPrefLdsM16N32K256;
            if(k >= 16)
                return Instance::DirectLdsM16N64K256;
        }
        if(n % 64 == 0 && k % 128 == 0)
            return Instance::int8_nt_small_m_n64_k128;
        return Instance::int8_nt_direct_m16;
    }

    // 2. M == 16
    if(m <= 16)
    {
        const int ctas_n64 = groups * ((n + 63) / 64);
        if(k == 512 && n % 64 == 0 && ctas_n64 >= 2048)
            return Instance::int8_nt_small_m_n64_k128;
        if(dense_or_contiguous && n % 4 == 0)
        {
            if(k == 512 || (k < 1024 && k >= 128 && k % 128 == 0 && ctas_n64 >= 256))
                return Instance::VPrefLdsM16N64K128;
            if(m == 16 && k >= 1536 && k <= 2048 && k % 256 == 0 && n % 32 == 0 &&
               (ctas_n64 < 2 * cu || (groups * n == 16384 && n != 1536 && n != 3072)))
                return Instance::RawM16N32K256W2;
            if(k == 1232 || ctas_n64 < 2 * cu)
                return Instance::VPrefLdsM16N32K256;
            if(k >= 16)
                return Instance::DirectLdsM16N64K256;
        }
        if(dense_or_contiguous && k >= 2048 && k % 512 == 0 && n % 32 == 0)
            return Instance::RawAlignedM16N32K512;
        if(n % 64 == 0 && k % 128 == 0 && k < 2048)
            return Instance::int8_nt_small_m_n64_k128;
        return Instance::int8_nt_direct_m16;
    }

    // 3. M == 32
    if(m <= 32)
    {
        if(!vector_aligned)
        {
            if(m == 32 && k == 1232 && dense_or_contiguous && n % 64 == 0)
                return Instance::VPrefLdsM32N64K128;
            if(m == 32 && domain.contiguous_operands && !domain.fp16_output &&
               domain.raw_transposed && n % 16 == 0 && k % 16 == 0 && k >= 512 && k < 16384)
                return Instance::TransM32N128;
        }
        if(m == 32 && dense_or_contiguous)
        {
            const int ctas_n64 = groups * ((n + 63) / 64);
            if(k < 1024)
            {
                if(n == 256 && k % 128 == 0)
                    return Instance::RawM32N64K128W4;
                if(k == 768 && ctas_n64 <= 128 && n % 64 == 0)
                    return Instance::RawM32N64K256W4;
                if(domain.native_wasp && vector_aligned)
                    return Instance::NativeM32N64;
            }
            if(k == 1024)
            {
                if(groups >= 64 && n >= 4096 && n % 64 == 0)
                    return Instance::RawM32N64K256W4;
                if(domain.native_wasp && vector_aligned)
                    return Instance::NativeM32N64;
            }
            if(n == 1536 && k >= 2048 && k % 128 == 0 && groups >= 8 && ctas_n64 < 256)
                return Instance::RawM32N64K128W4;
            if(n >= 1024 && n % 64 == 0 && k >= 1024 && k % 256 == 0)
                return Instance::RawM32N64K256W4;
        }
        if(m == 32 && domain.contiguous_operands && !domain.fp16_output && domain.raw_transposed &&
           n % 16 == 0 && k % 16 == 0 && k >= 512 && k < 16384)
            return Instance::TransM32N128;
        if(m == 32 && dense_or_contiguous && domain.native_wasp && vector_aligned && k < 1024)
            return Instance::NativeM32N64;
        return Instance::int8_nt_m32_n64_k128;
    }

    // 4. M == 64
    if(m <= 64)
    {
        if(!vector_aligned && m == 64 && domain.contiguous_operands && !domain.fp16_output &&
           domain.raw_transposed && n % 16 == 0 && k % 16 == 0 && k >= 512 && k < 16384)
            return Instance::TransM64N128;
        if(m == 64 && dense_or_contiguous && vector_aligned)
        {
            if(!domain.fp16_output && k >= 3072 && n % 4 == 0)
            {
                const int ctas_192 = groups * ((n + 191) / 192);
                if((ctas_192 < 2 * cu && (ctas_192 % cu) != 0) ||
                   (k == 3072 && n >= 7168 && n % 192 != 0 && groups <= 16))
                    return Instance::VPrefLdsM64N64K256;
                return Instance::VPrefLdsM64N192K256;
            }
            if(k == 2048)
            {
                if(!domain.fp16_output && n % 192 == 0 && groups * (n / 192) >= 512)
                    return Instance::VPrefLdsM64N192K256;
                if(domain.native_wasp && n <= 1536 && groups <= 4)
                    return Instance::NativeM32N64;
                if(domain.native_wasp && n == 1536 && groups <= 16)
                    return Instance::NativeM64N256;
                if(domain.native_wasp && n >= 7168 && groups <= 8)
                    return Instance::NativeM64N64;
                if(!domain.fp16_output && domain.raw_transposed)
                    return Instance::TransM64N128;
            }
            if(k == 1536 && domain.native_wasp)
            {
                if(groups >= 24 && n >= 3072)
                    return Instance::NativeM64N64;
                if(n >= 2048 && groups >= 12)
                    return Instance::NativeM64N256;
                if(n >= 4096 && groups >= 16)
                    return Instance::NativeM64N64;
            }
            if(k == 1024 && domain.native_wasp)
            {
                if(groups >= 64 && n >= 4096)
                    return Instance::NativeM64N64;
                if(n >= 4096 && groups >= 16)
                    return Instance::NativeM64N256;
            }
            if(k < 1024)
            {
                if(domain.native_wasp && groups * (n / 256) >= 256)
                    return Instance::NativeM64N256;
                if(!domain.fp16_output && k == 768 && groups * (n / 128) < 128)
                    return Instance::VPrefLdsM64N128K256;
            }
            if(!domain.fp16_output && domain.raw_transposed)
                return Instance::TransM64N128;
            if(domain.native_wasp)
                return (n >= 4096 && groups >= 16) ? Instance::NativeM64N256 : Instance::NativeM64N64;
        }
        if(dense_or_contiguous && m % 64 == 0 && n % 128 == 0 && k >= 2048 && k % 256 == 0)
            return Instance::int8_nt_m64_n128_k256;
        return Instance::int8_nt_m64_n128_k128;
    }

    // 5. M == 128
    if(m <= 128)
    {
        if(m == 128 && domain.contiguous_operands && !domain.fp16_output && domain.raw_transposed &&
           !vector_aligned && n % 16 == 0 && k % 16 == 0 && k >= 512 && k < 16384)
            return Instance::TransM128N128;
        if(m == 128 && domain.native_wasp && vector_aligned)
        {
            if(!domain.fp16_output && domain.raw_transposed && k >= 3072 && n >= 2048 &&
               !(groups <= 8 && k < 6144))
                return Instance::TransM384N256Snake;
            if(!domain.fp16_output && domain.raw_transposed && domain.contiguous_operands &&
               k < 16384 &&
               ((groups >= 32 && k >= 4096) || (groups >= 64 && n >= 2048 && k >= 2048) ||
                (groups <= 8 && n <= 1536 && k >= 2048)))
                return Instance::TransM128N128;
            if(groups <= 8 && n <= 1536 && k >= 2048)
                return Instance::NativeM128N128;
            if(dense_or_contiguous && n >= 2048 && ((k == 2048) || (k == 512 && groups >= 64)))
                return Instance::PairedM128N256;
            return dense_or_contiguous ? Instance::PairedM128N256Decode : Instance::NativeM128N128;
        }
        return select_int8_nt_base_instance(problem, dense_or_contiguous);
    }

    // 6. M == 256
    if(m <= 256)
    {
        if(m == 256 && domain.contiguous_operands && !domain.fp16_output &&
           domain.raw_transposed && !vector_aligned && n % 16 == 0 && k % 128 == 0 &&
           k >= 512 && k < 16384)
            return Instance::TransM384N256;
        if(m == 256 && domain.native_wasp && vector_aligned && dense_or_contiguous)
        {
            const int ctas_256 = groups * ((n + 255) / 256);
            const int ctas_384 = groups * ((n + 383) / 384);
            if(n == 256 || (ctas_256 < cu && !(domain.raw_transposed && n >= 3072 && k >= 2048)))
                return Instance::PairedM128N256;
            if(k <= 1536 &&
               ((n % 384 == 0 && ctas_384 >= cu) || (n == 4096 && (groups == 16 || groups >= 32))))
                return k == 512 ? Instance::PairedM256N384 : Instance::PairedM256N384MaskedM4;
            if(n % 384 == 0 && k >= 1536 && (ctas_384 >= cu || (n >= 3072 && groups >= 6)))
                return (k == 2048 && n == 3072 && groups == 16) ? Instance::PairedM256N384MaskedM4
                                                                  : Instance::PairedM256N384;
            if(n >= 7168 && groups >= 12)
                return Instance::PairedM256N384;
            if(domain.raw_transposed && (k >= 2048 || (n >= 4096 && groups >= 8)))
                return (k < 2048 || power_of_two(k)) ? Instance::LinearTransposedRaw
                                                     : Instance::LinearTransposedRecord1024;
            return Instance::PairedM128N256;
        }
        return select_int8_nt_base_instance(problem, dense_or_contiguous);
    }

    // 7. Prefill (M > 256)
    if(domain.contiguous_operands && !domain.fp16_output && domain.raw_transposed &&
       !vector_aligned && m >= 2048 && m % 32 == 0 && n % 16 == 0 && k % 128 == 0 &&
       k >= 512 && k < 16384)
        return Instance::TransM384N256Snake;
    if(domain.native_wasp && vector_aligned && dense_or_contiguous)
    {
        if(!domain.fp16_output && domain.raw_transposed && m >= 2048 && m % 32 == 0)
        {
            if(m == 2048)
            {
                if(n == 1024 && k <= 2048)
                    return Instance::PairedM256N256;
                if(n == 1536 && k == 2048 && groups <= 8)
                    return Instance::PairedM256N384MaskedM4;
                if((n >= 3072 && n % 384 == 0 && k >= 1536) ||
                   (n == 1536 && k >= 1536 && k <= 2048) ||
                   (n >= 4096 && k >= 4096 && groups <= 32))
                    return Instance::PairedM256N384;
                return Instance::TransM384N256;
            }
            if(m == 4096)
            {
                if(n % 384 == 0 && ((n <= 3072 && groups <= 32 && k >= 2048) || k >= 4096))
                    return Instance::PairedM256N384;
                if(n == 1536 && k <= 2048 && groups <= 8)
                    return Instance::PairedM256N384;
                if(k >= 4096)
                    return Instance::TransM384N256Snake;
                return Instance::TransM384N256;
            }
            if(n == 1536 && k <= 2048 && groups <= 8)
                return Instance::PairedM256N384;
            if(k >= 4096 && !(m == 8192 && n == 6144 && k == 4096))
                return Instance::TransM384N256Snake;
            return Instance::TransM384N256;
        }
    }

    const Selection s{m, n, k, groups, compute_units, vector_aligned, domain};
    const auto optimized = select_int8_nt_paired_store(
        select_large_m(s), m, n, k, groups, compute_units, dense_or_contiguous, true);
    return optimized == Instance::none ? select_int8_nt_base_instance(problem, dense_or_contiguous)
                                       : optimized;
}

} // namespace int8_selector_detail

inline std::uint32_t select_w8a8_nt_instance(const GroupedGemmProblem& problem,
                                             int max_m,
                                             int compute_units,
                                             const Int8NtSelectionDomain& domain,
                                             W8a8NtDataType dtype = W8a8NtDataType::int8)
{
    if(domain.is_fp8_arch || dtype != W8a8NtDataType::int8)
    {
        const auto selected =
            int8_selector_detail::select_fp8_nt_instance(problem, max_m, compute_units, domain, dtype);
        return w8a8_nt_public_id(selected, dtype, domain.fp16_output);
    }
    const int n         = problem.n.extent;
    const int k         = problem.k.extent;
    const bool eligible = domain.dense_scalar_a || domain.contiguous_operands;
    const auto optimized = int8_selector_detail::select_optimized_instance(
        max_m, n, k, problem.group_count, int8_nt_vector_domain(n, k), compute_units, domain);
    const auto selected = optimized == Int8NtInstanceKey::none
                              ? select_int8_nt_base_instance(problem, eligible)
                              : optimized;
    return w8a8_nt_public_id(selected, dtype, domain.fp16_output);
}

inline std::uint32_t select_int8_nt_instance(const GroupedGemmProblem& problem,
                                             int max_m,
                                             int compute_units,
                                             const Int8NtSelectionDomain& domain)
{
    return select_w8a8_nt_instance(problem, max_m, compute_units, domain, W8a8NtDataType::int8);
}

} // namespace ck_tile
