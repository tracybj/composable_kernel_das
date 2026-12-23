// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Store epilogue for the uniform Direct-to-LDS NN/TN pipelines
// (gemm_pipeline_v7_uniform.hpp). Same writeback the reference kernels use,
// expressed in ck_tile terms.
//
// WHY NOT CShuffleEpilogue
// ------------------------
// The MMAC accumulator puts one lane's four results at columns {q, q+4, q+8,
// q+12} (q = lane >> 4) across 16 rows, so direct scalar stores never coalesce:
// measured 33.2M VL1 write requests on the reference shape against hipBLASLt's
// 8.4M, and because two CTAs overlap per CU that write flood congests TA/TC for
// the WHOLE kernel. Staging each 16-row slice through the (by then idle) ring
// LDS and reading it back so every lane holds one contiguous 16 B run turns 128
// scalar stores into 16 vector stores per wave: 33.2M -> ~1M requests, measured
// 1.100 ms / 247 TF -> 0.852 ms / 319 TF on the reference shape.
//
// Shuffle-free (per-wave LDS slabs, no block barrier) and 16 B stores are the two
// properties that matter; the layout below is the reference kernel's.
#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_uniform.hpp"
#include "ck_tile/ops/group_gemm/pipeline/bf16_convert.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_v7_small_m_pipeline.hpp"

// The address arithmetic below is a port of the reference kernels, which are
// built with -Wno-old-style-cast; every cast is a fixed-width unsigned/signed
// conversion in an address expression. CK's own arch/buffer-addressing headers
// handle it the same way (see cast_pointer_to_constant_address_space). The
// 16 B store path reinterprets the output element pointer as one dwordx4
// vector -- an alignment-checked bit reinterpretation, not a type pun.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"

namespace ck_tile {

// One unordered comparison detects either NaN in the pair. Reduce the active
// lanes' masks before choosing a conversion path shared by the whole wave.
template <int Fragments, typename AccTile>
CK_TILE_DEVICE bool bf16_wave_has_nan(const AccTile& acc)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__) && !__FINITE_MATH_ONLY__
    uint64_t mask = 0;
#pragma unroll
    for(int i = 0; i < Fragments; ++i)
    {
        const auto values = acc.v[i];
        mask |= __ballot(__builtin_isunordered(values[0], values[1]));
        mask |= __ballot(__builtin_isunordered(values[2], values[3]));
    }
    return __builtin_expect(mask != 0, false);
#else
    (void)acc;
    return true;
#endif
}

// The caller has ruled out NaNs for both elements.
CK_TILE_DEVICE uint32_t f32x2_to_bf16x2_rne_no_nan(float first, float second)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    const uint32_t a = bit_cast<uint32_t>(first);
    const uint32_t b = bit_cast<uint32_t>(second);
    const uint32_t ra = a + group_gemm_bf16_bits::RoundToNearestEvenBias + ((a >> 16) & 1U);
    const uint32_t rb = b + group_gemm_bf16_bits::RoundToNearestEvenBias + ((b >> 16) & 1U);
    return __builtin_amdgcn_perm(rb, ra, 0x07060302);
#else
    return f32x2_to_bf16x2_rne_safe(first, second);
#endif
}

namespace v7u_epi_detail {

// A pipeline can put its per-wave output slabs in a retired LDS ring slot.
template <typename Geometry>
inline constexpr uint32_t kStoreOffset = 0;

CK_TILE_DEVICE void ds_write_ele(uint32_t addr, uint16_t v)
{
    asm volatile("ds_write_b16 %0, %1" ::"v"(addr), "v"((uint32_t)v) : "memory");
}
CK_TILE_DEVICE void ds_write_ele(uint32_t addr, uint32_t v)
{
    asm volatile("ds_write_b32 %0, %1" ::"v"(addr), "v"(v) : "memory");
}

using u32x4 = int32_t __attribute__((ext_vector_type(4)));
CK_TILE_DEVICE u32x4 ds_read_b128(uint32_t addr)
{
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1" : "=v"(v) : "v"(addr) : "memory");
    return v;
}

// NN quiets NaNs and preserves their upper payload. The shared TN kernel
// retains its original integer RNE conversion.
template <typename Element_O, V7UniformKind Kind = V7UniformKind::NN>
CK_TILE_DEVICE Element_O fp32_to(float f)
{
    if constexpr(std::is_same_v<Element_O, float>)
        return f;
    else if constexpr(std::is_same_v<Element_O, half_t>)
        return __float2half(f);
    else
    {
        static_assert(std::is_same_v<Element_O, bf16_t>);
        if constexpr(Kind == V7UniformKind::TN)
        {
            const uint32_t bits = bit_cast<uint32_t>(f);
            const uint32_t rne  = bits + group_gemm_bf16_bits::RoundToNearestEvenBias +
                                  ((bits >> 16) & 1U);
            return bit_cast<bf16_t>(static_cast<uint16_t>(rne >> 16));
        }
        else
            return bit_cast<bf16_t>(f32_to_bf16_rne_safe(f));
    }
}

}   // namespace v7u_epi_detail

// ---------------------------------------------------------------------------
// The epilogue. `store_tile` is called with the accumulator the pipeline filled
// and the same LDS the ring used (which the k loop has released by then).
// ---------------------------------------------------------------------------
template <typename Element_O_,
          typename AccTile_,
          typename Geometry = V7UniformGeometry,
          V7UniformKind Kind = V7UniformKind::NN>
struct GroupedGemmV7UniformStoreEpilogue
{
    using Element_O = remove_cvref_t<Element_O_>;
    using AccTile   = remove_cvref_t<AccTile_>;
    using G         = Geometry;

    // ---- framework-facing surface (what GroupedGemmKernel reads) --------
    using ODataType = Element_O;
    using DsDataType = ck_tile::tuple<>;   // no D tensors: single-stage store
    using DsLayout   = ck_tile::tuple<>;
    static constexpr index_t NumDTensor = 0;
    static constexpr memory_operation_enum MemoryOperation = memory_operation_enum::set;

    static constexpr int kE      = (int)sizeof(Element_O);       // 2 | 4
    static constexpr int kRowB   = (int)G::kWaveTileN * kE;      // 256 | 512
    static constexpr int kUnits  = kRowB / 16;                   // 16 | 32
    static constexpr int kSliceB = 16 * kRowB;                   // 4 KB | 8 KB

    // The epilogue reuses the pipeline's ring buffer, so it asks for none of its
    // own: the framework's max(pipeline, epilogue) keeps the pipeline's 64 KB.
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    static_assert(kE == 2 || kE == 4, "2- or 4-byte output only");
    static_assert(kSliceB * (int)G::kWaves <= (int)G::kLdsBytes,
                  "the per-wave staging slabs must fit the ring LDS");

    // The store ALSO drains whatever loads the k tail left outstanding: their
    // LDS write-backs would otherwise land in the ring while the slabs are being
    // staged (observed as a few hundred bad elements, varying per run).
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void* smem)
    {
        using namespace v7u_epi_detail;
        (void)smem;

        Element_O* d_out = reinterpret_cast<Element_O*>(p.d_ptr);
        const index_t d_stride = p.d_stride;

        const int tid  = (int)threadIdx.x;
        const int wid  = tid >> 6;
        const int lane = tid & 63;
        const int wave_m_start = (wid >> 1) * (int)G::kWaveTileM;
        const int wave_n_start = (wid & 1) * (int)G::kWaveTileN;

        v7u::wait_all_buffer_data_arrived<true>(0);

        const uint32_t epi_base = (uint32_t)(wid * kSliceB);
        const uint32_t row_q    = (uint32_t)(lane & 15);
        const uint32_t row_xor  = (uint32_t)(lane & 7);
        const uint32_t col_q    = (uint32_t)(lane >> 4);

#pragma unroll
        for(index_t mF = 0; mF < G::kMTilesPerWave; ++mF)
        {
#pragma unroll
            for(index_t nF = 0; nF < G::kNTilesPerWave; ++nF)
            {
                const index_t idx = mF * G::kNTilesPerWave + nF;
#pragma unroll
                for(int c = 0; c < 4; ++c)
                {
                    const uint32_t byte = (col_q + (uint32_t)(nF * 16 + 4 * c)) * (uint32_t)kE;
                    const uint32_t addr = epi_base + row_q * (uint32_t)kRowB +
                                          (((byte >> 4) ^ row_xor) << 4) + (byte & 15u);
                    const Element_O val = fp32_to<Element_O, Kind>(acc.v[idx][c]);
                    if constexpr(kE == 2)
                    {
                        ds_write_ele(addr, *reinterpret_cast<const uint16_t*>(&val));
                    }
                    else
                    {
                        ds_write_ele(addr, *reinterpret_cast<const uint32_t*>(&val));
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            // Read the whole slice back FIRST, then store: the ds_read results
            // are inline-asm VGPR defs, so the compiler will not insert an LGKM
            // wait before the consuming global stores.
            constexpr int kJ = kSliceB / 64 / 16;   // 4 | 8 reads per lane
            u32x4 vj[kJ];
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t     = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in  = t / (uint32_t)kUnits;
                const uint32_t u     = t % (uint32_t)kUnits;
                const uint32_t addr  = epi_base + r_in * (uint32_t)kRowB +
                                       ((u ^ (r_in & 7u)) << 4);
                vj[j] = ds_read_b128(addr);
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t    = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in = t / (uint32_t)kUnits;
                const uint32_t u    = t % (uint32_t)kUnits;
                const index_t row   = p.m_start + wave_m_start + mF * 16 + (index_t)r_in;
                if(row < p.m)
                {
                    const index_t col0 =
                        p.n_start + wave_n_start + (index_t)u * (16 / kE);
                    *reinterpret_cast<u32x4*>(&d_out[row * d_stride + col0]) = vj[j];
                }
            }
        }
    }
};


// Unified Small-M / Tail epilogue (check N-tail when CheckColTail = true).
template <typename Element_O_,
          typename AccTile_,
          typename Geometry,
          bool FullTile = false,
          bool CheckColTail = false>
struct GroupedGemmV7SmallMStoreEpilogue
{
    using Element_O = remove_cvref_t<Element_O_>;
    using AccTile   = remove_cvref_t<AccTile_>;
    using G         = Geometry;

    using ODataType = Element_O;
    using DsDataType = ck_tile::tuple<>;
    using DsLayout   = ck_tile::tuple<>;
    static constexpr index_t NumDTensor = 0;
    static constexpr memory_operation_enum MemoryOperation = memory_operation_enum::set;

    static constexpr int kE      = (int)sizeof(Element_O);
    static constexpr int kRowB   = (int)G::kWaveTileN * kE;
    static constexpr int kRowXorMask = (kRowB / 16 < 8 ? kRowB / 16 : 8) - 1;
    static constexpr int kUnits  = kRowB / 16;
    static constexpr int kSliceB = 16 * kRowB;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    static_assert(kE == 2 || kE == 4, "2- or 4-byte output only");
    static_assert(kSliceB * (int)G::kWaves <= (int)G::kLdsBytes,
                  "the per-wave staging slabs must fit the ring LDS");

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void* smem)
    {
        using namespace v7u_epi_detail;
        (void)smem;
        if constexpr(std::is_same_v<Element_O, bf16_t> && FullTile && !CheckColTail &&
                     G::kBlockM == 128 && G::kBlockN == 128 && G::kWaves == 8 &&
                     G::kWaveTileM == 32 && G::kWaveTileN == 64)
        {
            if(!bf16_wave_has_nan<G::kMTilesPerWave * G::kNTilesPerWave>(acc))
                return store_no_nan(p, acc, smem);
        }

        Element_O* d_out = reinterpret_cast<Element_O*>(p.d_ptr);
        const index_t d_stride = p.d_stride;

        const int tid  = (int)threadIdx.x;
        const int wid  = tid >> 6;
        const int lane = tid & 63;
        static constexpr int kWaveGridN = (int)(G::kBlockN / G::kWaveTileN);
        const int wave_m_start = (wid / kWaveGridN) * (int)G::kWaveTileM;
        const int wave_n_start = (wid % kWaveGridN) * (int)G::kWaveTileN;

        v7u::wait_all_buffer_data_arrived<true>(0);

        if(!FullTile && p.m_start + wave_m_start >= p.m)
            return;

        const uint32_t epi_base = kStoreOffset<G> + (uint32_t)(wid * kSliceB);
        const uint32_t row_q    = (uint32_t)(lane & 15);
        const uint32_t row_xor  = (uint32_t)(lane & kRowXorMask);
        const uint32_t col_q    = (uint32_t)(lane >> 4);

#pragma unroll
        for(index_t mF = 0; mF < G::kMTilesPerWave; ++mF)
        {
            const index_t mF_row0 = p.m_start + wave_m_start + mF * 16;
            if(!FullTile && mF_row0 >= p.m)
                break;

            if constexpr(!FullTile && !CheckColTail && G::kBlockM <= 64 && kE == 2)
            {
                if(p.m - mF_row0 <= 4)
                {
                    const index_t row = mF_row0 + (index_t)row_q;
                    if(row < p.m)
                    {
                        Element_O* row_ptr = &d_out[row * d_stride + p.n_start + wave_n_start];
#pragma unroll
                        for(index_t nF = 0; nF < G::kNTilesPerWave; ++nF)
                        {
                            const index_t idx = mF * G::kNTilesPerWave + nF;
#pragma unroll
                            for(int c = 0; c < 4; ++c)
                            {
                                const index_t col = (index_t)(nF * 16 + 4 * c) + (index_t)col_q;
                                row_ptr[col]      = fp32_to<Element_O>(acc.v[idx][c]);
                            }
                        }
                    }
                    continue;
                }
            }

#pragma unroll
            for(index_t nF = 0; nF < G::kNTilesPerWave; ++nF)
            {
                const index_t idx = mF * G::kNTilesPerWave + nF;
#pragma unroll
                for(int c = 0; c < 4; ++c)
                {
                    const uint32_t byte = (col_q + (uint32_t)(nF * 16 + 4 * c)) * (uint32_t)kE;
                    const uint32_t addr = epi_base + row_q * (uint32_t)kRowB +
                                          (((byte >> 4) ^ row_xor) << 4) + (byte & 15u);
                    const Element_O val = fp32_to<Element_O>(acc.v[idx][c]);
                    if constexpr(kE == 2)
                    {
                        ds_write_ele(addr, *reinterpret_cast<const uint16_t*>(&val));
                    }
                    else
                    {
                        ds_write_ele(addr, *reinterpret_cast<const uint32_t*>(&val));
                    }
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            constexpr int kJ = kSliceB / 64 / 16;
            u32x4 vj[kJ];
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t     = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in  = t / (uint32_t)kUnits;
                const uint32_t u     = t % (uint32_t)kUnits;
                const uint32_t addr  = epi_base + r_in * (uint32_t)kRowB +
                                       ((u ^ (r_in & (uint32_t)kRowXorMask)) << 4);
                vj[j] = ds_read_b128(addr);
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t    = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in = t / (uint32_t)kUnits;
                const uint32_t u    = t % (uint32_t)kUnits;
                const index_t row   = mF_row0 + (index_t)r_in;
                const index_t col0  = p.n_start + wave_n_start + (index_t)u * (16 / kE);
                if(FullTile || (row < p.m && (!CheckColTail || col0 + (16 / kE) <= p.n)))
                    *reinterpret_cast<u32x4*>(&d_out[row * d_stride + col0]) = vj[j];
            }
        }
    }

private:
    // Eight waves cover the full 128 x 128 tile. Each wave transposes
    // two 16 x 64 slices through its own slab before the 16-byte stores.
    CK_TILE_DEVICE static void store_no_nan(const V7UniformTileParams& p,
                                           const AccTile& acc,
                                           void*)
    {
        using namespace v7u_epi_detail;
        static_assert(G::kWaveTileM == 32 && G::kWaveTileN == 64);
        const uint32_t wave = threadIdx.x / 64;
        const uint32_t lane = threadIdx.x % 64;
        const uint32_t slab = kStoreOffset<G> + wave * kSliceB;
        const uint32_t base = slab + (lane % 16) * kRowB;
        const index_t row0  = p.m_start + static_cast<index_t>(wave / 2) * G::kWaveTileM;
        const index_t col0  = p.n_start + static_cast<index_t>(wave % 2) * G::kWaveTileN;
        auto* const out     = static_cast<bf16_t*>(p.d_ptr);

        v7u::wait_all_buffer_data_arrived<true>(0);
#pragma unroll
        for(index_t m = 0; m < G::kMTilesPerWave; ++m)
        {
#pragma unroll
            for(index_t n = 0; n < G::kNTilesPerWave; ++n)
            {
                const auto v = acc.v[m * G::kNTilesPerWave + n];
#pragma unroll
                for(unsigned c = 0; c < 4; ++c)
                {
                    const uint32_t byte = 2u * (lane / 16 + 16u * static_cast<unsigned>(n) + 4u * c);
                    ds_write_ele(base + (byte ^ ((lane % 8) * 16)), f32_to_bf16_rne(v[c]));
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const uint32_t read = slab + (lane / 8) * kRowB + ((lane % 8) ^ (lane / 8)) * 16;
            const u32x4 first   = ds_read_b128(read);
            const u32x4 second  = ds_read_b128(read + 8 * kRowB);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const index_t row = row0 + 16 * m + static_cast<index_t>(lane / 8);
            const index_t col = col0 + static_cast<index_t>(lane % 8) * 8;
            *reinterpret_cast<u32x4*>(&out[row * p.d_stride + col])       = first;
            *reinterpret_cast<u32x4*>(&out[(row + 8) * p.d_stride + col]) = second;
        }
    }
};

template <typename Element_O_, typename AccTile_, typename Geometry, bool FullTile = false>
using GroupedGemmV7TailStoreEpilogue =
    GroupedGemmV7SmallMStoreEpilogue<Element_O_, AccTile_, Geometry, FullTile, true>;

template <typename Element_O_, typename AccTile_, typename Geometry, bool FullTile = false>
using GroupedGemmV7Tail256StoreEpilogue =
    GroupedGemmV7SmallMStoreEpilogue<Element_O_, AccTile_, Geometry, FullTile, true>;

}   // namespace ck_tile

#pragma clang diagnostic pop
