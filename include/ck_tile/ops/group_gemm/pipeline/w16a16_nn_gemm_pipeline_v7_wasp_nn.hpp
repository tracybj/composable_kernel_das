// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// 768-thread (4 producer waves + 8 consumer waves) DepthU=64 256x256x64
// warp-specialized BF16 NN pipeline and matching coalesced LDS epilogue.
// Keeps gemm_pipeline_v7_uniform.hpp / gemm_pipeline_v7_cache_noslc.hpp untouched.
#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_uniform_fwd.hpp"

#include <cstdint>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#pragma clang diagnostic ignored "-Wundefined-reinterpret-cast"
#pragma clang diagnostic ignored "-Wsign-conversion"

namespace ck_tile {

struct V7WaspNnGeometry
{
    static constexpr index_t kWaveSize        = 64;
    static constexpr index_t kConsumerWaves   = 8;
    static constexpr index_t kProducerWaves   = 4;
    static constexpr index_t kWaves           = kConsumerWaves + kProducerWaves;   // 12
    static constexpr index_t kThreads         = kWaves * kWaveSize;                // 768

    static constexpr index_t kTileM           = 256;
    static constexpr index_t kTileN           = 256;
    static constexpr index_t kStageK          = 64;
    static constexpr index_t kPassK           = 32;
    static constexpr index_t kNumStages       = 2;

    static constexpr index_t kWaveTileM       = 32;    // 8 consumer waves x 32M = 256M
    static constexpr index_t kWaveTileN       = 256;   // each consumer covers 256N
    static constexpr index_t kMTilesPerWave   = kWaveTileM / 16;   // 2
    static constexpr index_t kNTilesPerWave   = kWaveTileN / 16;   // 16
    static constexpr index_t kAccPerWave      = kMTilesPerWave * kNTilesPerWave;   // 32

    // B stage: 4 sub-panels x 16 K-rows x 256 N-cols x 2 B = 32768 B; 2 stages = 65536 B.
    static constexpr uint32_t kSubPanelBytes  = 8192u;
    static constexpr uint32_t kLdsStageBytes  = 32768u;
    static constexpr index_t  kLdsBytes       = 65536;
};

struct V7WaspNnAccTile
{
    using acc_vec_t = float __attribute__((ext_vector_type(4)));
    acc_vec_t v[V7WaspNnGeometry::kAccPerWave];
};

namespace v7_wasp_nn_detail {

using vec4_bf16 = unsigned short __attribute__((ext_vector_type(4)));
using vec8_bf16 = unsigned short __attribute__((ext_vector_type(8)));
using vec4_fp32 = float __attribute__((ext_vector_type(4)));
using u32x4     = int32_t __attribute__((ext_vector_type(4)));
using buffer_rsrc_t = int32_t __attribute__((ext_vector_type(4)));

union alignas(16) stage16_t
{
    u32x4     d4;
    vec4_bf16 frag[2];
};
static_assert(sizeof(stage16_t) == 16, "16 B operand staging unit");

CK_TILE_DEVICE vec4_fp32 mmac_bf16(vec4_bf16 a, vec4_bf16 b, vec4_fp32 c)
{
    return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
}

template <int Prio>
CK_TILE_DEVICE void set_prio()
{
    static_assert(Prio >= 0 && Prio <= 3);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_setprio %0" ::"n"(Prio));
    __builtin_amdgcn_sched_barrier(0);
}

CK_TILE_DEVICE void barrier()
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

CK_TILE_DEVICE void wait_vmcnt0()
{
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
}

CK_TILE_DEVICE void wait_lgkmcnt0()
{
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
}

CK_TILE_DEVICE buffer_rsrc_t make_buffer_rsrc(const void* ptr,
                                              uint32_t stride_bytes,
                                              uint32_t size_bytes,
                                              bool allow_swizzle)
{
    buffer_rsrc_t r;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0]                = (int32_t)(addr & 0xffffffffu);
    r[1]                = (int32_t)(addr >> 32);
    r[2]                = (int32_t)size_bytes;
    r[3]                = 0x00020000;
    uint32_t w1         = (stride_bytes & 0x3fffu) << 16;
#if defined(__gfx936__) || defined(__gfx938__)
    if(allow_swizzle && stride_bytes % 64u == 0u)
    {
        const uint32_t s64 = stride_bytes / 64u;
        if((s64 & (s64 - 1u)) == 0u)
        {
            w1 |= 1u << 30;
        }
    }
#else
    (void)allow_swizzle;
#endif
    r[1] |= (int32_t)w1;
    return r;
}

// 8 B-stream panels into LDS: 4 sub-panels (8 KiB apart) x 2 half-panels (1 KiB apart).
// With p_wid in 0..3 starting at p_wid * 2048 inside sub-panel 0, the m0 deltas are
// +0x400, +0x1c00, +0x400, +0x1c00, +0x400, +0x1c00, +0x400.
CK_TILE_DEVICE void producer_buffer_load_b_x8_lds(buffer_rsrc_t rsrc,
                                                  uint32_t m0_init,
                                                  uint32_t soffset,
                                                  const uint32_t (&v)[8])
{
    asm volatile(
        "s_mov_b32 m0, %1\n\t"
        "buffer_load_dwordx4 %0, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %2, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x1c00\n\t"
        "buffer_load_dwordx4 %3, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %4, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x1c00\n\t"
        "buffer_load_dwordx4 %5, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %6, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x1c00\n\t"
        "buffer_load_dwordx4 %7, %9, %10 offen lds\n\t"
        "s_add_u32 m0, m0, 0x400\n\t"
        "buffer_load_dwordx4 %8, %9, %10 offen lds\n"
        :
        : "v"(v[0]), "s"(m0_init), "v"(v[1]), "v"(v[2]), "v"(v[3]),
          "v"(v[4]), "v"(v[5]), "v"(v[6]), "v"(v[7]), "s"(rsrc), "s"(soffset)
        : "memory");
}

// Consumer Direct-to-VGPR A prefetch for 2 M-tiles x 2 K32-halves (4 x 16 B).
template <bool ASlc>
CK_TILE_DEVICE void consumer_load_a_x4_idxen(buffer_rsrc_t rsrc,
                                             uint64_t p0,
                                             uint64_t p1,
                                             uint32_t soffset,
                                             u32x4& o00,
                                             u32x4& o10,
                                             u32x4& o01,
                                             u32x4& o11)
{
    if constexpr(ASlc)
    {
        asm volatile(
            "buffer_load_dwordx4 %0, %4, %6, %7 idxen offen offset:0 slc\n\t"
            "buffer_load_dwordx4 %1, %4, %6, %7 idxen offen offset:64 slc\n\t"
            "buffer_load_dwordx4 %2, %5, %6, %7 idxen offen offset:0 slc\n\t"
            "buffer_load_dwordx4 %3, %5, %6, %7 idxen offen offset:64 slc\n"
            : "=&v"(o00), "=&v"(o10), "=&v"(o01), "=&v"(o11)
            : "v"(p0), "v"(p1), "s"(rsrc), "s"(soffset)
            : "memory");
    }
    else
    {
        asm volatile(
            "buffer_load_dwordx4 %0, %4, %6, %7 idxen offen offset:0\n\t"
            "buffer_load_dwordx4 %1, %4, %6, %7 idxen offen offset:64\n\t"
            "buffer_load_dwordx4 %2, %5, %6, %7 idxen offen offset:0\n\t"
            "buffer_load_dwordx4 %3, %5, %6, %7 idxen offen offset:64\n"
            : "=&v"(o00), "=&v"(o10), "=&v"(o01), "=&v"(o11)
            : "v"(p0), "v"(p1), "s"(rsrc), "s"(soffset)
            : "memory");
    }
}

// 8 x ds_read_m32x16_b16 across 256 N columns for one B sub-panel at compile-time SLOT + SUB*8192.
// Each ds_read outputs 16 B (8 bf16) covering 2 adjacent N-tiles directly into stage16_t.
template <uint32_t kBase>
CK_TILE_DEVICE void ds_read_m32x16_b_subpanel(uint32_t rb_even,
                                              uint32_t rb_odd,
                                              stage16_t (&out)[8])
{
    static_assert(kBase + 384u <= 65535u, "ds_read_m32x16_b16 immediate overflow");
    asm volatile(
        "ds_read_m32x16_b16 %0, %8 offset:%c10\n\t"
        "ds_read_m32x16_b16 %1, %9 offset:%c11\n\t"
        "ds_read_m32x16_b16 %2, %8 offset:%c12\n\t"
        "ds_read_m32x16_b16 %3, %9 offset:%c13\n\t"
        "ds_read_m32x16_b16 %4, %8 offset:%c14\n\t"
        "ds_read_m32x16_b16 %5, %9 offset:%c15\n\t"
        "ds_read_m32x16_b16 %6, %8 offset:%c16\n\t"
        "ds_read_m32x16_b16 %7, %9 offset:%c17\n"
        : "=&v"(out[0].d4), "=&v"(out[1].d4), "=&v"(out[2].d4), "=&v"(out[3].d4),
          "=&v"(out[4].d4), "=&v"(out[5].d4), "=&v"(out[6].d4), "=&v"(out[7].d4)
        : "v"(rb_even), "v"(rb_odd),
          "n"(kBase + 0u),   "n"(kBase + 0u),
          "n"(kBase + 128u), "n"(kBase + 128u),
          "n"(kBase + 256u), "n"(kBase + 256u),
          "n"(kBase + 384u), "n"(kBase + 384u)
        : "memory");
}

}   // namespace v7_wasp_nn_detail

// Coalesced 16 B LDS-staged store epilogue for 8 consumer waves (wid = 0..7), each 32M x 256N.
// Uses all 64 KiB LDS (8 x 8192 B slabs), barrier-free inside store_tile because pipeline exits
// through a 12-wave lgkmcnt(0)+s_barrier drain before entering here.
template <typename Element_O_, typename AccTile_, typename Geometry = V7WaspNnGeometry>
struct GroupedGemmV7WaspNnStoreEpilogue
{
    using Element_O = remove_cvref_t<Element_O_>;
    using AccTile   = remove_cvref_t<AccTile_>;
    using G         = Geometry;

    using ODataType  = Element_O;
    using DsDataType = ck_tile::tuple<>;
    using DsLayout   = ck_tile::tuple<>;
    static constexpr index_t NumDTensor                    = 0;
    static constexpr memory_operation_enum MemoryOperation = memory_operation_enum::set;

    static constexpr int kE      = (int)sizeof(Element_O);      // 2
    static constexpr int kRowB   = (int)G::kWaveTileN * kE;     // 512 B
    static constexpr int kUnits  = kRowB / 16;                  // 32 (16 B vectors per row)
    static constexpr int kSliceB = 16 * kRowB;                  // 8192 B per 16-row slice

    static_assert(kE == 2, "V7 Wasp NN epilogue currently supports 2-byte outputs");
    static_assert(kSliceB * (int)G::kConsumerWaves <= (int)G::kLdsBytes,
                  "per-consumer LDS staging slabs must fit 64 KiB LDS");

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static bf16_t float_to_bf16_rne(float f)
    {
        union
        {
            float    fp32;
            uint32_t u32;
        } u = {f};
        u.u32 += 0x7fffu + ((u.u32 >> 16) & 1u);
        bf16_t r;
        *reinterpret_cast<uint16_t*>(&r) = (uint16_t)(u.u32 >> 16);
        return r;
    }

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void* smem)
    {
        using namespace v7_wasp_nn_detail;
        (void)smem;

        const int tid = (int)threadIdx.x;
        const int wid = tid >> 6;
        if(wid >= (int)G::kConsumerWaves)
        {
            return;
        }

        Element_O* d_out       = reinterpret_cast<Element_O*>(p.d_ptr);
        const index_t d_stride = p.d_stride;
        const int lane         = tid & 63;
        const int wave_m_start = wid * (int)G::kWaveTileM;

        wait_vmcnt0();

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
                    const Element_O val = float_to_bf16_rne(acc.v[idx][c]);
                    const uint16_t bits = *reinterpret_cast<const uint16_t*>(&val);
                    asm volatile("ds_write_b16 %0, %1" ::"v"(addr), "v"((uint32_t)bits) : "memory");
                }
            }
            wait_lgkmcnt0();

            constexpr int kJ = kSliceB / 64 / 16;   // 8 reads per lane (4 rows x 512 B per pass)
            u32x4 vj[kJ];
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t    = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in = t / (uint32_t)kUnits;
                const uint32_t u    = t % (uint32_t)kUnits;
                const uint32_t addr =
                    epi_base + r_in * (uint32_t)kRowB + ((u ^ (r_in & 7u)) << 4);
                asm volatile("ds_read_b128 %0, %1" : "=v"(vj[j]) : "v"(addr) : "memory");
            }
            wait_lgkmcnt0();
#pragma unroll
            for(int j = 0; j < kJ; ++j)
            {
                const uint32_t t    = (uint32_t)lane + 64u * (uint32_t)j;
                const uint32_t r_in = t / (uint32_t)kUnits;
                const uint32_t u    = t % (uint32_t)kUnits;
                const index_t row   = p.m_start + wave_m_start + mF * 16 + (index_t)r_in;
                if(row < p.m)
                {
                    const index_t col0 = p.n_start + (index_t)u * (16 / kE);
                    *reinterpret_cast<u32x4*>(&d_out[row * d_stride + col0]) = vj[j];
                }
            }
        }
    }
};

template <typename Problem, bool kASlc = false, int kSetPrio = 1>
struct GemmPipelineV7WaspNn
{
    using G       = V7WaspNnGeometry;
    using AccTile = V7WaspNnAccTile;

    static constexpr bool IsV7UniformPipeline = true;
    static constexpr index_t BlockSize        = G::kThreads;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    static constexpr index_t KPerBlock           = G::kStageK;
    static constexpr bool UsePersistentKernel    = false;
    static constexpr bool DoubleSmemBuffer       = false;
    static constexpr bool Preshuffle             = false;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return G::kLdsBytes; }

    template <int Odd4>
    CK_TILE_DEVICE static void mmac32_half_sub(
        const v7_wasp_nn_detail::stage16_t (&a_half)[G::kMTilesPerWave],
        const v7_wasp_nn_detail::stage16_t (&b_sub)[8],
        AccTile& acc)
    {
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            static_for<0, 8, 1>{}([&](auto r) {
                static_for<0, 2, 1>{}([&](auto ns) {
                    constexpr index_t acc_idx = m.value * 16 + r.value * 2 + ns.value;
                    acc.v[acc_idx] = v7_wasp_nn_detail::mmac_bf16(
                        a_half[m.value].frag[Odd4], b_sub[r.value].frag[ns.value], acc.v[acc_idx]);
                });
            });
        });
    }

    CK_TILE_DEVICE static void mmac64(
        const v7_wasp_nn_detail::stage16_t (&a_half)[G::kMTilesPerWave],
        const v7_wasp_nn_detail::stage16_t (&b_pair)[2][8],
        AccTile& acc)
    {
        using namespace v7_wasp_nn_detail;
        acc.v[0] = mmac_bf16(a_half[0].frag[0], b_pair[0][0].frag[0], acc.v[0]);
        if constexpr(kSetPrio > 0)
        {
            set_prio<kSetPrio>();
        }
        acc.v[1] = mmac_bf16(a_half[0].frag[0], b_pair[0][0].frag[1], acc.v[1]);
        static_for<1, 8, 1>{}([&](auto r) {
            static_for<0, 2, 1>{}([&](auto ns) {
                constexpr index_t acc_idx = r.value * 2 + ns.value;
                acc.v[acc_idx] =
                    mmac_bf16(a_half[0].frag[0], b_pair[0][r.value].frag[ns.value], acc.v[acc_idx]);
            });
        });
        static_for<0, 8, 1>{}([&](auto r) {
            static_for<0, 2, 1>{}([&](auto ns) {
                constexpr index_t acc_idx = 16 + r.value * 2 + ns.value;
                acc.v[acc_idx] =
                    mmac_bf16(a_half[1].frag[0], b_pair[0][r.value].frag[ns.value], acc.v[acc_idx]);
            });
        });
        mmac32_half_sub<1>(a_half, b_pair[1], acc);
        if constexpr(kSetPrio > 0)
        {
            set_prio<0>();
        }
    }

    template <int kSlot, int kHalf, bool kIssueNextA, int kNextSlot>
    CK_TILE_DEVICE static void consumer_run_c_stage(
        v7_wasp_nn_detail::buffer_rsrc_t a_rsrc,
        uint64_t a_p0,
        uint64_t a_p1,
        uint32_t rb_even,
        uint32_t rb_odd,
        v7_wasp_nn_detail::stage16_t (&a_buf)[2][2][G::kMTilesPerWave],
        v7_wasp_nn_detail::stage16_t (&b_frag)[2][8],
        AccTile& acc,
        int kt,
        int n_stages)
    {
        using namespace v7_wasp_nn_detail;
        constexpr uint32_t kStageBase = (uint32_t)kSlot * G::kLdsStageBytes;

        ds_read_m32x16_b_subpanel<kStageBase + 0u>(rb_even, rb_odd, b_frag[0]);
        ds_read_m32x16_b_subpanel<kStageBase + G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();
        mmac64(a_buf[kHalf][0], b_frag, acc);

        barrier();

        ds_read_m32x16_b_subpanel<kStageBase + 2u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[0]);
        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                const uint32_t so_next =
                    __builtin_amdgcn_readfirstlane((uint32_t)((kt + 1) * (int)G::kStageK * 2));
                consumer_load_a_x4_idxen<kASlc>(a_rsrc,
                                                a_p0,
                                                a_p1,
                                                so_next,
                                                a_buf[kNextSlot][0][0].d4,
                                                a_buf[kNextSlot][1][0].d4,
                                                a_buf[kNextSlot][0][1].d4,
                                                a_buf[kNextSlot][1][1].d4);
            }
        }
        ds_read_m32x16_b_subpanel<kStageBase + 3u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();
        mmac64(a_buf[kHalf][1], b_frag, acc);

        barrier();

        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                wait_vmcnt0();
            }
        }
    }

    template <int kSlot, int kHalf, bool kIssueNextA, int kNextSlot>
    CK_TILE_DEVICE static void consumer_run_cp_stage(
        v7_wasp_nn_detail::buffer_rsrc_t a_rsrc,
        uint64_t a_p0,
        uint64_t a_p1,
        uint32_t rb_even,
        uint32_t rb_odd,
        v7_wasp_nn_detail::stage16_t (&a_buf)[2][2][G::kMTilesPerWave],
        v7_wasp_nn_detail::stage16_t (&b_frag)[2][8],
        AccTile& acc,
        int kt,
        int n_stages)
    {
        using namespace v7_wasp_nn_detail;
        constexpr uint32_t kStageBase = (uint32_t)kSlot * G::kLdsStageBytes;

        ds_read_m32x16_b_subpanel<kStageBase + 0u>(rb_even, rb_odd, b_frag[0]);
        ds_read_m32x16_b_subpanel<kStageBase + G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();

        barrier();

        mmac64(a_buf[kHalf][0], b_frag, acc);

        ds_read_m32x16_b_subpanel<kStageBase + 2u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[0]);
        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                const uint32_t so_next =
                    __builtin_amdgcn_readfirstlane((uint32_t)((kt + 1) * (int)G::kStageK * 2));
                consumer_load_a_x4_idxen<kASlc>(a_rsrc,
                                                a_p0,
                                                a_p1,
                                                so_next,
                                                a_buf[kNextSlot][0][0].d4,
                                                a_buf[kNextSlot][1][0].d4,
                                                a_buf[kNextSlot][0][1].d4,
                                                a_buf[kNextSlot][1][1].d4);
            }
        }
        ds_read_m32x16_b_subpanel<kStageBase + 3u * G::kSubPanelBytes>(rb_even, rb_odd, b_frag[1]);
        wait_lgkmcnt0();

        barrier();

        mmac64(a_buf[kHalf][1], b_frag, acc);

        if constexpr(kIssueNextA)
        {
            if(kt + 1 < n_stages)
            {
                wait_vmcnt0();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        using namespace v7_wasp_nn_detail;
        (void)smem;

        const index_t tid = threadIdx.x;
        const int wid     = (int)(tid >> 6);
        const int lane    = (int)(tid & (G::kWaveSize - 1));
        const int n_stages = __builtin_amdgcn_readfirstlane((int)(p.k / G::kStageK));

        if(n_stages <= 0)
        {
            if(wid < (int)G::kConsumerWaves)
            {
#pragma unroll
                for(index_t i = 0; i < G::kAccPerWave; ++i)
                {
                    acc.v[i] = vec4_fp32{0.f, 0.f, 0.f, 0.f};
                }
            }
            barrier();
            return;
        }

        if(wid >= (int)G::kConsumerWaves)
        {
            // ---- Producer waves wid = 8..11 (p_wid = 0..3) ----------------
            const int p_wid           = wid - (int)G::kConsumerWaves;
            const uint32_t b_stride_b = (uint32_t)p.b_stride * 2u;
            const uint64_t b_total_64 = (uint64_t)p.k * (uint64_t)b_stride_b;
            const uint32_t b_size_b   = (uint32_t)(b_total_64 < 0xfffffff0ull ? b_total_64 : 0xfffffff0ull);
            const buffer_rsrc_t b_rsrc = make_buffer_rsrc(p.b_ptr, b_stride_b, b_size_b, false);

            const int b_n_global =
                p.n_start +
                8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1))));

            uint32_t b_v[8];
#pragma unroll
            for(int sub = 0; sub < 4; ++sub)
            {
                const int kh   = sub >> 1;
                const int odd4 = sub & 1;
#pragma unroll
                for(int hp = 0; hp < 2; ++hp)
                {
                    const int b_k_in_stage =
                        kh * 32 + p_wid * 8 + odd4 * 4 + hp * 2 + (lane >> 5);
                    b_v[sub * 2 + hp] =
                        (uint32_t)b_k_in_stage * b_stride_b + (uint32_t)(b_n_global * 2);
                }
            }
#pragma unroll
            for(int i = 0; i < 8; ++i)
            {
                asm volatile("" : "+v"(b_v[i]));
            }

            const uint32_t m0_slot0 =
                __builtin_amdgcn_readfirstlane((uint32_t)(p_wid * 2048));
            const uint32_t m0_slot1 =
                __builtin_amdgcn_readfirstlane(G::kLdsStageBytes + (uint32_t)(p_wid * 2048));

            // Prologue: issue stage 0 -> slot 0, rendezvous, drain, publish.
            producer_buffer_load_b_x8_lds(b_rsrc, m0_slot0, 0u, b_v);
            barrier();
            wait_vmcnt0();
            barrier();

            int kt = 0;
#pragma unroll 1
            for(; kt + 1 < n_stages; kt += 2)
            {
                {
                    const uint32_t so =
                        __builtin_amdgcn_readfirstlane((uint32_t)(kt + 1) * 64u * b_stride_b);
                    producer_buffer_load_b_x8_lds(b_rsrc, m0_slot1, so, b_v);
                    barrier();
                    wait_vmcnt0();
                    barrier();
                }
                if(kt + 2 < n_stages)
                {
                    const uint32_t so =
                        __builtin_amdgcn_readfirstlane((uint32_t)(kt + 2) * 64u * b_stride_b);
                    producer_buffer_load_b_x8_lds(b_rsrc, m0_slot0, so, b_v);
                    barrier();
                    wait_vmcnt0();
                    barrier();
                }
                else
                {
                    barrier();
                    barrier();
                }
            }
            if(kt < n_stages)
            {
                barrier();
                barrier();
            }
        }
        else
        {
            // ---- Consumer waves wid = 0..7 --------------------------------
#pragma unroll
            for(index_t i = 0; i < G::kAccPerWave; ++i)
            {
                acc.v[i] = vec4_fp32{0.f, 0.f, 0.f, 0.f};
            }

            const uint32_t a_stride_b = (uint32_t)p.a_stride * 2u;
            uint32_t a_stride_desc    = 64u;
            while(a_stride_desc * 2u <= a_stride_b && a_stride_desc * 2u <= 0x2000u)
            {
                a_stride_desc *= 2u;
            }
            const uint32_t a_off_rem   = a_stride_b - a_stride_desc;
            const uint64_t a_total_64  = (uint64_t)p.m * (uint64_t)a_stride_b;
            const uint32_t a_size_b    = (uint32_t)(a_total_64 < 0xfffffff0ull ? a_total_64 : 0xfffffff0ull);
            const buffer_rsrc_t a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_b, true);

            const uint32_t row  = (uint32_t)(lane & 15);
            const uint32_t colg = (uint32_t)(lane >> 4);
            const int m0_row    = p.m_start + wid * (int)G::kWaveTileM + (int)row;
            const int m1_row    = m0_row + 16;

            const uint32_t idx0 = (m0_row < p.m) ? (uint32_t)m0_row : 0xffffffffu;
            const uint32_t idx1 = (m1_row < p.m) ? (uint32_t)m1_row : 0xffffffffu;
            const uint32_t off0 =
                (m0_row < p.m) ? ((uint32_t)m0_row * a_off_rem + colg * 16u) : 0u;
            const uint32_t off1 =
                (m1_row < p.m) ? ((uint32_t)m1_row * a_off_rem + colg * 16u) : 0u;

            uint64_t a_p0 = (uint64_t)idx0 | ((uint64_t)off0 << 32);
            uint64_t a_p1 = (uint64_t)idx1 | ((uint64_t)off1 << 32);
            asm volatile("" : "+v"(a_p0), "+v"(a_p1));

            const uint32_t rw    = (uint32_t)((lane >> 2) & 1);
            const uint32_t b_rd0 = (uint32_t)(1024 * (lane >> 3)) + 512u * rw;
            uint32_t rb_even     = b_rd0 + 16u * (4u * rw + (uint32_t)(lane & 3));
            uint32_t rb_odd      = b_rd0 + 16u * (4u * (1u - rw) + (uint32_t)(lane & 3));
            asm volatile("" : "+v"(rb_even), "+v"(rb_odd));

            stage16_t a_buf[2][2][G::kMTilesPerWave];
            stage16_t b_frag[2][8];

            // Prime A(0) into a_buf[0] while producer primes B(0) -> slot 0.
            consumer_load_a_x4_idxen<kASlc>(a_rsrc,
                                            a_p0,
                                            a_p1,
                                            0u,
                                            a_buf[0][0][0].d4,
                                            a_buf[0][1][0].d4,
                                            a_buf[0][0][1].d4,
                                            a_buf[0][1][1].d4);
            barrier();
            wait_vmcnt0();
            barrier();

            int kt = 0;
            if(wid < 4)
            {
#pragma unroll 1
                for(; kt + 1 < n_stages; kt += 2)
                {
                    consumer_run_c_stage<0, 0, true, 1>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                    consumer_run_c_stage<1, 1, true, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt + 1, n_stages);
                }
                if(kt < n_stages)
                {
                    consumer_run_c_stage<0, 0, false, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                }
            }
            else
            {
#pragma unroll 1
                for(; kt + 1 < n_stages; kt += 2)
                {
                    consumer_run_cp_stage<0, 0, true, 1>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                    consumer_run_cp_stage<1, 1, true, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt + 1, n_stages);
                }
                if(kt < n_stages)
                {
                    consumer_run_cp_stage<0, 0, false, 0>(
                        a_rsrc, a_p0, a_p1, rb_even, rb_odd, a_buf, b_frag, acc, kt, n_stages);
                }
            }
        }

        // Drain all 12 waves before consumer epilogue borrows the 64 KiB LDS.
        wait_lgkmcnt0();
        barrier();
    }
};

}   // namespace ck_tile

#pragma clang diagnostic pop
