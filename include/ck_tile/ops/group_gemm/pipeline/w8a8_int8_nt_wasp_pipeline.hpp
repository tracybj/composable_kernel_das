// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Info Technologies Co., Ltd.
// Adapted from CK BF16 WASP; origin and adaptation: docs/grouped_int8_nt_wasp_origin.json.
// INT8 doubles logical K per stage, preserving every physical byte layout.
#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_v3.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_v4.hpp"

namespace ck_tile {

template <index_t Rows>
struct Int8WaspAccTileCore
{
    static constexpr index_t kMIters = Rows / 16;
    static constexpr index_t kNIters = 2;

    using acc_vec_t = int32_t __attribute__((ext_vector_type(4)));
    acc_vec_t v[kMIters * kNIters];
};

namespace grouped_int8_nt_wasp_core_detail {

constexpr index_t kVmemSampleStage = 16;

// Buffer descriptor bit fields used by the gfx936/gfx938 buffer-load ISA.
constexpr uint32_t kBufferConfig              = 0x00020000u;
constexpr uint32_t kBufferStrideMask          = 0x3fffu;
constexpr uint32_t kBufferStrideShift         = 16;
constexpr uint32_t kBufferSwizzleEnable       = 1u << 30;
constexpr uint32_t kBufferOutOfBounds         = 0x80000000u;
constexpr uint32_t kBufferSwizzleGranuleBytes = 64;

struct WaspVmemSample
{
    uint64_t issue_to_wait_start = 0;
    uint64_t wait_cycles         = 0;
    uint64_t vmcnt4_cycles       = 0;
    uint64_t vmcnt2_cycles       = 0;
    uint32_t valid               = 0;
};

struct WaspVmemDiag
{
    uint64_t issued_at = 0;
    WaspVmemSample sample{};
    bool issued = false;
    bool valid  = false;
};

#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_VMEM_WAIT_COUNT)
__device__ static WaspVmemSample g_wasp_vmem_samples[1024 * 16];
#endif

CK_TILE_DEVICE uint64_t wasp_memtime()
{
    return static_cast<uint64_t>(__builtin_amdgcn_s_memtime());
}

using frag_a_t = int32_t __attribute__((ext_vector_type(2)));
using frag_c_t = int32_t __attribute__((ext_vector_type(4)));
using dword4_t = int32_t __attribute__((ext_vector_type(4)));

union alignas(16) stage16_t
{
    dword4_t d4;
    frag_a_t frag[2];
};
static_assert(sizeof(stage16_t) == 16, "16 B staging unit");

CK_TILE_DEVICE void ds_write_b128(uint32_t byte_addr, const dword4_t& v)
{
    asm volatile("ds_write_b128 %0, %1" ::"v"(byte_addr), "v"(v) : "memory");
}

CK_TILE_DEVICE frag_c_t mmac_i8(const frag_a_t& a, const frag_a_t& b, const frag_c_t& c)
{
    frag_c_t out = c;
    asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(out) : "v"(a), "v"(b) : "memory");
    return out;
}

CK_TILE_DEVICE dword4_t global_load_b128(const void* p)
{
    return *reinterpret_cast<const dword4_t*>(p);
}

using buffer_rsrc_t = int32_t __attribute__((ext_vector_type(4)));

CK_TILE_DEVICE buffer_rsrc_t wasp_make_buffer_rsrc(const void* ptr,
                                                   uint32_t stride_bytes,
                                                   uint32_t size_bytes,
                                                   bool allow_swizzle = true)
{
    buffer_rsrc_t r;
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0]                = static_cast<int32_t>(addr & 0xffffffffu);
    r[1]                = static_cast<int32_t>(addr >> 32);
    r[2]                = static_cast<int32_t>(size_bytes);
    r[3]                = kBufferConfig;

    uint32_t val = (stride_bytes & kBufferStrideMask) << kBufferStrideShift;
#if defined(__gfx936__) || defined(__gfx938__)
    if(allow_swizzle && (stride_bytes % kBufferSwizzleGranuleBytes) == 0u)
    {
        const uint32_t s64 = stride_bytes / kBufferSwizzleGranuleBytes;
        if((s64 & (s64 - 1u)) == 0u)
        {
            val |= kBufferSwizzleEnable;
        }
    }
#else
    (void)allow_swizzle;
#endif
    r[1] |= static_cast<int32_t>(val);
    return r;
}

// A lane writes 16 bytes. A wave therefore advances m0 by 64*16 = 0x400 bytes.
CK_TILE_DEVICE void wasp_buffer_load_x8_to_lds(buffer_rsrc_t rsrc,
                                               uint32_t lds_m0,
                                               uint32_t soffset,
                                               uint32_t v0,
                                               uint32_t v1,
                                               uint32_t v2,
                                               uint32_t v3,
                                               uint32_t v4,
                                               uint32_t v5,
                                               uint32_t v6,
                                               uint32_t v7)
{
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %2, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %3, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %4, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %5, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %6, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %7, %9, %10 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %8, %9, %10 offen lds\n"
                 :
                 : "v"(v0),
                   "s"(lds_m0),
                   "v"(v1),
                   "v"(v2),
                   "v"(v3),
                   "v"(v4),
                   "v"(v5),
                   "v"(v6),
                   "v"(v7),
                   "s"(rsrc),
                   "s"(soffset)
                 : "memory");
}

CK_TILE_DEVICE void wasp_buffer_load_x2_to_lds(buffer_rsrc_t rsrc,
                                               uint32_t lds_m0,
                                               uint32_t soffset,
                                               uint32_t v0,
                                               uint32_t v1)
{
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %3, %4 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %2, %3, %4 offen lds\n"
                 :: "v"(v0), "s"(lds_m0), "v"(v1), "s"(rsrc), "s"(soffset)
                 : "memory");
}

CK_TILE_DEVICE void wasp_buffer_load_x4_to_lds(buffer_rsrc_t rsrc,
                                               uint32_t lds_m0,
                                               uint32_t soffset,
                                               uint32_t v0,
                                               uint32_t v1,
                                               uint32_t v2,
                                               uint32_t v3)
{
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %5, %6 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %2, %5, %6 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %3, %5, %6 offen lds\n\t"
                 "s_add_u32 m0, m0, 0x400\n\t"
                 "buffer_load_dwordx4 %4, %5, %6 offen lds\n" ::"v"(v0),
                 "s"(lds_m0),
                 "v"(v1),
                 "v"(v2),
                 "v"(v3),
                 "s"(rsrc),
                 "s"(soffset)
                 : "memory");
}

CK_TILE_DEVICE void wasp_buffer_load_b128_x4_idxen_soff2(buffer_rsrc_t rsrc,
                                                         uint64_t p0,
                                                         uint64_t p1,
                                                         uint32_t s_col_base,
                                                         dword4_t& o0,
                                                         dword4_t& o1,
                                                         dword4_t& o2,
                                                         dword4_t& o3)
{
    asm volatile("buffer_load_dwordx4 %0, %4, %6, %7 idxen offen offset:0\n\t"
                 "buffer_load_dwordx4 %2, %5, %6, %7 idxen offen offset:0\n\t"
                 "buffer_load_dwordx4 %1, %4, %6, %7 idxen offen offset:64\n\t"
                 "buffer_load_dwordx4 %3, %5, %6, %7 idxen offen offset:64\n"
                 : "=&v"(o0), "=&v"(o1), "=&v"(o2), "=&v"(o3)
                 : "v"(p0), "v"(p1), "s"(rsrc), "s"(s_col_base)
                 : "memory");
}

CK_TILE_DEVICE dword4_t wasp_buffer_load_b128_idxen(buffer_rsrc_t rsrc,
                                                    uint64_t pair,
                                                    uint32_t soffset)
{
    dword4_t o;
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 idxen offen\n"
                 : "=v"(o)
                 : "v"(pair), "s"(rsrc), "s"(soffset)
                 : "memory");
    return o;
}

CK_TILE_DEVICE void wasp_barrier()
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier\n");
    __builtin_amdgcn_sched_barrier(0);
}

CK_TILE_DEVICE void wasp_barrier_maybe() { wasp_barrier(); }

CK_TILE_DEVICE void wasp_sync_lds()
{
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
}

CK_TILE_DEVICE void wasp_sync_lds_maybe() { wasp_sync_lds(); }

template <int PRIO>
CK_TILE_DEVICE void wasp_set_prio()
{
    static_assert(PRIO >= 0 && PRIO <= 3, "s_setprio operand must be 0..3");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_setprio %0" ::"n"(PRIO));
    __builtin_amdgcn_sched_barrier(0);
}

CK_TILE_DEVICE void wasp_wait_vmcnt0() { asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory"); }

CK_TILE_DEVICE void wasp_wait_vmcnt0(WaspVmemDiag& diag, index_t stage)
{
#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_VMEM_WAIT_COUNT)
    if(stage == kVmemSampleStage && diag.issued)
    {
        const uint64_t wait_start = wasp_memtime();
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        const uint64_t wait_end         = wasp_memtime();
        diag.sample.issue_to_wait_start = wait_start - diag.issued_at;
        diag.sample.wait_cycles         = wait_end - wait_start;
        diag.sample.valid               = 1;
        diag.valid                      = true;
        return;
    }
#else
    (void)diag;
    (void)stage;
#endif
    wasp_wait_vmcnt0();
}

// Diagnostic waits sample the same outstanding producer loads at vmcnt 4, 2 and 0.
// The final wait completes all global loads before the publication barrier.
CK_TILE_DEVICE void wasp_wait_vmcnt0_producer(WaspVmemDiag& diag, index_t stage)
{
#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_VMEM_WAIT_COUNT)
    if(stage == kVmemSampleStage && diag.issued)
    {
        const uint64_t wait_start = wasp_memtime();
        asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
        diag.sample.vmcnt4_cycles = wasp_memtime() - wait_start;
        asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
        diag.sample.vmcnt2_cycles = wasp_memtime() - wait_start;
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        const uint64_t wait_end         = wasp_memtime();
        diag.sample.issue_to_wait_start = wait_start - diag.issued_at;
        diag.sample.wait_cycles         = wait_end - wait_start;
        diag.sample.valid               = 1;
        diag.valid                      = true;
        return;
    }
#else
    (void)diag;
    (void)stage;
#endif
    wasp_wait_vmcnt0();
}

#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_DUMP_A_STAGE)

__device__ static unsigned short g_wasp_a_dump[2 * 256 * 64];

CK_TILE_DEVICE void take_a_stage_snapshot(int slot, const char* lds)
{
    const index_t lane = ck_tile::get_lane_id();
    const unsigned short* src =
        reinterpret_cast<const unsigned short*>(lds + slot * 32768 + lane * 512);
    for(index_t i = 0; i < 256; ++i)
    {
        g_wasp_a_dump[slot * 256 * 64 + lane * 256 + i] = src[i];
    }
}
#endif

} // namespace grouped_int8_nt_wasp_core_detail

template <typename Problem,
          typename Policy        = GemmPipelineAgBgCrCompV4DefaultPolicy,
          index_t ConsumerSplit  = 8,
          index_t AReadBatch     = 1,
          bool APrefetch         = false,
          bool OneBarrier        = false,
          index_t RecordCap      = 0,
          bool EarlyB            = false,
          index_t BAddress       = 0,
          bool MaskInactiveN     = false,
          bool SingleB           = false,
          bool CrossHalfPrefetch = false,
          bool OverlapA1         = false,
          bool PackedInt4Weight  = false,
          index_t KTeams         = 1,
          bool WidePackedB        = false,
          bool BatchKHalfReads     = false,
          bool MaskPackedNTail     = false,
          bool PipelineKTail       = false,
          index_t PackedAReadBatch = 0,
          bool WideB512            = false,
          index_t ProdWavesOverride = 0,
          bool DeepPackedTail       = false>
struct GroupedInt8NtWaspPipeline : public GemmPipelineAgBgCrCompV3<Problem, Policy>
{
    using Base = GemmPipelineAgBgCrCompV3<Problem, Policy>;

    using BlockGemmShape = remove_cvref_t<typename Problem::BlockGemmShape>;
    using ADataType      = remove_cvref_t<typename Problem::ADataType>;
    using BDataType      = remove_cvref_t<typename Problem::BDataType>;

    static constexpr index_t kNumProducerWaves =
        ProdWavesOverride > 0 ? ProdWavesOverride
                              : (BlockGemmShape::kM <= 64 ? 1 : BlockGemmShape::kM / 64);
    static constexpr index_t kNumConsumerWaves = BlockGemmShape::kN / 32;

    static constexpr index_t kConsumerSplitWave = ConsumerSplit;

    static constexpr index_t kNumWavesTotal = kNumProducerWaves + kNumConsumerWaves;

    static constexpr index_t BlockSize = KTeams * kNumWavesTotal * get_warp_size();
    static constexpr index_t KTeamCount = KTeams;
    static_assert(KTeams == 1 ||
                  (PackedInt4Weight && MaskInactiveN && (KTeams == 2 || KTeams == 4)));

    static_assert(BlockGemmShape::NumWarps == kNumConsumerWaves,
                  "WASP: the tile warp grid must be exactly the consumer waves");
    static_assert(BlockSize <= 1024, "WASP workgroup exceeds device block limit");

    static constexpr index_t BAddressMode = BAddress;
    // Each A fragment spans 16 rows at a physical pitch of 128 INT8 bytes.
    static constexpr index_t kMmacRows                = 16;
    static constexpr index_t kAFragmentRowStrideBytes = kMmacRows * 128;
    static_assert(RecordCap == 0 || RecordCap == 1024,
                  "RecordCap supports physical stride (0) or a 1024-byte cap");
    static constexpr index_t kRecordStrideExponentCount = 11; // 2^0 through 2^10.

    static constexpr index_t kStageK       = 128;
    static constexpr index_t kPassK        = 64;
    static constexpr index_t kNumStages    = 2;
    static constexpr index_t kProdSlabRows = BlockGemmShape::kM / kNumProducerWaves;

    static constexpr index_t kWaveN         = BlockGemmShape::kN / kNumConsumerWaves;
    static constexpr index_t kProdSlabBytes = kProdSlabRows * kStageK * sizeof(ADataType);
    static constexpr index_t kAStageBytes   = kNumProducerWaves * kProdSlabBytes;
    static constexpr bool kUseWideB512 =
        WideB512 && PackedInt4Weight && WidePackedB && KTeams == 1 && BAddress != 0 &&
        !PipelineKTail && !BatchKHalfReads && !MaskPackedNTail &&
        BlockGemmShape::kM <= 128 && (kNumConsumerWaves <= 8 || kNumConsumerWaves == 12);
    static constexpr index_t kWideBBytesPerWarp = 4096;
    static constexpr index_t kWideBFullLdsBytes =
        kNumStages * kAStageBytes + kNumConsumerWaves * kWideBBytesPerWarp;
    static constexpr index_t kWideBHalfLdsBytes =
        kNumStages * kAStageBytes + (kNumConsumerWaves / 2) * kWideBBytesPerWarp;
    static constexpr bool kWideB512HalfXpose =
        kUseWideB512 && ((kNumConsumerWaves % 2) == 0) &&
        (kWideBFullLdsBytes > 65536 ||
         (65536 / kWideBHalfLdsBytes) > (65536 / kWideBFullLdsBytes));
    static constexpr index_t kWideBSlots =
        kWideB512HalfXpose ? (kNumConsumerWaves / 2) : kNumConsumerWaves;
    static constexpr index_t kTeamLdsBytes =
        kNumStages * kAStageBytes + (kUseWideB512 ? kWideBSlots * kWideBBytesPerWarp : 0);
    static constexpr index_t kConsumerThreads = kNumConsumerWaves * get_warp_size();
    static constexpr index_t kPartialBytes = (KTeams - 1) * kConsumerThreads *
                                             sizeof(Int8WaspAccTileCore<BlockGemmShape::kM>);
    static constexpr index_t kWaspLdsBytes =
        KTeams * kTeamLdsBytes > kPartialBytes ? KTeams * kTeamLdsBytes : kPartialBytes;

    static_assert(kProdSlabBytes * kNumProducerWaves == kAStageBytes, "A stage budget");
    static_assert(BlockGemmShape::kK == kStageK, "block K must equal the A-stage depth");
    static_assert(BlockGemmShape::kM == kNumProducerWaves * kProdSlabRows,
                  "A rows are split evenly across the producer waves");
    static_assert(BlockGemmShape::kN == kNumConsumerWaves * 32,
                  "each consumer wave owns a 32 wide N stripe");

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return kWaspLdsBytes; }

    using AccTile = Int8WaspAccTileCore<BlockGemmShape::kM>;

    static constexpr bool IsWaspPipeline = true;
    static constexpr bool MasksInactiveN = MaskInactiveN;
    static constexpr bool ReadsPackedInt4 = PackedInt4Weight;
    static constexpr bool HasPipelineKTail = PipelineKTail;
    static_assert(!PipelineKTail || (WidePackedB && KTeams == 1));
    static_assert(!PackedInt4Weight || (BAddress != 0 && !CrossHalfPrefetch));
    static_assert(!MaskPackedNTail || (PackedInt4Weight && MaskInactiveN));
    static_assert(!WidePackedB || (PackedInt4Weight && APrefetch && !EarlyB));
    static_assert(!BatchKHalfReads ||
                  (WidePackedB && OneBarrier && !SingleB && AccTile::kMIters == 1 &&
                   AReadBatch == 1));

    struct AProdSrc
    {
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t rsrc;
        uint32_t v_off[kProdSlabRows / 8];
    };

    template <typename ADataTypePtr>
    CK_TILE_DEVICE AProdSrc
    make_a_prod_src(const ADataTypePtr* a_base, index_t lda, index_t m_valid, index_t wid) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;

        const index_t lane = get_lane_id();

        const index_t row_group = lane >> 3;
        const index_t chunk     = lane & 7;
#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_REVERSE_PRODUCER_SLAB)

        const index_t slab_id = kNumProducerWaves - 1 - wid;
#else
        const index_t slab_id = wid;
#endif
        const index_t row_base = slab_id * kProdSlabRows;

        const uint32_t pitch_bytes = static_cast<uint32_t>(lda) * sizeof(ADataType);
        const uint32_t size_bytes =
            static_cast<uint32_t>((m_valid > 0 ? m_valid : 0)) * pitch_bytes;

        AProdSrc s;
        s.rsrc = wasp_make_buffer_rsrc(a_base, pitch_bytes, size_bytes, false);

        const uint32_t k_in_panel = static_cast<uint32_t>((chunk ^ row_group) * 16);
#pragma unroll
        for(index_t i = 0; i < kProdSlabRows / 8; ++i)
        {
            const index_t row = row_base + i * 8 + row_group;
            const uint32_t v  = static_cast<uint32_t>(row) * pitch_bytes + k_in_panel;
            s.v_off[i]        = (row < m_valid) ? v : (v | kBufferOutOfBounds);
        }

#pragma unroll
        for(index_t i = 0; i < kProdSlabRows / 8; ++i)
        {
            asm volatile("" : "+v"(s.v_off[i]));
        }
        return s;
    }
    CK_TILE_DEVICE void
    producer_fill(const AProdSrc& src, index_t k_stage, index_t wid, uint32_t lds_base) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;

        const index_t slot = (k_stage % kNumStages) * kAStageBytes;

        const uint32_t soffset = static_cast<uint32_t>(k_stage * kStageK) * sizeof(ADataType);
        const uint32_t m0      = lds_base + static_cast<uint32_t>(slot + wid * kProdSlabBytes);

        if constexpr(kProdSlabRows == 16)
            wasp_buffer_load_x2_to_lds(src.rsrc, m0, soffset, src.v_off[0], src.v_off[1]);
        else if constexpr(kProdSlabRows == 32)
            wasp_buffer_load_x4_to_lds(
                src.rsrc, m0, soffset, src.v_off[0], src.v_off[1], src.v_off[2], src.v_off[3]);
        else
        {
            wasp_buffer_load_x8_to_lds(src.rsrc,
                                       m0,
                                       soffset,
                                       src.v_off[0],
                                       src.v_off[1],
                                       src.v_off[2],
                                       src.v_off[3],
                                       src.v_off[4],
                                       src.v_off[5],
                                       src.v_off[6],
                                       src.v_off[7]);
        }
    }
    using BBuf = grouped_int8_nt_wasp_core_detail::stage16_t[2][AccTile::kNIters];
    struct AReadBases
    {
        uint32_t low_k_half, high_k_half;
    };
    // The two descriptors address adjacent N16 fragments of one consumer stripe.
    struct BPairs
    {
        uint64_t first_n_fragment, second_n_fragment;
        index_t tail_stage, tail_bytes;
    };
    CK_TILE_DEVICE void
    load_B_stage(grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
                 const BPairs& bp,
                 index_t k_stage,
                 BBuf& buf,
                 grouped_int8_nt_wasp_core_detail::WaspVmemDiag& vmem_diag) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        if constexpr(PackedInt4Weight)
        {
            constexpr uint32_t PackedK = kStageK / 2;
            const uint32_t s_col_base = static_cast<uint32_t>(k_stage) * PackedK;
            const uint32_t p0 = static_cast<uint32_t>(bp.first_n_fragment);
            const uint32_t p1 = static_cast<uint32_t>(bp.second_n_fragment);
            if constexpr(PipelineKTail)
            {
                if(k_stage == bp.tail_stage)
                {
                    const index_t kg = get_lane_id() / 16;
                    // One lane owns two packed K16 fragments. Mask each
                    // fragment independently so it cannot read into the next row.
                    const index_t low = kg * 16;
                    const index_t high = low + 8;
                    const uint32_t p0l = low < bp.tail_bytes ? p0 : kBufferOutOfBounds;
                    const uint32_t p1l = low < bp.tail_bytes ? p1 : kBufferOutOfBounds;
                    const uint32_t p0h = high < bp.tail_bytes ? p0 : kBufferOutOfBounds;
                    const uint32_t p1h = high < bp.tail_bytes ? p1 : kBufferOutOfBounds;
                    asm volatile(
                        "buffer_load_dwordx2 %0, %4, %8, %9 offen\n\t"
                        "buffer_load_dwordx2 %1, %5, %8, %9 offen\n\t"
                        "buffer_load_dwordx2 %2, %6, %8, %9 offen offset:8\n\t"
                        "buffer_load_dwordx2 %3, %7, %8, %9 offen offset:8"
                        : "=&v"(buf[0][0].frag[0]), "=&v"(buf[0][1].frag[0]),
                          "=&v"(buf[0][0].frag[1]), "=&v"(buf[0][1].frag[1])
                        : "v"(p0l), "v"(p1l), "v"(p0h), "v"(p1h), "s"(b_rsrc), "s"(s_col_base)
                        : "memory");
                    return;
                }
            }
            if constexpr(WidePackedB)
            {
                // Each vector contains all K fragments for this lane of one
                // N16 tile. Read the original packed row as a single vector.
                asm volatile(
                    "buffer_load_dwordx4 %0, %2, %4, %5 offen\n\t"
                    "buffer_load_dwordx4 %1, %3, %4, %5 offen"
                    : "=&v"(buf[0][0].d4), "=&v"(buf[0][1].d4)
                    : "v"(p0), "v"(p1), "s"(b_rsrc), "s"(s_col_base)
                    : "memory");
            }
            else
            {
                asm volatile(
                    "buffer_load_dwordx2 %0, %4, %6, %7 offen offset:0\n\t"
                    "buffer_load_dwordx2 %2, %5, %6, %7 offen offset:0\n\t"
                    "buffer_load_dwordx2 %1, %4, %6, %7 offen offset:32\n\t"
                    "buffer_load_dwordx2 %3, %5, %6, %7 offen offset:32\n"
                    : "=&v"(buf[0][0].frag[0]), "=&v"(buf[1][0].frag[0]),
                      "=&v"(buf[0][1].frag[0]), "=&v"(buf[1][1].frag[0])
                    : "v"(p0), "v"(p1), "s"(b_rsrc), "s"(s_col_base)
                    : "memory");
            }
            (void)vmem_diag;
            return;
        }
        const uint32_t s_col_base = static_cast<uint32_t>(k_stage * kStageK) * sizeof(ADataType);
        if constexpr(BAddress != 0)
        {
            const uint32_t p0 = static_cast<uint32_t>(bp.first_n_fragment),
                           p1 = static_cast<uint32_t>(bp.second_n_fragment);
            asm volatile(
                "buffer_load_dwordx4 %0, %4, %6, %7 offen offset:0\n\t"
                "buffer_load_dwordx4 %2, %5, %6, %7 offen offset:0\n\t"
                "buffer_load_dwordx4 %1, %4, %6, %7 offen offset:64\n\t"
                "buffer_load_dwordx4 %3, %5, %6, %7 offen offset:64\n"
                : "=&v"(buf[0][0].d4), "=&v"(buf[1][0].d4), "=&v"(buf[0][1].d4), "=&v"(buf[1][1].d4)
                : "v"(p0), "v"(p1), "s"(b_rsrc), "s"(s_col_base)
                : "memory");
            (void)vmem_diag;
            return;
        }
        wasp_buffer_load_b128_x4_idxen_soff2(b_rsrc,
                                             bp.first_n_fragment,
                                             bp.second_n_fragment,
                                             s_col_base,
                                             buf[0][0].d4,
                                             buf[1][0].d4,
                                             buf[0][1].d4,
                                             buf[1][1].d4);
#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_VMEM_WAIT_COUNT)
        if(k_stage == grouped_int8_nt_wasp_core_detail::kVmemSampleStage)
        {
            vmem_diag.issued_at = grouped_int8_nt_wasp_core_detail::wasp_memtime();
            vmem_diag.issued    = true;
        }
#else
        (void)vmem_diag;
#endif
    }
    template <int OFF>
    CK_TILE_DEVICE void read_prefetch(uint32_t addr,
                                      grouped_int8_nt_wasp_core_detail::dword4_t& out) const
    {
        asm volatile("ds_read_b128 %0, %1 offset:%c2"
                     : "=&v"(out)
                     : "v"(addr), "n"(OFF)
                     : "memory");
    }
    static_assert(ConsumerSplit == kNumConsumerWaves && OneBarrier,
                  "WASP core uses uniform consumers and one publication barrier per stage");
    static_assert(AReadBatch > 0 && (AReadBatch & (AReadBatch - 1)) == 0 &&
                      AccTile::kMIters % AReadBatch == 0,
                  "A-read batch must divide M fragments");
    static_assert(BlockGemmShape::kM == 16 || BlockGemmShape::kM == 32 ||
                  BlockGemmShape::kM == 64 ||
                  BlockGemmShape::kM == 128 || BlockGemmShape::kM == 256);
    static_assert(!CrossHalfPrefetch || (APrefetch && OneBarrier && !EarlyB && !SingleB),
                  "cross-half schedule keeps the established late double-B protocol");
    template <index_t SLOT, bool H1, bool PermutedA = false>
    CK_TILE_DEVICE void consume_short(const AReadBases& rb,
                                      const grouped_int8_nt_wasp_core_detail::stage16_t (&packed)[2],
                                      AccTile& acc,
                                      grouped_int8_nt_wasp_core_detail::WaspVmemDiag* diag = nullptr,
                                      index_t k_stage = 0) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        stage16_t prefetched_a[2][AReadBatch];
        const uint32_t a_read_base = H1 ? rb.high_k_half : rb.low_k_half;
        const auto preload_a = [&]() {
            static_for<0, AReadBatch, 1>{}([&](auto rr) {
                constexpr int i = decltype(rr)::value;
                read_prefetch<SLOT + i * kAFragmentRowStrideBytes>(a_read_base,
                                                                  prefetched_a[0][i].d4);
            });
        };
        if constexpr(WidePackedB)
        {
            preload_a();
            if constexpr(!H1 && !PermutedA)
                wasp_wait_vmcnt0(*diag, k_stage);
        }
        stage16_t expanded[2];
        const stage16_t* b = packed;
        if constexpr(PackedInt4Weight)
        {
            static_for<0, 2, 1>{}([&](auto tile) {
                constexpr int n = decltype(tile)::value;
                static_for<0, 2, 1>{}([&](auto word) {
                    constexpr int k = decltype(word)::value;
                    constexpr uint32_t Mask = 0xf0f0f0f0u;
                    const uint32_t raw = packed[n].frag[WidePackedB && H1 ? 1 : 0][k];
                    const uint32_t evens = raw & Mask, odds = (raw << 4) & Mask;
                    if constexpr(PermutedA)
                        expanded[n].frag[k] = frag_a_t{int32_t(evens), int32_t(odds)};
                    else
                        expanded[n].frag[k] = frag_a_t{
                            int32_t(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                            int32_t(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                });
            });
            b = expanded;
        }
        if constexpr(!APrefetch)
        {
            static_for<0, AccTile::kMIters / AReadBatch, 1>{}([&](auto gg) {
                constexpr int base_m = decltype(gg)::value * AReadBatch;
                stage16_t a[AReadBatch];
                const uint32_t base = H1 ? rb.high_k_half : rb.low_k_half;
                static_for<0, AReadBatch, 1>{}([&](auto rr) {
                    constexpr int i = decltype(rr)::value;
                    asm volatile("ds_read_b128 %0, %1 offset:%c2"
                                 : "=&v"(a[i].d4)
                                 : "v"(base), "n"(SLOT + (base_m + i) * kAFragmentRowStrideBytes)
                                 : "memory");
                });
                // Consume this LDS batch only after its reads complete.
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                static_for<0, 2, 1>{}([&](auto kk) {
                    constexpr int k = decltype(kk)::value;
                    static_for<0, AReadBatch, 1>{}([&](auto rr) {
                        constexpr int i = decltype(rr)::value;
                        static_for<0, 2, 1>{}([&](auto nn) {
                            constexpr int n = decltype(nn)::value;
                            acc.v[(base_m + i) * 2 + n] =
                                mmac_i8(a[i].frag[k], b[n].frag[k], acc.v[(base_m + i) * 2 + n]);
                        });
                    });
                });
            });
        }
        else
        {
            auto& a = prefetched_a;
            if constexpr(!WidePackedB)
                preload_a();
            static_for<0, AccTile::kMIters / AReadBatch, 1>{}([&](auto gg) {
                constexpr int group = decltype(gg)::value, slot = group % 2,
                              base_m = group * AReadBatch;
                // Consume this LDS batch only after its reads complete.
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if constexpr(group + 1 < AccTile::kMIters / AReadBatch)
                {
                    static_for<0, AReadBatch, 1>{}([&](auto rr) {
                        constexpr int i = decltype(rr)::value;
                        read_prefetch<SLOT + (base_m + AReadBatch + i) * kAFragmentRowStrideBytes>(
                            a_read_base, a[slot ^ 1][i].d4);
                    });
                }
                static_for<0, 2, 1>{}([&](auto kk) {
                    constexpr int k = decltype(kk)::value;
                    static_for<0, AReadBatch, 1>{}([&](auto rr) {
                        constexpr int i = decltype(rr)::value;
                        static_for<0, 2, 1>{}([&](auto nn) {
                            constexpr int n             = decltype(nn)::value;
                            acc.v[(base_m + i) * 2 + n] = mmac_i8(
                                a[slot][i].frag[k], b[n].frag[k], acc.v[(base_m + i) * 2 + n]);
                        });
                    });
                });
            });
        }
    }
    template <index_t CUR>
    CK_TILE_DEVICE void consume_low_k_half(
        index_t consumer_id,
        index_t k_stage,
        index_t num_loop,
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
        const BPairs& b_pairs,
        const AReadBases& a_rb,
        grouped_int8_nt_wasp_core_detail::stage16_t (&b_regs)[2][2][AccTile::kNIters],
        grouped_int8_nt_wasp_core_detail::stage16_t (&a_regs)[AccTile::kMIters],
        grouped_int8_nt_wasp_core_detail::WaspVmemDiag& vmem_diag,
        AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        (void)consumer_id;
        (void)num_loop;
        constexpr index_t SLOT  = CUR * kAStageBytes;
        constexpr index_t BSlot = SingleB ? 0 : CUR;

        if constexpr(!WidePackedB)
            grouped_int8_nt_wasp_core_detail::wasp_wait_vmcnt0(vmem_diag, k_stage);
        // The opposite B register slot is free after the previous stage. Issue
        // the next read before low+high MMAC instead of before high alone.
        if constexpr(EarlyB && !SingleB)
            if(k_stage + 1 < num_loop)
                load_B_stage(b_rsrc, b_pairs, k_stage + 1, b_regs[CUR ^ 1], vmem_diag);
        consume_short<SLOT, false>(a_rb, b_regs[BSlot][0], acc, &vmem_diag, k_stage);
    }
    template <index_t CUR>
    CK_TILE_DEVICE void consume_high_k_half(
        index_t consumer_id,
        index_t k_stage,
        index_t num_loop,
        const AReadBases& a_rb,
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
        const BPairs& b_pairs,
        grouped_int8_nt_wasp_core_detail::stage16_t (&b_regs)[2][2][AccTile::kNIters],
        grouped_int8_nt_wasp_core_detail::stage16_t (&a_regs)[AccTile::kMIters],
        grouped_int8_nt_wasp_core_detail::WaspVmemDiag& vmem_diag,
        AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        constexpr index_t SLOT  = CUR * kAStageBytes;
        constexpr index_t BSlot = SingleB ? 0 : CUR;
        (void)consumer_id;

        if constexpr(!EarlyB && !SingleB)
            if(k_stage + 1 < num_loop)
                load_B_stage(b_rsrc, b_pairs, k_stage + 1, b_regs[CUR ^ 1], vmem_diag);
        consume_short<SLOT, true>(a_rb, b_regs[BSlot][WidePackedB ? 0 : 1], acc);
        if constexpr(SingleB)
            // Both K halves have completed their final MMAC use. Only now may
            // the next B stage overwrite slot0. A still has two LDS slots.
            if(k_stage + 1 < num_loop)
                load_B_stage(b_rsrc, b_pairs, k_stage + 1, b_regs[0], vmem_diag);
    }
    // Carry the first high-K64 A batch across the final low-K64 MMAC group.
    // Only register prefetch lifetime changes; A-slot publication/retirement
    // remains one barrier per K128 stage.
    template <index_t CUR>
    CK_TILE_DEVICE void consume_k_stage_with_cross_half_prefetch(
        index_t k_stage,
        index_t num_loop,
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
        const BPairs& b_pairs,
        const AReadBases& rb,
        grouped_int8_nt_wasp_core_detail::stage16_t (&b)[2][2][AccTile::kNIters],
        grouped_int8_nt_wasp_core_detail::WaspVmemDiag& diag,
        AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        constexpr int Groups   = AccTile::kMIters / AReadBatch;
        constexpr index_t SLOT = CUR * kAStageBytes;
        stage16_t a[2][AReadBatch];
        static_for<0, AReadBatch, 1>{}([&](auto rr) {
            constexpr int i = decltype(rr)::value;
            read_prefetch<SLOT + i * kAFragmentRowStrideBytes>(rb.low_k_half, a[0][i].d4);
        });
        if constexpr(OverlapA1 && Groups > 1)
        {
            static_for<0, AReadBatch, 1>{}([&](auto rr) {
                constexpr int i = decltype(rr)::value;
                read_prefetch<SLOT + (AReadBatch + i) * kAFragmentRowStrideBytes>(
                    rb.low_k_half, a[1][i].d4);
            });
        }
        asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
        static_for<0, 2, 1>{}([&](auto hh) {
            constexpr int H = decltype(hh)::value;
            // low fragments are dead, high current-B remains live until wasp_wait_vmcnt0.
            if constexpr(H == 1)
            {
                wasp_wait_vmcnt0(diag, k_stage);
                if(k_stage + 1 < num_loop)
                    load_B_stage(b_rsrc, b_pairs, k_stage + 1, b[CUR ^ 1], diag);
            }
            static_for<0, Groups, 1>{}([&](auto gg) {
                constexpr int G = decltype(gg)::value, slot = (H * Groups + G) % 2,
                              base_m = G * AReadBatch;
                if constexpr(G + 1 < Groups)
                {
                    if constexpr(!(OverlapA1 && H == 0 && G == 0))
                    {
                        const uint32_t base = H ? rb.high_k_half : rb.low_k_half;
                        static_for<0, AReadBatch, 1>{}([&](auto rr) {
                            constexpr int i = decltype(rr)::value;
                            read_prefetch<SLOT + (base_m + AReadBatch + i) * kAFragmentRowStrideBytes>(
                                base, a[slot ^ 1][i].d4);
                        });
                    }
                    asm volatile("s_waitcnt lgkmcnt(%0)" : : "n"(AReadBatch) : "memory");
                }
                else if constexpr(H == 0)
                {
                    static_for<0, AReadBatch, 1>{}([&](auto rr) {
                        constexpr int i = decltype(rr)::value;
                        read_prefetch<SLOT + i * kAFragmentRowStrideBytes>(rb.high_k_half,
                                                                           a[slot ^ 1][i].d4);
                    });
                    asm volatile("s_waitcnt lgkmcnt(%0)" : : "n"(AReadBatch) : "memory");
                }
                else
                {
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
                static_for<0, 2, 1>{}([&](auto kk) {
                    constexpr int K = decltype(kk)::value;
                    static_for<0, AReadBatch, 1>{}([&](auto rr) {
                        constexpr int i = decltype(rr)::value;
                        static_for<0, 2, 1>{}([&](auto nn) {
                            constexpr int N             = decltype(nn)::value;
                            acc.v[(base_m + i) * 2 + N] = mmac_i8(a[slot][i].frag[K],
                                                                  b[CUR][H][N].frag[K],
                                                                  acc.v[(base_m + i) * 2 + N]);
                        });
                    });
                });
            });
        });
    }
    // A 16-row tile has one A fragment per K half. Issue both LDS reads
    // before unpacking B so the four MMAC steps share one LDS wait.
    template <index_t Slot>
    CK_TILE_DEVICE void consume_k_stage_with_batched_half_reads(
        index_t stage,
        index_t num_loop,
        const AReadBases& a_rb,
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
        const BPairs& b_pairs,
        grouped_int8_nt_wasp_core_detail::stage16_t (&b_regs)[2][2][AccTile::kNIters],
        grouped_int8_nt_wasp_core_detail::WaspVmemDiag& diag,
        AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        constexpr index_t AOffset = Slot * kAStageBytes;
        stage16_t a[2];
        read_prefetch<AOffset>(a_rb.low_k_half, a[0].d4);
        read_prefetch<AOffset>(a_rb.high_k_half, a[1].d4);

        wasp_wait_vmcnt0(diag, stage);
        if(stage + 1 < num_loop)
            load_B_stage(b_rsrc, b_pairs, stage + 1, b_regs[Slot ^ 1], diag);

        stage16_t unpacked[2][2];
        static_for<0, 2, 1>{}([&](auto half) {
            constexpr index_t h = decltype(half)::value;
            static_for<0, 2, 1>{}([&](auto tile) {
                constexpr index_t n = decltype(tile)::value;
                static_for<0, 2, 1>{}([&](auto word) {
                    constexpr index_t k = decltype(word)::value;
                    const uint32_t raw   = b_regs[Slot][0][n].frag[h][k];
                    const uint32_t evens = raw & 0xf0f0f0f0u;
                    const uint32_t odds  = (raw << 4) & 0xf0f0f0f0u;
                    unpacked[h][n].frag[k] = frag_a_t{
                        static_cast<int32_t>(__builtin_amdgcn_perm(odds, evens, 0x05010400u)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(odds, evens, 0x07030602u))};
                });
            });
        });

        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        static_for<0, 2, 1>{}([&](auto half) {
            constexpr index_t h = decltype(half)::value;
            static_for<0, 2, 1>{}([&](auto step) {
                constexpr index_t k = decltype(step)::value;
                static_for<0, 2, 1>{}([&](auto tile) {
                    constexpr index_t n = decltype(tile)::value;
                    acc.v[n] = mmac_i8(a[h].frag[k], unpacked[h][n].frag[k], acc.v[n]);
                });
            });
        });
    }

    template <index_t Slot>
    CK_TILE_DEVICE void consume_stage_batched_a(
        index_t stage,
        index_t num_loop,
        const AReadBases& a_rb,
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
        const BPairs& b_pairs,
        grouped_int8_nt_wasp_core_detail::stage16_t (&b_regs)[2][2][AccTile::kNIters],
        grouped_int8_nt_wasp_core_detail::WaspVmemDiag& diag,
        AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        constexpr index_t Rows = AccTile::kMIters;
        constexpr index_t Offset = Slot * kAStageBytes;
        constexpr index_t Batch = PackedAReadBatch;
        static_assert(AccTile::kNIters == 2 && Rows % Batch == 0);
        // Batch LDS reads for both K halves. Keep batches small on taller
        // tiles when the additional A registers would limit occupancy.
        stage16_t a[2][Batch];
        stage16_t expanded[2][2];
        const auto read_a = [&](auto block, auto half) {
            constexpr int g = decltype(block)::value;
            constexpr int h = decltype(half)::value;
            const uint32_t addr = h == 0 ? a_rb.low_k_half : a_rb.high_k_half;
            static_for<0, Batch, 1>{}([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                read_prefetch<Offset + (g * Batch + i) * kAFragmentRowStrideBytes>(
                    addr, a[h][i].d4);
            });
        };
        const auto calc = [&](auto block, auto half) {
            constexpr int g = decltype(block)::value;
            constexpr int h = decltype(half)::value;
            static_for<0, 2, 1>{}([&](auto kk) {
                constexpr int k = decltype(kk)::value;
                static_for<0, Batch, 1>{}([&](auto rr) {
                    constexpr int r = decltype(rr)::value;
                    static_for<0, 2, 1>{}([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        auto& out = acc.v[(g * Batch + r) * 2 + c];
                        out = mmac_i8(a[h][r].frag[k], expanded[h][c].frag[k], out);
                    });
                });
            });
        };
        read_a(number<0>{}, number<0>{});
        read_a(number<0>{}, number<1>{});
        wasp_wait_vmcnt0(diag, stage);
        // The other B register buffer can be filled while we unpack this
        // stage and compute. B is still loaded from the original NT layout.
        if(stage + 1 < num_loop)
            load_B_stage(b_rsrc, b_pairs, stage + 1, b_regs[Slot ^ 1], diag);

        static_for<0, 2, 1>{}([&](auto hh) {
            constexpr int h = decltype(hh)::value;
            static_for<0, 2, 1>{}([&](auto cc) {
                constexpr int c = decltype(cc)::value;
                static_for<0, 2, 1>{}([&](auto kk) {
                    constexpr int k = decltype(kk)::value;
                    constexpr uint32_t Mask = 0xf0f0f0f0u;
                    const uint32_t packed = b_regs[Slot][0][c].frag[h][k];
                    const uint32_t even = packed & Mask;
                    const uint32_t odd = (packed << 4) & Mask;
                    expanded[h][c].frag[k] = frag_a_t{
                        static_cast<int32_t>(__builtin_amdgcn_perm(odd, even, 0x05010400u)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
                });
            });
        });
        static_for<0, Rows / Batch, 1>{}([&](auto gg) {
            constexpr int g = decltype(gg)::value;
            if constexpr(g != 0)
            {
                read_a(gg, number<0>{});
                read_a(gg, number<1>{});
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            calc(gg, number<0>{});
            calc(gg, number<1>{});
        });
    }
    CK_TILE_DEVICE void
    consumer_run_wideb512(index_t consumer_id,
                          index_t num_loop,
                          uint32_t lane,
                          char* lds,
                          const AReadBases& a_rb,
                          grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
                          uint32_t b_pitch_bytes,
                          grouped_int8_nt_wasp_core_detail::WaspVmemDiag& vmem_diag,
                          AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        constexpr int KSteps          = 4;
        constexpr uint32_t PackedBK   = 256;
        constexpr uint32_t BCols      = 16;
        const uint32_t lds_slot_id    = kWideB512HalfXpose
                                            ? static_cast<uint32_t>(consumer_id % (kNumConsumerWaves > 1 ? kNumConsumerWaves / 2 : 1))
                                            : static_cast<uint32_t>(consumer_id);
        const uint32_t lds_xpose_warp = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)) +
                                        2u * kAStageBytes + lds_slot_id * kWideBBytesPerWarp;
        const uint32_t b_r_local    = lane / BCols;
        const uint32_t b_c_local    = lane % BCols;
        const uint32_t b_row_base   = static_cast<uint32_t>(consumer_id) * 32u + b_r_local;
        const uint32_t b_voff_nt0   = b_row_base * b_pitch_bytes + b_c_local * 16u;
        const uint32_t b_voff_nt1   = (b_row_base + 16u) * b_pitch_bytes + b_c_local * 16u;
        const uint32_t b_g_stride   = __builtin_amdgcn_readfirstlane(4u * b_pitch_bytes);
        const uint32_t b_waddr_even = lds_xpose_warp + b_r_local * PackedBK + (b_c_local ^ b_r_local) * 16u;
        const uint32_t b_waddr_odd  = lds_xpose_warp + b_r_local * PackedBK + (b_c_local ^ (b_r_local + 4u)) * 16u;
        const uint32_t b_cons_row   = lane & 15u;
        const uint32_t b_cons_sw    = b_cons_row & 7u;
        const uint32_t b_cons_kg    = lane >> 4;
        const uint32_t b_raddr_0    = lds_xpose_warp + b_cons_row * PackedBK + (b_cons_kg ^ b_cons_sw) * 16u;
        const uint32_t b_raddr_1    = lds_xpose_warp + b_cons_row * PackedBK + ((4u + b_cons_kg) ^ b_cons_sw) * 16u;
        const uint32_t b_raddr_2    = lds_xpose_warp + b_cons_row * PackedBK + ((8u + b_cons_kg) ^ b_cons_sw) * 16u;
        const uint32_t b_raddr_3    = lds_xpose_warp + b_cons_row * PackedBK + ((12u + b_cons_kg) ^ b_cons_sw) * 16u;

        dword4_t b_wide[2][4];
        auto issue_b_chunk = [&](int wstage, int g) {
            const uint32_t soff = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(wstage) * PackedBK);
            const uint32_t add  = static_cast<uint32_t>(g) * b_g_stride;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                         : "=&v"(b_wide[0][g])
                         : "v"(b_voff_nt0 + add), "s"(b_rsrc), "s"(soff)
                         : "memory");
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                         : "=&v"(b_wide[1][g])
                         : "v"(b_voff_nt1 + add), "s"(b_rsrc), "s"(soff)
                         : "memory");
        };
        auto xpose_one_warp = [&]() {
            #pragma unroll
            for(int nt = 0; nt < 2; ++nt)
            {
                asm volatile("ds_write_b128 %0, %1\n" :: "v"(b_waddr_even), "v"(b_wide[nt][0]) : "memory");
                asm volatile("ds_write_b128 %0, %1 offset:1024\n" :: "v"(b_waddr_odd), "v"(b_wide[nt][1]) : "memory");
                asm volatile("ds_write_b128 %0, %1 offset:2048\n" :: "v"(b_waddr_even), "v"(b_wide[nt][2]) : "memory");
                asm volatile("ds_write_b128 %0, %1 offset:3072\n" :: "v"(b_waddr_odd), "v"(b_wide[nt][3]) : "memory");
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_wide[nt][0]) : "v"(b_raddr_0) : "memory");
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_wide[nt][1]) : "v"(b_raddr_1) : "memory");
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_wide[nt][2]) : "v"(b_raddr_2) : "memory");
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_wide[nt][3]) : "v"(b_raddr_3) : "memory");
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            }
        };

        #pragma unroll
        for(int g = 0; g < 4; ++g)
            issue_b_chunk(0, g);
        if constexpr(!OneBarrier)
            wasp_barrier_maybe();
        wasp_barrier_maybe();

        const int num_wide = num_loop / KSteps;
        for(int wt = 0; wt < num_wide; ++wt)
        {
            wasp_wait_vmcnt0(vmem_diag, wt * KSteps);
            if constexpr(kWideB512HalfXpose)
            {
                constexpr index_t half_w = kNumConsumerWaves / 2;
                if(consumer_id < half_w)
                    xpose_one_warp();
                wasp_barrier_maybe();
                if(consumer_id >= half_w)
                    xpose_one_warp();
            }
            else
            {
                xpose_one_warp();
            }
            static_for<0, KSteps, 1>{}([&](auto kss) {
                constexpr int ks          = decltype(kss)::value;
                const int st              = wt * KSteps + ks;
                const uint32_t a_off      = static_cast<uint32_t>(st & 1) * kAStageBytes;
                constexpr index_t Rows    = AccTile::kMIters;
                constexpr index_t Batch   = (Rows % 2 == 0) ? 2 : 1;
                stage16_t a_b[2][Batch];

                static_for<0, 2, 1>{}([&](auto hh) {
                    constexpr int h         = decltype(hh)::value;
                    const uint32_t addr_a   = (h == 0 ? a_rb.low_k_half : a_rb.high_k_half) + a_off;
                    static_for<0, Batch, 1>{}([&](auto ii) {
                        constexpr int i = decltype(ii)::value;
                        read_prefetch<i * kAFragmentRowStrideBytes>(addr_a, a_b[0][i].d4);
                    });
                    stage16_t expanded[2];
                    static_for<0, 2, 1>{}([&](auto cc) {
                        constexpr int c = decltype(cc)::value;
                        static_for<0, 2, 1>{}([&](auto kk) {
                            constexpr int k     = decltype(kk)::value;
                            const uint32_t raw  = static_cast<uint32_t>(b_wide[c][ks][h * 2 + k]);
                            const uint32_t ev   = raw & 0xf0f0f0f0u;
                            const uint32_t od   = (raw << 4) & 0xf0f0f0f0u;
                            expanded[c].frag[k] = frag_a_t{
                                static_cast<int32_t>(__builtin_amdgcn_perm(od, ev, 0x05010400u)),
                                static_cast<int32_t>(__builtin_amdgcn_perm(od, ev, 0x07030602u))};
                        });
                    });
                    if constexpr(h == 1)
                    {
                        if(wt + 1 < num_wide)
                            issue_b_chunk(wt + 1, ks);
                    }
                    static_for<0, Rows / Batch, 1>{}([&](auto gg) {
                        constexpr int g    = decltype(gg)::value;
                        constexpr int slot = g & 1;
                        if constexpr(g + 1 < Rows / Batch)
                        {
                            static_for<0, Batch, 1>{}([&](auto ii) {
                                constexpr int i = decltype(ii)::value;
                                read_prefetch<((g + 1) * Batch + i) * kAFragmentRowStrideBytes>(
                                    addr_a, a_b[slot ^ 1][i].d4);
                            });
                            asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(Batch) : "memory");
                        }
                        else
                        {
                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        static_for<0, 2, 1>{}([&](auto kk) {
                            constexpr int k = decltype(kk)::value;
                            static_for<0, Batch, 1>{}([&](auto rr) {
                                constexpr int r = decltype(rr)::value;
                                static_for<0, 2, 1>{}([&](auto cc) {
                                    constexpr int c = decltype(cc)::value;
                                    auto& out       = acc.v[(g * Batch + r) * 2 + c];
                                    out             = mmac_i8(a_b[slot][r].frag[k], expanded[c].frag[k], out);
                                });
                            });
                        });
                    });
                });
                wasp_barrier_maybe();
            });
        }
    }
    CK_TILE_DEVICE void
    consumer_run_c(index_t consumer_id,
                   index_t num_loop,
                   const AReadBases& a_rb,
                   grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc,
                   const BPairs& b_pairs,
                   grouped_int8_nt_wasp_core_detail::stage16_t (&b_regs)[2][2][AccTile::kNIters],
                   grouped_int8_nt_wasp_core_detail::stage16_t (&a_regs)[AccTile::kMIters],
                   grouped_int8_nt_wasp_core_detail::WaspVmemDiag& vmem_diag,
                   AccTile& acc) const
    {
        if constexpr(PackedAReadBatch > 0)
        {
            static_assert(!BatchKHalfReads && WidePackedB && !SingleB);
            for(index_t k = 0; k < num_loop; k += 2)
            {
                consume_stage_batched_a<0>(
                    k, num_loop, a_rb, b_rsrc, b_pairs, b_regs, vmem_diag, acc);
                grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                if(k + 1 < num_loop)
                {
                    consume_stage_batched_a<1>(
                        k + 1, num_loop, a_rb, b_rsrc, b_pairs, b_regs, vmem_diag, acc);
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                }
            }
        }
        else if constexpr(CrossHalfPrefetch || BatchKHalfReads)
        {
            auto consume_stage = [&](auto slot, index_t stage) {
                constexpr index_t Slot = decltype(slot)::value;
                if constexpr(BatchKHalfReads)
                    consume_k_stage_with_batched_half_reads<Slot>(
                        stage, num_loop, a_rb, b_rsrc, b_pairs, b_regs, vmem_diag, acc);
                else
                    consume_k_stage_with_cross_half_prefetch<Slot>(
                        stage, num_loop, b_rsrc, b_pairs, a_rb, b_regs, vmem_diag, acc);
                grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
            };
            for(index_t k = 0; k < num_loop; k += 2)
            {
                consume_stage(number<0>{}, k);
                if(k + 1 < num_loop)
                    consume_stage(number<1>{}, k + 1);
            }
        }
        else
        {
            for(index_t k = 0; k < num_loop; k += 2)
            {
                consume_low_k_half<0>(consumer_id,
                                      k,
                                      num_loop,
                                      b_rsrc,
                                      b_pairs,
                                      a_rb,
                                      b_regs,
                                      a_regs,
                                      vmem_diag,
                                      acc);
                if constexpr(!OneBarrier)
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                consume_high_k_half<0>(consumer_id,
                                       k,
                                       num_loop,
                                       a_rb,
                                       b_rsrc,
                                       b_pairs,
                                       b_regs,
                                       a_regs,
                                       vmem_diag,
                                       acc);
                grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                if(k + 1 < num_loop)
                {
                    consume_low_k_half<1>(consumer_id,
                                          k + 1,
                                          num_loop,
                                          b_rsrc,
                                          b_pairs,
                                          a_rb,
                                          b_regs,
                                          a_regs,
                                          vmem_diag,
                                          acc);
                    if constexpr(!OneBarrier)
                        grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                    consume_high_k_half<1>(consumer_id,
                                           k + 1,
                                           num_loop,
                                           a_rb,
                                           b_rsrc,
                                           b_pairs,
                                           b_regs,
                                           a_regs,
                                           vmem_diag,
                                           acc);
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                }
            }
        }
    }
    CK_TILE_DEVICE static uint32_t record_stride(uint32_t physical_pitch)
    {
        if constexpr(RecordCap == 0)
            return physical_pitch;
        uint32_t stride = 1;
        static_for<0, kRecordStrideExponentCount, 1>{}([&](auto ii) {
            constexpr uint32_t width = 1u << decltype(ii)::value;
            if(physical_pitch >= width)
                stride = width;
        });
        return stride;
    }
    // The ten-stage packed tail uses two LDS slots. Producers keep four A
    // stages in flight and permute A once for all consumers. Consumers keep
    // two pairs of packed B stages in flight and feed even/odd nibbles directly to MMAC.
    static constexpr int TailStages = 10;
    static_assert(!DeepPackedTail ||
                  (PipelineKTail && PackedInt4Weight && WidePackedB && OneBarrier &&
                   !MaskPackedNTail && !WideB512 && KTeams == 1 && kStageK == 128 &&
                   kNumStages == 2 && kProdSlabRows == 32 && AccTile::kNIters == 2));

    CK_TILE_DEVICE void produce_packed_tail(const AProdSrc& src,
                                            int wid,
                                            uint32_t lds_base,
                                            int tail) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        constexpr int Depth = 4;
        constexpr int Loads = kProdSlabRows / 8;
        const int lane      = get_lane_id();
        const int chunk     = (lane & 7) ^ (lane >> 3);
        dword4_t a[TailStages][Loads];
        const auto issue = [&](int stage) {
            const uint32_t offset = stage * kStageK;
            const bool mask = stage == TailStages - 1 && tail > 0 && chunk * 16 >= tail;
            static_for<0, Loads, 1>{}([&](auto i) {
                const uint32_t v = mask ? kBufferOutOfBounds : src.v_off[i];
                dword4_t value;
                asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                             : "=v"(value) : "v"(v), "s"(src.rsrc), "s"(offset) : "memory");
                a[stage][i] = value;
            });
        };
        static_for<0, Depth - 1, 1>{}([&](auto i) { issue(i); });
        static_for<0, TailStages, 1>{}([&](auto i) {
            constexpr int stage = decltype(i)::value;
            constexpr int next  = stage + Depth - 1;
            if constexpr(next < TailStages)
                issue(next);
            constexpr int newer = next < TailStages ? Depth - 1 : TailStages - stage - 1;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(Loads * newer) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            const uint32_t addr = lds_base + (stage % 2) * kAStageBytes +
                                  wid * kProdSlabBytes + lane * 16;
            static_for<0, Loads, 1>{}([&](auto j) {
                const auto v = a[stage][j];
                const dword4_t permuted{
                    int32_t(__builtin_amdgcn_perm(v[1], v[0], 0x06040200u)),
                    int32_t(__builtin_amdgcn_perm(v[1], v[0], 0x07050301u)),
                    int32_t(__builtin_amdgcn_perm(v[3], v[2], 0x06040200u)),
                    int32_t(__builtin_amdgcn_perm(v[3], v[2], 0x07050301u))};
                ds_write_b128(addr + j * 1024, permuted);
            });
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            wasp_barrier_maybe();
        });
        wasp_barrier_maybe(); // Retire the last consumer read.
    }

    CK_TILE_DEVICE void consume_packed_tail(
        const AReadBases& rb,
        grouped_int8_nt_wasp_core_detail::buffer_rsrc_t rsrc,
        const BPairs& pairs,
        grouped_int8_nt_wasp_core_detail::WaspVmemDiag& diag,
        AccTile& acc) const
    {
        using namespace grouped_int8_nt_wasp_core_detail;
        // Each lane owns 16 bytes per K128 stage in each of two N16 tiles.
        // Fetch neighboring K segments of the same row back-to-back.
        constexpr int PackedK = kStageK / 2;
        static_assert(PackedK == 64 && TailStages % 2 == 0);
        BBuf b[TailStages];
        const auto load_pair = [&](auto index) {
            constexpr int first = decltype(index)::value;
            if constexpr(first + 2 == TailStages)
            {
                load_B_stage(rsrc, pairs, first, b[first], diag);
                // Keep the last vector inside the row. A zeroes the unused
                // upper fragment. Use the absolute offset even if only eight
                // bytes remain and this lane owns the first row of the tile.
                constexpr int last = first + 1;
                const int col = (get_lane_id() / 16) * 16;
                const bool valid = pairs.tail_stage != last || col < pairs.tail_bytes;
                const bool half = pairs.tail_stage == last && col + 8 == pairs.tail_bytes;
                const uint32_t offset = last * PackedK - (half ? 8u : 0u);
                const uint32_t v0 = valid ? uint32_t(pairs.first_n_fragment) + offset
                                          : kBufferOutOfBounds;
                const uint32_t v1 = valid ? uint32_t(pairs.second_n_fragment) + offset
                                          : kBufferOutOfBounds;
                asm volatile(
                    "buffer_load_dwordx4 %0, %2, %4, 0 offen\n\t"
                    "buffer_load_dwordx4 %1, %3, %4, 0 offen"
                    : "=&v"(b[last][0][0].d4), "=&v"(b[last][0][1].d4)
                    : "v"(v0), "v"(v1), "s"(rsrc) : "memory");
            }
            else
            {
                const uint32_t p0 = static_cast<uint32_t>(pairs.first_n_fragment);
                const uint32_t p1 = static_cast<uint32_t>(pairs.second_n_fragment);
                const uint32_t offset = first * PackedK;
                asm volatile(
                    "buffer_load_dwordx4 %0, %4, %6, %7 offen\n\t"
                    "buffer_load_dwordx4 %1, %4, %6, %7 offen offset:64\n\t"
                    "buffer_load_dwordx4 %2, %5, %6, %7 offen\n\t"
                    "buffer_load_dwordx4 %3, %5, %6, %7 offen offset:64"
                    : "=&v"(b[first][0][0].d4), "=&v"(b[first + 1][0][0].d4),
                      "=&v"(b[first][0][1].d4), "=&v"(b[first + 1][0][1].d4)
                    : "v"(p0), "v"(p1), "s"(rsrc), "s"(offset) : "memory");
            }
        };
        load_pair(std::integral_constant<int, 0>{});
        wasp_barrier_maybe();
        static_for<0, TailStages, 1>{}([&](auto i) {
            constexpr int stage = decltype(i)::value;
            constexpr int next  = stage + 2;
            if constexpr(stage % 2 == 0 && next < TailStages)
                load_pair(std::integral_constant<int, next>{});
            // One load of the current pair follows its first stage. Leave
            // up to four loads of the next pair outstanding. The last two
            // stages are issued in stage order and have no lookahead.
            constexpr int wait = stage < TailStages - 2 ? 5 - stage % 2
                                                         : (stage == TailStages - 2 ? 2 : 0);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(wait) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            constexpr int slot = (stage % 2) * kAStageBytes;
            if constexpr(stage == TailStages - 1)
            {
                if(pairs.tail_stage == stage && (get_lane_id() / 16) * 16 + 8 == pairs.tail_bytes)
                {
                    b[stage][0][0].frag[0] = b[stage][0][0].frag[1];
                    b[stage][0][1].frag[0] = b[stage][0][1].frag[1];
                }
            }
            consume_short<slot, false, true>(rb, b[stage][0], acc);
            consume_short<slot, true, true>(rb, b[stage][0], acc);
            wasp_barrier_maybe();
        });
    }

    CK_TILE_DEVICE void run_raw_into(const ADataType* a_base,
                                     index_t lda,
                                     index_t m_valid,
                                     const BDataType* b_base,
                                     index_t b_n_stride,
                                     index_t b_n_len,
                                     index_t b_n_origin,
                                     index_t num_loop,
                                     AccTile& acc,
                                     void* p_smem,
                                     index_t k_tail = 0) const
    {
        const index_t tail_stage = k_tail > 0 ? num_loop : -1;
        if constexpr(PipelineKTail)
            num_loop += k_tail > 0;
        const index_t wave = get_warp_id();
        const index_t team = KTeams == 1 ? 0 : wave / kNumWavesTotal;
        const index_t wid = KTeams == 1 ? wave : wave % kNumWavesTotal;
        char* const lds = static_cast<char*>(p_smem) + team * kTeamLdsBytes;
        const uint32_t lds_base =
            KTeams == 1 ? 0 : static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
        if constexpr(KTeams > 1)
        {
            // The W4A8 launcher selects this path only for equally sized K slices.
            num_loop /= KTeams;
            a_base += team * num_loop * kStageK;
            b_base += team * num_loop * (kStageK / 2);
        }

        grouped_int8_nt_wasp_core_detail::WaspVmemDiag vmem_diag{};

        const uint32_t b_pitch_bytes = static_cast<uint32_t>(b_n_stride) * sizeof(ADataType);
        const uint32_t b_size_bytes =
            static_cast<uint32_t>(b_n_len - b_n_origin) * b_pitch_bytes;
        uint32_t b_stride = record_stride(b_pitch_bytes);
        if constexpr(BAddress != 0)
        {
            uint32_t lb = b_pitch_bytes & (~b_pitch_bytes + 1u);
            while(lb > 8192u)
                lb >>= 1;
            if(lb >= grouped_int8_nt_wasp_core_detail::kBufferSwizzleGranuleBytes)
                b_stride = lb;
        }
        const grouped_int8_nt_wasp_core_detail::buffer_rsrc_t b_rsrc =
            grouped_int8_nt_wasp_core_detail::wasp_make_buffer_rsrc(
                b_base, b_stride, b_size_bytes);

        grouped_int8_nt_wasp_core_detail::wasp_sync_lds_maybe();

        if(wid < kNumProducerWaves)
        {
            const auto a_src = make_a_prod_src(a_base, lda, m_valid, wid);

            if constexpr(DeepPackedTail)
                if(num_loop == TailStages)
                    return produce_packed_tail(a_src, wid, lds_base, k_tail);

            auto issue_stage_a = [&](index_t st) {
                if constexpr(PipelineKTail)
                {
                    if(st == tail_stage)
                    {
                        // Each producer publishes its valid K16
                        // fragment to LDS. Out-of-range fragments publish zeros.
                        auto masked = a_src;
                        const index_t lane = get_lane_id();
                        const index_t chunk = (lane & 7) ^ (lane >> 3);
                        if(chunk * 16 >= k_tail)
                        {
                            static_for<0, kProdSlabRows / 8, 1>{}([&](auto i) {
                                masked.v_off[i] = grouped_int8_nt_wasp_core_detail::kBufferOutOfBounds;
                            });
                        }
                        producer_fill(masked, st, wid, lds_base);
                    }
                    else
                        producer_fill(a_src, st, wid, lds_base);
                }
                else
                    producer_fill(a_src, st, wid, lds_base);
            };
            producer_fill(a_src, 0, wid, lds_base);
            if constexpr(!OneBarrier)
                grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
            grouped_int8_nt_wasp_core_detail::wasp_wait_vmcnt0();
            grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
            bool prefetched_next = false;
            if constexpr(kWideB512HalfXpose)
            {
                if(num_loop >= 8 && (num_loop % 4) == 0)
                {
                    issue_stage_a(1);
                    prefetched_next = true;
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                }
            }

            for(index_t k = 0; k + 1 < num_loop; ++k)
            {
                if(!prefetched_next)
                    issue_stage_a(k + 1);
                prefetched_next = false;
#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_VMEM_WAIT_COUNT)
                if(k + 1 == grouped_int8_nt_wasp_core_detail::kVmemSampleStage)
                {
                    vmem_diag.issued_at = grouped_int8_nt_wasp_core_detail::wasp_memtime();
                    vmem_diag.issued    = true;
                }
#endif
                if constexpr(!OneBarrier)
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                grouped_int8_nt_wasp_core_detail::wasp_wait_vmcnt0_producer(vmem_diag, k + 1);
                grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                if constexpr(kWideB512HalfXpose)
                {
                    if(num_loop >= 8 && (num_loop % 4) == 0 && (k & 3) == 3)
                    {
                        if(k + 2 < num_loop)
                        {
                            issue_stage_a(k + 2);
                            prefetched_next = true;
                        }
                        grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                    }
                }
            }

            if(num_loop > 0)
            {
                if constexpr(!OneBarrier)
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                grouped_int8_nt_wasp_core_detail::wasp_wait_vmcnt0_producer(vmem_diag, num_loop);
                grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
            }
        }
        else
        {

            if constexpr(!MaskInactiveN)
                acc = AccTile{};
            const index_t consumer_id = wid - kNumProducerWaves;

            // A consumer owns a complete 32-column stripe. An entirely absent
            // stripe has no output, but must still participate in every CTA
            // publication/retirement epoch. The branch is uniform per wave.
            if(!MaskInactiveN || b_n_origin + consumer_id * 32 < b_n_len)
            {
                if constexpr(MaskInactiveN)
                    acc = AccTile{};
                grouped_int8_nt_wasp_core_detail::stage16_t a_regs[AccTile::kMIters];

                const uint32_t lane    = static_cast<uint32_t>(get_lane_id());
                const uint32_t row     = lane & 15u;
                const uint32_t r7      = row & 7u;
                const uint32_t colg    = lane >> 4;
                const uint32_t rowbase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)) +
                                         row * (kStageK * sizeof(ADataType));
                const uint32_t k_first = WidePackedB ? colg * 2u : colg;
                const uint32_t k_second = WidePackedB ? colg * 2u + 1u : colg + 4u;
                const AReadBases a_rb{rowbase + ((k_first ^ r7) * 16u),
                                      rowbase + ((k_second ^ r7) * 16u)};
                const uint32_t nrow         = static_cast<uint32_t>(consumer_id) * 32u + row;
                const uint32_t inrow = colg * (PackedInt4Weight && !WidePackedB ? 8u : 16u);
                const uint32_t record_pitch = record_stride(b_pitch_bytes);
                const uint32_t quotient     = b_pitch_bytes / record_pitch;
                const uint32_t remainder    = b_pitch_bytes % record_pitch;
                // Low32 is the structured record index, high32 the byte offset.
                // index*record_pitch+offset equals row*physical_pitch+inrow.
                BPairs b_pr{(static_cast<uint64_t>(nrow * remainder + inrow) << 32) |
                                (nrow * quotient),
                            (static_cast<uint64_t>((nrow + 16u) * remainder + inrow) << 32) |
                                ((nrow + 16u) * quotient),
                            tail_stage, k_tail / 2};

                if constexpr(BAddress != 0)
                {
                    b_pr.first_n_fragment  = nrow * b_pitch_bytes + inrow;
                    b_pr.second_n_fragment = (nrow + 16u) * b_pitch_bytes + inrow;
                    if constexpr(MaskPackedNTail)
                    {
                        // A half stripe still participates in the pipeline, but its
                        // second 16-column fragment must return zero for every lane.
                        if(b_n_origin + consumer_id * 32 + 16 >= b_n_len)
                            b_pr.second_n_fragment = grouped_int8_nt_wasp_core_detail::kBufferOutOfBounds;
                    }
                }
                if constexpr(DeepPackedTail)
                    if(num_loop == TailStages)
                        return consume_packed_tail(a_rb, b_rsrc, b_pr, vmem_diag, acc);

                if(kUseWideB512 && num_loop >= 8 && (num_loop % 4) == 0)
                {
                    consumer_run_wideb512(
                        consumer_id, num_loop, lane, lds, a_rb, b_rsrc, b_pitch_bytes, vmem_diag, acc);
                }
                else
                {
                    grouped_int8_nt_wasp_core_detail::stage16_t b_regs[2][2][AccTile::kNIters];

                    if(num_loop > 0)
                    {
                        load_B_stage(b_rsrc, b_pr, 0, b_regs[0], vmem_diag);
                    }
                    if constexpr(!OneBarrier)
                        grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();

                    consumer_run_c(
                        consumer_id, num_loop, a_rb, b_rsrc, b_pr, b_regs, a_regs, vmem_diag, acc);
                }
            }
            else
            {
                // Initial A-ready epoch followed by one epoch per K stage.
                // Do not return here: the common final LDS sync is required.
                // No accumulator is defined for this wave. Mask-aware kernels
                // must discard it AFTER final sync and BEFORE any epilogue read.
                for(index_t epoch = 0; epoch <= num_loop; ++epoch)
                {
                    grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                    if constexpr(kWideB512HalfXpose)
                    {
                        if(num_loop >= 8 && (num_loop % 4) == 0 && (epoch & 3) == 0 && epoch < num_loop)
                        {
                            grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                            grouped_int8_nt_wasp_core_detail::wasp_barrier_maybe();
                        }
                    }
                }
            }
        }

        grouped_int8_nt_wasp_core_detail::wasp_sync_lds_maybe();

        if constexpr(KTeams > 1)
        {
            // Reuse the retired A slots for the teams' unscaled INT32 sums.
            const int consumer = wid - kNumProducerWaves;
            const bool live = consumer >= 0 && b_n_origin + consumer * 32 < b_n_len;
            const int lane = consumer * get_warp_size() + get_lane_id();
            using AccVector = typename AccTile::acc_vec_t;
            constexpr int Count = AccTile::kMIters * AccTile::kNIters;
            auto* partial = static_cast<AccVector*>(p_smem);
            if(team > 0 && live)
            {
                #pragma unroll
                for(int i = 0; i < Count; ++i)
                    partial[((team - 1) * Count + i) * kConsumerThreads + lane] = acc.v[i];
            }
            grouped_int8_nt_wasp_core_detail::wasp_sync_lds_maybe();

            if(team == 0 && live)
            {
                #pragma unroll
                for(int part = 0; part < KTeams - 1; ++part)
                    #pragma unroll
                    for(int i = 0; i < Count; ++i)
                        acc.v[i] += partial[(part * Count + i) * kConsumerThreads + lane];
            }
        }

#if defined(CK_TILE_GROUPED_GEMM_I8_WASP_VMEM_WAIT_COUNT)
        if(get_lane_id() == 0)
        {
            const index_t cta = get_block_id();
            if(cta < 1024 && wid < 16)
            {
                grouped_int8_nt_wasp_core_detail::g_wasp_vmem_samples[cta * 16 + wid] =
                    vmem_diag.sample;
            }
        }
#endif
    }
};

using Int8WaspAccTile                 = Int8WaspAccTileCore<256>;
namespace grouped_int8_nt_wasp_detail = grouped_int8_nt_wasp_core_detail;
template <typename Problem,
          typename Policy       = GemmPipelineAgBgCrCompV4DefaultPolicy,
          index_t ConsumerSplit = 8,
          index_t AReadBatch    = 4,
          bool APrefetch        = true,
          bool OneBarrier       = true,
          index_t RecordCap     = 0>
using GemmPipelineInt8Wasp = GroupedInt8NtWaspPipeline<Problem,
                                                       Policy,
                                                       ConsumerSplit,
                                                       AReadBatch,
                                                       APrefetch,
                                                       OneBarrier,
                                                       RecordCap>;

} // namespace ck_tile
