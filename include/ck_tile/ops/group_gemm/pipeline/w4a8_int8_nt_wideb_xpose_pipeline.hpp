// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/epilogue/w4a8_int8_nt_epilogue.hpp"

#include <type_traits>

namespace ck_tile {

// A packed, fixed-stage instance ends in a half tile. Dynamic tails keep
// their existing variable-length contract.
CK_TILE_HOST_DEVICE constexpr int w4a8_wideb_fixed_k(int bk, int parts, int stages, bool tail)
{
    return stages * parts * bk - (tail ? bk / 2 : 0);
}

/// Wide raw-NT B pipeline (4r x 256B at BK=512 or 8r x 128B at BK=256) with
/// per-warp in-place LDS transpose into MMAC B operand layout.
///
/// BOverlapMode:
///   0 = unbuffered B
///   1 = double-buffered PingPongB
///   2 = race-free FullOverlapB (A[1..] in VGPRs before B[next])
///   3 = InPlaceB_g (reuse dead b_buf[*][0..3] slots during sub=1..3)
///   4 = AliasA1-compatible overlap for KSub == 2 (and FullOverlap-style for KSub > 2)
///   5 = A in LDS, optionally double-buffered, sharing slot zero with B transpose
///   6 = fixed short K, prefetch complete A and packed B stages into register pairs
///
///   7/8 = three/four-slot ring with a full A stage per slot
///   9 = two-slot ring for direct B reads at BK=128
///  10 = five-slot ring for packed K tails
///  11 = two A stages in flight, all five B stages prefetched
///  12 = direct global-to-LDS B loads, one wave-local N16 slab per wave
///  13 = prefetch B during the second half of a single-LDS-stage iteration
///  14 = paired packed B stages, using two A slots and a half-sized transpose buffer
///
/// FixedStages can also specialize the loop count in modes 1, 5 and 9.
/// With AllowPackedTail, mode 1 includes a final BK/2 in its stage count.
/// SchedMode 3 pipelines the LDS reads of consecutive M64 half-steps.
///
/// XposeOpt bits:
///   bit 0 (1)  = HalfXpose
///   bit 1 (2)  = AliasA1
///   bit 3 (8)  = RevG
///   bit 4 (16) = HighPrioCompute
///   bit 5 (32) = BatchN16Xpose
///   bit 6 (64) = DirectB, load packed words directly into their MMAC lanes
///   bit 7 (128) = StreamB, use the slc hint for one-pass packed B reads
///   bit 8 (256) = ColumnStore, prefetch BF16 output scales and use B-first MMAC
///   bit 10 (1024) = StreamC, use the slc hint for writeback
///   bit 11 (2048) = fetch four A fragments per step in SchedMode 4
///   bit 12 (4096) = overlap the first A load of each stage with B transpose
///   bit 13 (8192) = gather B from LDS in output order for contiguous Dwordx2 stores
///   bit 14 (16384) = prefetch row and column scales before the M16 main loop
///   bit 15 (32768) = ping-pong A in mode 5, alias the B transpose with A[0]
///   bit 16 (65536) = issue the next A tile before the next B tile in mode 1
///   bit 17 (131072) = prefetch the next BK stage during the last ping-pong substep
template <typename C,
          int BM,
          int WavesN,
          int KParts,
          int N16Tiles,
          int BK,
          int SubK,
          bool MaskRows,
          bool AllowPackedTail,
          bool MaskNTail,
          int BOverlapMode,
          int XposeOpt       = 0,
          int SchedMode      = 0,
          int EarlyBChunks   = 0,
          bool SwizzleABytes = false,
          int FixedStages    = 0,
          int OutputRows     = 16>
CK_TILE_DEVICE void w4a8_wideb_xpose_run(const W4a8KernelArgs* args,
                                         const W4a8ScaleArgs* scales,
                                         int n,
                                         int k)
{
    using namespace grouped_int8_nt_wasp_core_detail;
    constexpr bool FixedHalf = AllowPackedTail && FixedStages > 0;
    static_assert(!FixedHalf || (FixedStages >= 2 && BOverlapMode == 1 && KParts == 1 &&
                                 BK == 512 && EarlyBChunks == 0 && (XposeOpt & 64) == 0));
    if constexpr(FixedHalf)
        if(k != w4a8_wideb_fixed_k(BK, KParts, FixedStages, true))
            return;
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.M <= 0 || arg.N != n || arg.K != k)
        return;

    // With two K partitions and at most eight rows, each wave can finish
    // one N16 tile and exchange just two int32 partials per lane with its peer.
    constexpr bool PairStore =
        (OutputRows == 8 && KParts == 2 && N16Tiles == 2 && BOverlapMode == 1) ||
        ((XposeOpt & 512) != 0 && BM == 16 && !MaskNTail && N16Tiles == 2 && KParts == 2 &&
         BOverlapMode == 1 && SchedMode == 1);
    constexpr int PairRows = OutputRows == 8 ? 8 : 16;
    // A single wave per partition streams a full BK slab for at most eight
    // tokens. MMAC still consumes 16 rows, so lanes 8..15 reuse rows 0..7.
    // Only the first two accumulator rows per lane enter the reduction.
    constexpr bool ShortA = BOverlapMode == 6 && OutputRows == 8;
    static_assert(OutputRows == 16 || PairStore || ShortA);
    static_assert(!ShortA || (BM == 16 && MaskRows && WavesN == 1 && KParts > 1 &&
                              N16Tiles == 1 && BK == SubK && FixedStages <= 3));
    constexpr int StagedRows = ShortA ? OutputRows : BM;
    constexpr int BlockWaves    = WavesN * KParts;
    constexpr int BN            = WavesN * 16 * N16Tiles;
    constexpr int MIters        = BM / 16;
    constexpr int KSub          = BK / SubK;
    constexpr int SubK128       = SubK / 128;
    constexpr int K128Steps     = BK / 128;
    constexpr int PackedBK      = BK / 2;
    constexpr int BColsPerLoad  = PackedBK / 16;
    constexpr int BRowsPerLoad  = 64 / BColsPerLoad;
    constexpr int ChunksPerN16  = K128Steps;
    constexpr int AColsPerLoad  = SubK / 16;
    constexpr int ARowsPerLoad  = 64 / AColsPerLoad;
    constexpr int ALoadsTotal   = (StagedRows * SubK) / 1024;
    // Distribute whole 1 KiB A slabs round-robin only for a partial final round.
    // Other schedules depend on the original contiguous per-wave LDS ownership.
    constexpr bool PartialRound = ALoadsTotal > WavesN && ALoadsTotal % WavesN != 0;
    constexpr int ALoadsPerWave = (ALoadsTotal + WavesN - 1) / WavesN;
    constexpr int ALoadStep     = PartialRound ? WavesN : 1;

    static_assert(BM % 16 == 0 && N16Tiles >= 1);
    static_assert(BK == 256 || BK == 512 || (BK == 128 && BOverlapMode == 9));
    // A full 512-byte A row fits in one LDS slot for the two-wave M16 team.
    constexpr bool SplitDepth = BOverlapMode == 11;
    constexpr bool PairedB    = BOverlapMode == 14;
    constexpr bool DeepRing   = BOverlapMode >= 7 && BOverlapMode <= 11;
    constexpr bool FullA    = (BOverlapMode == 6 || DeepRing) && SubK == BK;
    static_assert(!FullA || DeepRing || ShortA || (BM == 16 && WavesN == 2 && KParts == 2 && BK == 512));
    static_assert(FullA || SubK == 128 || SubK == 256);
    static_assert(BK % SubK == 0 && (FullA || KSub % 2 == 0));
    static_assert((BM * SubK) % 1024 == 0 && (!PartialRound || BOverlapMode == 1));
    static_assert(BOverlapMode != 3 || (BK == 512 && SubK == 128 && ChunksPerN16 == 4));

    const int mb      = int(blockIdx.y) * BM;
    const int n_tiles = (n - 1) / BN + 1;
    const int nb_idx  = ((XposeOpt & 8) != 0 && (blockIdx.z & 1) != 0) ? (n_tiles - 1 - int(blockIdx.x))
                                                                       : int(blockIdx.x);
    const int nb      = nb_idx * BN;
    if(mb >= arg.M || nb >= n)
        return;

    const auto a_alignment = reinterpret_cast<uintptr_t>(arg.as_ptr[0]) | uint32_t(arg.stride_As[0]);
    const auto b_alignment = reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) | uint32_t(arg.stride_Bs[0]);
    const auto c_alignment =
        reinterpret_cast<uintptr_t>(arg.e_ptr) | (uint64_t{uint32_t(arg.stride_E)} * 2);
    if((a_alignment & 15u) != 0 || (b_alignment & 7u) != 0 || (c_alignment & 7u) != 0 ||
       (OutputRows < 16 && arg.M > OutputRows) || (!MaskRows && arg.M % BM != 0) || (!MaskNTail && n % BN != 0) ||
       (SplitDepth && (k <= 4 * BK || k > 5 * BK)) || (PairedB && k % (2 * BK) != 0) ||
       (!AllowPackedTail && k % BK != 0) ||
       (AllowPackedTail && (k % 16 != 0 || ((BOverlapMode == 5 || DeepRing) && k < 32))))
    {
        constexpr int FallbackM = W4a8Mmac::kM;
        constexpr int FallbackN = 2 * W4a8Mmac::kN;
        const int tiles_m       = (min(BM, arg.M - mb) - 1) / FallbackM + 1;
        const int tiles_n       = (min(BN, n - nb) - 1) / FallbackN + 1;
        const int lane          = threadIdx.x & 63;
        const auto& scale       = scales[blockIdx.z];
        for(int t = threadIdx.x / 64; t < tiles_m * tiles_n; t += BlockWaves)
            w4a8_compute_tile<C, 1, 2, false, true>(
                arg, scale, mb + (t / tiles_n) * FallbackM, nb + (t % tiles_n) * FallbackN, lane);
        return;
    }

    constexpr int StageBytesA   = StagedRows * SubK;
    constexpr bool ContiguousColumns = (XposeOpt & 8192) != 0;
    constexpr bool BatchXpose   = (XposeOpt & 32) != 0 && N16Tiles > 1;
    constexpr bool FixedPrefetch = BOverlapMode == 6;
    constexpr bool ParallelReduce = FixedPrefetch && KParts > 1;
    constexpr bool PingPongA     = (XposeOpt & 32768) != 0;
    constexpr bool PrefetchStage = (XposeOpt & 131072) != 0;
    static_assert(!PrefetchStage || (PingPongA && BK == 512 && SubK == 128 &&
                                     EarlyBChunks > 0 && EarlyBChunks < ChunksPerN16));
    constexpr bool SingleA       = BOverlapMode == 5 || BOverlapMode == 13 || FixedPrefetch || DeepRing;
    constexpr bool OverlapA     = (XposeOpt & 4096) != 0;
    constexpr bool DirectB      = (XposeOpt & 64) != 0;
    static_assert(!DirectB || (!AllowPackedTail &&
                               (BOverlapMode == 1 || FixedPrefetch || (KParts == 1 && SingleA))));
    constexpr int XposeWarpBytes =
        DirectB ? 0 : (BatchXpose ? N16Tiles : 1) * ChunksPerN16 * 1024;
    constexpr bool HalfXpose    = (XposeOpt & 1) != 0 && (WavesN >= 2) && (WavesN % 2 == 0);
    constexpr bool AliasA1 =
        (XposeOpt & 2) != 0 &&
        (BOverlapMode == 0 || BOverlapMode == 1 || PairedB || (BOverlapMode == 4 && KSub == 2) ||
         SingleA);
    constexpr int TeamABytes     = 2 * StageBytesA;
    constexpr int XposeSlots     = HalfXpose ? (WavesN / 2) : WavesN;
    constexpr int TeamXposeBytes = XposeSlots * XposeWarpBytes;
    static_assert(!SingleA || AliasA1);
    static_assert(!ContiguousColumns || ((BOverlapMode == 5 || BOverlapMode == 1 || PairedB) &&
                                         KParts == 1 && !DirectB &&
                                         (XposeOpt & 256) == 0 && !AllowPackedTail));
    static_assert(!OverlapA || PrefetchStage || (BOverlapMode == 5 && !HalfXpose && !DirectB && !AllowPackedTail &&
                                EarlyBChunks == 0 && ALoadsTotal >= WavesN &&
                                XposeWarpBytes == ALoadsPerWave * 1024));
    // A wave transposes B in the exact slab it will overwrite with its own A rows.
    // xpose_b_one drains the local reads before the first A write.
    static_assert(!SplitDepth || (AllowPackedTail && BK == 256 && (BatchXpose || N16Tiles == 1) &&
                                  XposeWarpBytes == ALoadsPerWave * 1024));
    // Only the wave-local transpose consumes a packed tail in single-slot mode.
    // Partial B chunks must be fixed up before reuse of the LDS slot for A.
    constexpr bool PackedFinalStage = SingleA && AllowPackedTail;
    static_assert(!PackedFinalStage ||
                  ((BOverlapMode == 5 || DeepRing) && !MaskNTail && EarlyBChunks == 0));
    static_assert(BOverlapMode != 5 || KParts == 1);
    static_assert(!ParallelReduce || (BM == 16 && SchedMode == 1 && DirectB));
    static_assert(BOverlapMode != 5 || EarlyBChunks == 0 ||
                  (SubK == 128 && EarlyBChunks < ChunksPerN16));
    static_assert(!SwizzleABytes ||
                  (SingleA &&
                   (SchedMode == 1 || SchedMode == 3 || SchedMode == 4 ||
                    (SchedMode == 2 && MIters >= 4 && MIters % 2 == 0))));
    constexpr int AliasBytes   = TeamXposeBytes > StageBytesA ? TeamXposeBytes : StageBytesA;
    // Mode 5 normally uses one A slot. With two slots, the last substep
    // reads A[1]. The preceding barrier has already retired every A[0]
    // consumer, so the next B transpose can immediately reuse A[0].
    static_assert(!PingPongA || (BOverlapMode == 5 && SchedMode == 4 && KSub % 2 == 0 &&
                                 (!OverlapA || PrefetchStage) &&
                                 !AllowPackedTail && TeamXposeBytes <= StageBytesA));
    constexpr int TeamLdsBytes = PingPongA ? TeamABytes : SingleA
                                     ? AliasBytes
                                     : (AliasA1 ? StageBytesA + AliasBytes : TeamABytes + TeamXposeBytes);
    constexpr int TotalBytes = KParts * TeamLdsBytes;
    constexpr int ReduceInts =
        KParts > 1 ? (ParallelReduce ? KParts : KParts - 1) * MIters * N16Tiles * WavesN * W4a8WaveSize * 4 : 1;
    constexpr int TotalLdsBytes = TotalBytes > ReduceInts * 4 ? TotalBytes : ReduceInts * 4;
    __shared__ __align__(16) int8_t smem[TotalLdsBytes];

    const int tid    = threadIdx.x;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane   = tid & 63;
    const int k_part = KParts == 1 ? 0 : wave / WavesN;
    const int n_wave = KParts == 1 ? wave : wave % WavesN;

    const int valid_m          = MaskRows ? min(BM, arg.M - mb) : BM;
    const uint32_t a_pitch     = uint32_t(arg.stride_As[0]);
    const auto* a_base         = static_cast<const int8_t*>(arg.as_ptr[0]) + int64_t(mb) * a_pitch;
    const buffer_rsrc_t a_rsrc = wasp_make_buffer_rsrc(a_base, a_pitch, uint32_t(valid_m) * a_pitch, false);

    const int first_a_slab = PartialRound ? n_wave : n_wave * ALoadsPerWave;
    uint32_t a_voff[ALoadsPerWave];
    const uint32_t a_r_local = uint32_t(lane) / uint32_t(AColsPerLoad);
    const uint32_t a_c_local = uint32_t(lane) % uint32_t(AColsPerLoad);
    uint32_t a_kbyte[ALoadsPerWave];
    #pragma unroll
    for(int i = 0; i < ALoadsPerWave; ++i)
    {
        const int row         = (first_a_slab + i * ALoadStep) * ARowsPerLoad + int(a_r_local);
        const uint32_t c_swiz = a_c_local ^ uint32_t(row & 7);
        a_kbyte[i]            = c_swiz * 16u;
        const uint32_t v      = uint32_t(row) * a_pitch + c_swiz * 16u;
        a_voff[i]             = row < valid_m ? v : (v | kBufferOutOfBounds);
    }

    const uint32_t b_pitch = uint32_t(arg.stride_Bs[0]);
    const auto* b_base     = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const uint32_t b_size  = uint32_t(n) * b_pitch;
    uint32_t b_stride      = 0x3fffu;
    {
        uint32_t lb = b_pitch & (~b_pitch + 1u);
        while(lb > 8192u)
            lb >>= 1;
        if(lb >= kBufferSwizzleGranuleBytes)
            b_stride = lb;
    }
    // Long, contiguous 256-byte B segments (BK=512, 4r x 256B) benefit from
    // linear reads across both N16Tiles == 1 and N16Tiles > 1. Keep swizzling
    // for BK=256 and scattered DirectB.
    constexpr bool WideLinearB = !DirectB && BK == 512;
    const bool swizzle_b       = !WideLinearB || k < 2 * BK;
    const buffer_rsrc_t b_rsrc = wasp_make_buffer_rsrc(b_base, b_stride, b_size, swizzle_b);

    const uint32_t b_r_local   = uint32_t(lane) / uint32_t(BColsPerLoad);
    const uint32_t b_c_local   = uint32_t(lane) % uint32_t(BColsPerLoad);
    const uint32_t b_kbyte     = b_c_local * 16u;
    uint32_t b_voff_0[ChunksPerN16];
    // Each group of 16 lanes consumes the same 16 rows at a different
    // 16-byte K offset. Each successive chunk covers 128 unpacked K values.
    const int b_row_base_0 =
        nb + n_wave * N16Tiles * 16 + (DirectB ? lane % 16 : int(b_r_local));
    #pragma unroll
    for(int g = 0; g < ChunksPerN16; ++g)
    {
        if constexpr(DirectB)
            b_voff_0[g] = uint32_t(b_row_base_0) * b_pitch + uint32_t((lane / 16) * 16 + g * 64);
        else
            b_voff_0[g] = uint32_t(b_row_base_0 + g * BRowsPerLoad) * b_pitch + b_kbyte;
    }
    const uint32_t b_nt_stride = __builtin_amdgcn_readfirstlane(uint32_t(16) * b_pitch);

    static_assert(FixedStages >= 0);
    const int num_stages = SplitDepth ? 5
                           : FixedStages > 0 && !FixedPrefetch
                               ? FixedStages * KParts
                               : (AllowPackedTail ? (k + BK - 1) / BK : k / BK);
    const int tail_bytes = AllowPackedTail && (k % BK != 0) ? (k % BK) / 2 : 0;
    const int tail_stage = tail_bytes > 0 ? num_stages - 1 : -1;
    const int loop_iters = KParts == 1 ? num_stages : (num_stages + KParts - 1) / KParts;
    if(loop_iters == 0)
        return;

    const uint32_t lds_team_base =
        uint32_t(reinterpret_cast<uintptr_t>(smem)) + uint32_t(k_part * TeamLdsBytes);
    const uint32_t lds_xpose_base =
        lds_team_base + uint32_t(SingleA ? 0 : (AliasA1 ? StageBytesA : TeamABytes));
    const uint32_t lds_xpose_warp =
        lds_xpose_base + uint32_t((HalfXpose ? (n_wave % XposeSlots) : n_wave) * XposeWarpBytes);

    // MMAC normally puts columns h, h+4, h+8, h+12 in one lane.
    // Transposing the two 2-bit indices here makes the four results adjacent.
    // Apply the same involution to the write-side XOR to retain the bank mapping.
    const auto b_lds_row = [](uint32_t row) {
        return ContiguousColumns ? (row % 4) * 4 + row / 4 : row;
    };
    const uint32_t b_xpose_w0 =
        lds_xpose_warp + b_r_local * uint32_t(PackedBK) + (b_c_local ^ (b_lds_row(b_r_local) & 7u)) * 16u;
    const uint32_t b_cons_row    = b_lds_row(lane & 15u);
    const uint32_t b_cons_sw     = lane & 7u;
    const uint32_t b_cons_kgroup = lane >> 4;
    const uint32_t b_xpose_rbase = lds_xpose_warp + b_cons_row * uint32_t(PackedBK);

    const uint32_t a_read_row  = lane & (ShortA ? 7u : 15u);
    const uint32_t a_read_colg = lane >> 4;
    const uint32_t a_read_sw   = a_read_row & 7u;
    uint32_t a_read_base[SubK128][2];
    #pragma unroll
    for(int s128 = 0; s128 < SubK128; ++s128)
    {
        const uint32_t c0      = uint32_t(s128 * 8) + a_read_colg * 2u;
        const uint32_t c1      = c0 + 1u;
        a_read_base[s128][0]   = lds_team_base + a_read_row * uint32_t(SubK) + (c0 ^ a_read_sw) * 16u;
        a_read_base[s128][1]   = lds_team_base + a_read_row * uint32_t(SubK) + (c1 ^ a_read_sw) * 16u;
    }

    const auto issue_a_sub = [&](int k_sub_offset, int a_slot) {
        if(ALoadsTotal < WavesN && n_wave >= ALoadsTotal)
            return;
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(k_sub_offset));
        const uint32_t m0_base = __builtin_amdgcn_readfirstlane(
            lds_team_base + uint32_t(a_slot * StageBytesA + first_a_slab * 1024));
        const bool is_tail_k = AllowPackedTail && (k_sub_offset + SubK > k);
        const int rem        = k - k_sub_offset;
        #pragma unroll
        for(int i = 0; i < ALoadsPerWave; ++i)
        {
            if(PartialRound && first_a_slab + i * ALoadStep >= ALoadsTotal)
                continue;
            const bool oob    = is_tail_k && (int(a_kbyte[i]) >= rem);
            const uint32_t vo = !oob ? a_voff[i] : kBufferOutOfBounds;
            const uint32_t m0 = __builtin_amdgcn_readfirstlane(m0_base + uint32_t(i * ALoadStep * 1024));
            asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, %3 offen lds\n" ::"s"(m0),
                         "v"(vo), "s"(a_rsrc), "s"(soff)
                         : "memory");
        }
    };

    const auto issue_a_sub_vgpr = [&](int k_sub_offset, dword4_t (&dst)[ALoadsPerWave]) {
        if(ALoadsTotal < WavesN && n_wave >= ALoadsTotal)
            return;
        const uint32_t soff  = __builtin_amdgcn_readfirstlane(uint32_t(k_sub_offset));
        const bool is_tail_k = AllowPackedTail && (k_sub_offset + SubK > k);
        const int rem        = k - k_sub_offset;
        #pragma unroll
        for(int i = 0; i < ALoadsPerWave; ++i)
        {
            const bool oob    = is_tail_k && (int(a_kbyte[i]) >= rem);
            const uint32_t vo = !oob ? a_voff[i] : kBufferOutOfBounds;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                         : "=&v"(dst[i])
                         : "v"(vo), "s"(a_rsrc), "s"(soff)
                         : "memory");
        }
    };

    const auto write_a_vgpr_to_lds = [&](const dword4_t (&src)[ALoadsPerWave], int a_slot) {
        if(ALoadsTotal < WavesN && n_wave >= ALoadsTotal)
            return;
        const uint32_t base =
            lds_team_base + uint32_t(a_slot * StageBytesA + n_wave * ALoadsPerWave * 1024) +
            uint32_t(lane) * 16u;
        #pragma unroll
        for(int i = 0; i < ALoadsPerWave; ++i)
        {
            if constexpr(SwizzleABytes)
            {
                const dword4_t ordered{
                    int32_t(__builtin_amdgcn_perm(src[i][1], src[i][0], 0x06040200u)),
                    int32_t(__builtin_amdgcn_perm(src[i][1], src[i][0], 0x07050301u)),
                    int32_t(__builtin_amdgcn_perm(src[i][3], src[i][2], 0x06040200u)),
                    int32_t(__builtin_amdgcn_perm(src[i][3], src[i][2], 0x07050301u))};
                asm volatile("ds_write_b128 %0, %1\n" ::"v"(base + uint32_t(i * 1024)),
                             "v"(ordered)
                             : "memory");
            }
            else
                asm volatile("ds_write_b128 %0, %1\n" ::"v"(base + uint32_t(i * 1024)),
                             "v"(src[i])
                             : "memory");
        }
    };

    // B is consumed once per column tile. Keep the A load policy unchanged.
    const auto load_b_vector = [&](dword4_t& dst, uint32_t vo, uint32_t soff) {
        if constexpr((XposeOpt & 128) != 0)
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen slc\n"
                         : "=&v"(dst)
                         : "v"(vo), "s"(b_rsrc), "s"(soff)
                         : "memory");
        else
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                         : "=&v"(dst)
                         : "v"(vo), "s"(b_rsrc), "s"(soff)
                         : "memory");
    };

    // On full N tiles the final 256 weights per column take two vectors
    // per lane. Load them in MMAC order and bypass the full LDS transpose.
    constexpr bool DirectHalf = FixedHalf && !MaskNTail;
    const auto issue_b_stage = [&](int stage_idx, dword4_t (&b_dst)[N16Tiles][ChunksPerN16]) {
        const bool valid_stage = KParts == 1 || stage_idx < num_stages;
        if(!valid_stage)
        {
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                    b_dst[nt][g] = dword4_t{0, 0, 0, 0};
            return;
        }
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(stage_idx * PackedBK));
        const bool is_tail  = AllowPackedTail && tail_bytes > 0 && stage_idx == tail_stage;
        if constexpr(DirectHalf)
        {
            if(is_tail)
            {
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                {
                    const uint32_t row = uint32_t(nb + (n_wave * N16Tiles + nt) * 16 + lane % 16);
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16 / 2; ++g)
                        load_b_vector(b_dst[nt][g], row * b_pitch + (lane / 16) * 16 + g * 64, soff);
                }
                return;
            }
        }
        if constexpr(PackedFinalStage)
        {
            // Keep a single 16-byte load even when only eight bytes remain.
            // Shift the vector back within the row and select its upper half
            // after vmcnt reaches zero. A masks the unused K elements.
            if(is_tail)
            {
                const bool half = int(b_kbyte) + 8 == tail_bytes;
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const uint32_t start = b_voff_0[g] + soff - (half ? 8u : 0u);
                    #pragma unroll
                    for(int nt = 0; nt < N16Tiles; ++nt)
                    {
                        const uint32_t vo = int(b_kbyte) < tail_bytes
                                                ? start + uint32_t(nt) * b_nt_stride
                                                : kBufferOutOfBounds;
                        load_b_vector(b_dst[nt][g], vo, 0);
                    }
                }
                return;
            }
        }
        else if(is_tail)
        {
            const int kb      = int(b_kbyte);
            const bool full16 = (kb + 16 <= tail_bytes);
            const bool half8  = !full16 && (kb + 8 <= tail_bytes);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const int row     = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                    const uint32_t vo = (full16 && (!MaskNTail || row < n))
                                            ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                            : kBufferOutOfBounds;
                    load_b_vector(b_dst[nt][g], vo, soff);
                }
            if((tail_bytes & 8) != 0 && half8)
            {
                frag_a_t tmp[N16Tiles][ChunksPerN16]{};
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        const int row = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                        if(!MaskNTail || row < n)
                        {
                            const uint32_t vo = b_voff_0[g] + uint32_t(nt) * b_nt_stride;
                            asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen\n"
                                         : "=&v"(tmp[nt][g])
                                         : "v"(vo), "s"(b_rsrc), "s"(soff)
                                         : "memory");
                        }
                    }
                wasp_wait_vmcnt0();
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        b_dst[nt][g][0] = tmp[nt][g][0];
                        b_dst[nt][g][1] = tmp[nt][g][1];
                    }
            }
            return;
        }
        // BatchXpose consumes all N tiles together. Interleave their full
        // B loads at each K offset without changing the destination layout.
        constexpr bool InterleaveN = WideLinearB && BatchXpose;
        #pragma unroll
        for(int i = 0; i < N16Tiles * ChunksPerN16; ++i)
        {
            const int nt      = InterleaveN ? i % N16Tiles : i / ChunksPerN16;
            const int g       = InterleaveN ? i / N16Tiles : i % ChunksPerN16;
            const int row     = b_row_base_0 + nt * 16 + (DirectB ? 0 : g * BRowsPerLoad);
            const uint32_t vo = (!MaskNTail || row < n)
                                    ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                    : kBufferOutOfBounds;
            load_b_vector(b_dst[nt][g], vo, soff);
        }
    };

    const auto issue_b_chunk_g = [&](int stage_idx, int g, dword4_t (&b_dst)[N16Tiles][ChunksPerN16]) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(stage_idx * PackedBK));
        #pragma unroll
        for(int nt = 0; nt < N16Tiles; ++nt)
        {
            const int row     = b_row_base_0 + nt * 16 + (DirectB ? 0 : g * BRowsPerLoad);
            const uint32_t vo = (!MaskNTail || row < n)
                                    ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                    : kBufferOutOfBounds;
            load_b_vector(b_dst[nt][g], vo, soff);
        }
    };

    const auto xpose_b_one = [&](dword4_t (&b_arr)[N16Tiles][ChunksPerN16]) {
        if constexpr(BatchXpose)
        {
            constexpr uint32_t kNtLds = uint32_t(ChunksPerN16 * 1024);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const uint32_t nt_off = uint32_t(nt) * kNtLds;
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const uint32_t row_w = uint32_t(g * BRowsPerLoad) + b_r_local;
                    const uint32_t waddr =
                        nt_off + ((g == 0) ? b_xpose_w0
                                           : (lds_xpose_warp + row_w * uint32_t(PackedBK) +
                                              (b_c_local ^ (b_lds_row(row_w) & 7u)) * 16u));
                    asm volatile("ds_write_b128 %0, %1\n" ::"v"(waddr), "v"(b_arr[nt][g])
                                 : "memory");
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const uint32_t nt_off = uint32_t(nt) * kNtLds;
                #pragma unroll
                for(int ks = 0; ks < K128Steps; ++ks)
                {
                    const uint32_t c_r   = uint32_t(ks * 4) + b_cons_kgroup;
                    const uint32_t raddr = nt_off + b_xpose_rbase + (c_r ^ b_cons_sw) * 16u;
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_arr[nt][ks]) : "v"(raddr)
                                 : "memory");
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        }
        else
        {
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const uint32_t row_w = uint32_t(g * BRowsPerLoad) + b_r_local;
                    const uint32_t waddr =
                        (g == 0) ? b_xpose_w0
                                 : (lds_xpose_warp + row_w * uint32_t(PackedBK) +
                                    (b_c_local ^ (b_lds_row(row_w) & 7u)) * 16u);
                    asm volatile("ds_write_b128 %0, %1\n" ::"v"(waddr), "v"(b_arr[nt][g])
                                 : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                #pragma unroll
                for(int ks = 0; ks < K128Steps; ++ks)
                {
                    const uint32_t c_r   = uint32_t(ks * 4) + b_cons_kgroup;
                    const uint32_t raddr = b_xpose_rbase + (c_r ^ b_cons_sw) * 16u;
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_arr[nt][ks]) : "v"(raddr)
                                 : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            }
        }
    };

    const auto xpose_b = [&](dword4_t (&b_arr)[N16Tiles][ChunksPerN16], bool active = true) {
        if constexpr(DirectB)
            return;
        else if constexpr(HalfXpose)
        {
            if(active && n_wave < XposeSlots)
                xpose_b_one(b_arr);
            __syncthreads();
            if(active && n_wave >= XposeSlots)
                xpose_b_one(b_arr);
            if constexpr(AliasA1)
                __syncthreads();
        }
        else
        {
            if(active)
                xpose_b_one(b_arr);
            // Each wave must finish transposing B before overwriting its own slab with A.
            constexpr bool OwnSlab = (BOverlapMode == 13 || OverlapA) && ALoadsTotal >= WavesN &&
                                     XposeWarpBytes == ALoadsPerWave * 1024;
            if constexpr(AliasA1 && WavesN > 1 && !SplitDepth && !OwnSlab)
                __syncthreads();
        }
    };

    // For full M tiles a B-first MMAC writes adjacent columns without a
    // lane transpose. Fetch both scales before entering the K loop.
    constexpr bool ColumnStore = (XposeOpt & 256) != 0;
    static_assert(!ColumnStore ||
                  (!MaskRows && KParts == 1 &&
                   (SchedMode == 1 || SchedMode == 3 || SchedMode == 4 ||
                    (SchedMode == 2 && MIters >= 2 && MIters % 2 == 0))));
    const int first_n = nb + n_wave * N16Tiles * 16;
    W4a8ColumnScales<MIters, N16Tiles> column_scales;
    if constexpr(ColumnStore)
        column_scales.template load<MaskNTail>(scales[blockIdx.z], mb, first_n, lane, n);

    // Prefetch scales for two-stage or BK=512 streams. With three short
    // stages, delaying the scales until reduction shortens their live range.
    constexpr bool EarlyScale = ShortA && (BK == 512 || FixedStages == 2);
    W4a8KPartScales<N16Tiles, WavesN, KParts, OutputRows> k_scales;
    if constexpr(EarlyScale)
        k_scales.load(scales[blockIdx.z], mb, nb, valid_m, n);

    W4a8PairScales<PairRows> pair_scales;
    if constexpr(PairStore)
        pair_scales.load(scales[blockIdx.z], mb, first_n + 16 * k_part, lane, arg.M);

    const auto accumulate = [&](frag_a_t av, frag_a_t bv, frag_c_t cv) {
        if constexpr(ColumnStore || ParallelReduce || PairStore)
            return mmac_i8(bv, av, cv);
        else
            return mmac_i8(av, bv, cv);
    };

    // Mode 5 shares the next A fragment with the last MMAC step below.
    dword4_t prefetched_a[ALoadsPerWave];
    const auto compute_sub = [&](int a_slot,
                                 int sub,
                                 int k_sub_off,
                                 const dword4_t (&b_ready)[N16Tiles][K128Steps],
                                 frag_c_t (&acc)[MIters][N16Tiles]) {
        if constexpr((XposeOpt & 16) != 0)
            wasp_set_prio<1>();
        const uint32_t a_off = uint32_t(a_slot * StageBytesA);
        if constexpr(SchedMode == 2 && MIters == 2)
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    stage16_t ah[2];
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[0].d4) : "v"(base_h) : "memory");
                    frag_a_t b_frag[2][N16Tiles];
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            b_frag[kw][nt] =
                                w4a8_unpack_b_frag<false>(uint32_t(b_ready[nt][ks][d_idx]));
                    }
                    asm volatile("ds_read_b128 %0, %1\n"
                                 : "=&v"(ah[1].d4)
                                 : "v"(base_h + uint32_t(16 * SubK))
                                 : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(1)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[0][nt] = accumulate(ah[0].frag[kw], b_frag[kw][nt], acc[0][nt]);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[1][nt] = accumulate(ah[1].frag[kw], b_frag[kw][nt], acc[1][nt]);
                }
            }
        }
        else if constexpr(SchedMode == 2 && MIters >= 4 && (MIters % 2 == 0))
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    stage16_t ah[2][2];
                    asm volatile("ds_read_b128 %0, %1\n" : "=&v"(ah[0][0].d4) : "v"(base_h) : "memory");
                    asm volatile("ds_read_b128 %0, %1\n"
                                 : "=&v"(ah[0][1].d4)
                                 : "v"(base_h + uint32_t(16 * SubK))
                                 : "memory");
                    frag_a_t b_frag[2][N16Tiles];
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            b_frag[kw][nt] =
                                w4a8_unpack_b_frag<SwizzleABytes>(uint32_t(b_ready[nt][ks][d_idx]));
                    }
                    #pragma unroll
                    for(int pair_idx = 0; pair_idx < MIters / 2; ++pair_idx)
                    {
                        const int c_buf = pair_idx & 1;
                        const int n_buf = c_buf ^ 1;
                        if(pair_idx + 1 < MIters / 2)
                        {
                            const int r2 = (pair_idx + 1) * 2;
                            asm volatile("ds_read_b128 %0, %1\n"
                                         : "=&v"(ah[n_buf][0].d4)
                                         : "v"(base_h + uint32_t(r2 * 16 * SubK))
                                         : "memory");
                            asm volatile("ds_read_b128 %0, %1\n"
                                         : "=&v"(ah[n_buf][1].d4)
                                         : "v"(base_h + uint32_t((r2 + 1) * 16 * SubK))
                                         : "memory");
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        else
                        {
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        const int r0 = pair_idx * 2;
                        #pragma unroll
                        for(int kw = 0; kw < 2; ++kw)
                        {
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[r0][nt] = accumulate(ah[c_buf][0].frag[kw], b_frag[kw][nt], acc[r0][nt]);
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[r0 + 1][nt] =
                                    accumulate(ah[c_buf][1].frag[kw], b_frag[kw][nt], acc[r0 + 1][nt]);
                        }
                    }
                }
            }
        }
        else if constexpr(SchedMode == 3)
        {
            // Each half-step consumes four 16-byte A fragments. Leave the next
            // four LDS reads outstanding while issuing the current MMACs.
            static_assert(MIters == 4 && (DeepRing || !AllowPackedTail) && KParts == 1);
            constexpr int Steps = 2 * SubK128;
            stage16_t ah[2][MIters];
            const auto fetch = [&](int step) {
                const uint32_t base = a_read_base[step / 2][step % 2] + a_off;
                #pragma unroll
                for(int m = 0; m < MIters; ++m)
                    asm volatile("ds_read_b128 %0, %1\n"
                                 : "=&v"(ah[step % 2][m].d4)
                                 : "v"(base + uint32_t(m * 16 * SubK))
                                 : "memory");
            };
            fetch(0);
            #pragma unroll
            for(int step = 0; step < Steps; ++step)
            {
                const int ks = sub * SubK128 + step / 2;
                frag_a_t b_frag[2][N16Tiles];
                #pragma unroll
                for(int kw = 0; kw < 2; ++kw)
                    #pragma unroll
                    for(int nt = 0; nt < N16Tiles; ++nt)
                        b_frag[kw][nt] = w4a8_unpack_b_frag<SwizzleABytes>(
                            uint32_t(b_ready[nt][ks][(step % 2) * 2 + kw]));
                if(step + 1 < Steps)
                    fetch(step + 1);
                __builtin_amdgcn_sched_barrier(0);
                if(step + 1 < Steps)
                    asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
                else
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int kw = 0; kw < 2; ++kw)
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[m][nt] = accumulate(
                                ah[step % 2][m].frag[kw], b_frag[kw][nt], acc[m][nt]);
            }
        }
        else if constexpr(SchedMode == 4)
        {
            static_assert((!AllowPackedTail || SplitDepth) && MIters >= 2 && (MIters % 2 == 0));
            constexpr int RowsPerStep = (XposeOpt & 2048) ? 4 : 2;
            static_assert(MIters % RowsPerStep == 0);
            constexpr int StepsPerHalf = MIters / RowsPerStep;
            constexpr int TotalSteps   = 2 * SubK128 * StepsPerHalf;
            stage16_t ah[2][RowsPerStep];
            const auto fetch_rows = [&](int step) {
                const int half_idx    = step / StepsPerHalf;
                const int group_idx    = step % StepsPerHalf;
                const int s128        = half_idx / 2;
                const int h           = half_idx % 2;
                const uint32_t base_h = a_read_base[s128][h] + a_off;
                const int r0          = group_idx * RowsPerStep;
                #pragma unroll
                for(int r = 0; r < RowsPerStep; ++r)
                    asm volatile("ds_read_b128 %0, %1\n"
                                 : "=&v"(ah[step & 1][r].d4)
                                 : "v"(base_h + uint32_t((r0 + r) * 16 * SubK))
                                 : "memory");
            };
            fetch_rows(0);
            frag_a_t b_frag[2][N16Tiles];
            #pragma unroll
            for(int step = 0; step < TotalSteps; ++step)
            {
                const int half_idx = step / StepsPerHalf;
                const int group_idx = step % StepsPerHalf;
                if(group_idx == 0)
                {
                    const int s128 = half_idx / 2;
                    const int h    = half_idx % 2;
                    const int ks   = sub * SubK128 + s128;
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            b_frag[kw][nt] =
                                w4a8_unpack_b_frag<SwizzleABytes>(uint32_t(b_ready[nt][ks][d_idx]));
                    }
                }
                if(step + 1 < TotalSteps)
                {
                    fetch_rows(step + 1);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(RowsPerStep) : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                }
                else
                {
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                }
                // The opposite slot is no longer being read. Publish the
                // next A tile before the final MMACs, then wait for its LDS
                // writes at the next substep. Slot zero of a new BK stage
                // must wait until the B transpose frees its scratch space.
                if constexpr(PingPongA)
                {
                    if(step == TotalSteps - 1 && sub + 1 < KSub)
                    {
                        wasp_wait_vmcnt0();
                        write_a_vgpr_to_lds(prefetched_a, a_slot ^ 1);
                    }
                }
                const int c_buf = step & 1;
                const int r0    = group_idx * RowsPerStep;
                #pragma unroll
                for(int kw = 0; kw < 2; ++kw)
                {
                    #pragma unroll
                    for(int r = 0; r < RowsPerStep; ++r)
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            acc[r0 + r][nt] = accumulate(
                                ah[c_buf][r].frag[kw], b_frag[kw][nt], acc[r0 + r][nt]);
                }
            }
        }
        else if constexpr(SchedMode == 1)
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    stage16_t ah[MIters];
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                        asm volatile("ds_read_b128 %0, %1\n"
                                     : "=&v"(ah[m].d4)
                                     : "v"(base_h + uint32_t(m * 16 * SubK))
                                     : "memory");
                    frag_a_t b_frag[2][N16Tiles];
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            b_frag[kw][nt] =
                                w4a8_unpack_b_frag<SwizzleABytes>(uint32_t(b_ready[nt][ks][d_idx]));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                        #pragma unroll
                        for(int m = 0; m < MIters; ++m)
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[m][nt] = accumulate(ah[m].frag[kw], b_frag[kw][nt], acc[m][nt]);
                }
            }
        }
        else
        {
            #pragma unroll
            for(int s128 = 0; s128 < SubK128; ++s128)
            {
                if(AllowPackedTail && (k_sub_off + s128 * 128 >= k))
                    continue;
                const int ks = sub * SubK128 + s128;
                #pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    stage16_t ah[MIters];
                    const uint32_t base_h = a_read_base[s128][h] + a_off;
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                        asm volatile("ds_read_b128 %0, %1\n"
                                     : "=&v"(ah[m].d4)
                                     : "v"(base_h + uint32_t(m * 16 * SubK))
                                     : "memory");
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    #pragma unroll
                    for(int kw = 0; kw < 2; ++kw)
                    {
                        const int d_idx = h * 2 + kw;
                        frag_a_t b_frag[N16Tiles];
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            b_frag[nt] = w4a8_unpack_b_frag<false>(uint32_t(b_ready[nt][ks][d_idx]));
                        #pragma unroll
                        for(int m = 0; m < MIters; ++m)
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[m][nt] = mmac_i8(ah[m].frag[kw], b_frag[nt], acc[m][nt]);
                    }
                }
            }
        }
        if constexpr((XposeOpt & 16) != 0)
            wasp_set_prio<0>();
    };

    float sb[N16Tiles][4]{};
    float sa;
    constexpr int WaveWidthN = N16Tiles * 16;
    const int first_col = nb + n_wave * WaveWidthN + (lane / 16) * 4;
    const int output_row = mb + (lane & 15);
    constexpr bool PrefetchM16 = FixedHalf || (XposeOpt & 16384) != 0;
    if constexpr(PrefetchM16)
    {
        static_assert(MIters == 1 && !ColumnStore && !ContiguousColumns && KParts == 1);
        w4a8_prefetch_m16_scales<MaskRows, MaskNTail>(
            scales[blockIdx.z], sa, sb, output_row, first_col, arg.M, n);
    }

    frag_c_t acc[MIters][N16Tiles]{};
    if constexpr(BOverlapMode == 3)
    {
        (void)issue_b_stage;
        dword4_t b_buf[N16Tiles][ChunksPerN16];
        dword4_t a_vgpr[2][ALoadsPerWave];

        issue_b_stage(k_part, b_buf);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf);

        for(int iter = 0; iter < loop_iters; ++iter)
        {
            const int stage_idx   = k_part + iter * KParts;
            const int next_stage  = stage_idx + KParts;
            const bool has_next   = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp    = KParts == 1 || stage_idx < num_stages;

            const int k0 = stage_idx * BK;
            const int k1 = k0 + 128;
            const int k2 = k0 + 256;
            const int k3 = k0 + 384;
            const bool v0 = do_comp && (!AllowPackedTail || k0 < k);
            const bool v1 = do_comp && (!AllowPackedTail || k1 < k);
            const bool v2 = do_comp && (!AllowPackedTail || k2 < k);
            const bool v3 = do_comp && (!AllowPackedTail || k3 < k);

            if(v1)
                issue_a_sub(k1, 1);
            if(v2)
                issue_a_sub_vgpr(k2, a_vgpr[0]);
            if(v3)
                issue_a_sub_vgpr(k3, a_vgpr[1]);
            if(v0)
                compute_sub(0, 0, k0, b_buf, acc);
            if(v1 || v2 || v3)
            {
                wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
            }

            if(next_valid)
                issue_b_chunk_g(next_stage, 0, b_buf);
            if(v2)
                write_a_vgpr_to_lds(a_vgpr[0], 0);
            if(v1)
                compute_sub(1, 1, k1, b_buf, acc);
            if(next_valid)
                issue_b_chunk_g(next_stage, 1, b_buf);
            if(v2)
            {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                if constexpr(WavesN > 1)
                    __syncthreads();
            }

            if(v3)
                write_a_vgpr_to_lds(a_vgpr[1], 1);
            if(v2)
                compute_sub(0, 2, k2, b_buf, acc);
            if(next_valid)
                issue_b_chunk_g(next_stage, 2, b_buf);
            if(v3)
            {
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                if constexpr(WavesN > 1)
                    __syncthreads();
            }

            if(next_valid)
                issue_a_sub(next_stage * BK, 0);
            if(v3)
                compute_sub(1, 3, k3, b_buf, acc);
            if(next_valid)
                issue_b_chunk_g(next_stage, 3, b_buf);
            if(has_next)
            {
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                if(next_valid)
                    xpose_b(b_buf);
            }
        }
    }
    else if constexpr(BOverlapMode == 2)
    {
        (void)issue_b_chunk_g;
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_vgpr[KSub - 1][ALoadsPerWave];

        issue_b_stage(k_part, b_buf[0]);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf[0]);

        const auto run_stage = [&](int b_slot, int iter) {
            const int stage_idx   = k_part + iter * KParts;
            const int next_stage  = stage_idx + KParts;
            const bool has_next   = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp    = KParts == 1 || stage_idx < num_stages;
            auto& b_cur           = b_slot == 0 ? b_buf[0] : b_buf[1];
            auto& b_nxt           = b_slot == 0 ? b_buf[1] : b_buf[0];

            if(do_comp)
            {
                #pragma unroll
                for(int s = 1; s < KSub; ++s)
                {
                    const int ks_off = stage_idx * BK + s * SubK;
                    if(!AllowPackedTail || ks_off < k)
                        issue_a_sub_vgpr(ks_off, a_vgpr[s - 1]);
                }
                wasp_wait_vmcnt0();
            }
            if(next_valid)
                issue_b_stage(next_stage, b_nxt);

            #pragma unroll
            for(int s = 0; s < KSub; ++s)
            {
                const int cur_a  = s & 1;
                const int nxt_a  = cur_a ^ 1;
                const int k_off  = stage_idx * BK + s * SubK;
                const bool v_cur = do_comp && (!AllowPackedTail || k_off < k);
                if(s + 1 < KSub)
                {
                    const int nk_off = stage_idx * BK + (s + 1) * SubK;
                    if(do_comp && (!AllowPackedTail || nk_off < k))
                        write_a_vgpr_to_lds(a_vgpr[s], nxt_a);
                }
                if(v_cur)
                    compute_sub(cur_a, s, k_off, b_cur, acc);
                if(s + 1 < KSub)
                {
                    const int nk_off = stage_idx * BK + (s + 1) * SubK;
                    if(do_comp && (!AllowPackedTail || nk_off < k))
                        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                    if constexpr(WavesN > 1)
                        __syncthreads();
                }
            }

            if(has_next)
            {
                if(next_valid)
                    issue_a_sub(next_stage * BK, 0);
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                if(next_valid)
                    xpose_b(b_nxt);
            }
        };

        int iter = 0;
        for(; iter + 1 < loop_iters; iter += 2)
        {
            run_stage(0, iter);
            run_stage(1, iter + 1);
        }
        if(iter < loop_iters)
            run_stage(0, iter);
    }
    else if constexpr(BOverlapMode == 4)
    {
        (void)issue_a_sub_vgpr;
        (void)write_a_vgpr_to_lds;
        (void)issue_b_chunk_g;
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_vgpr[KSub > 2 ? (KSub - 2) : 1][ALoadsPerWave];

        issue_b_stage(k_part, b_buf[0]);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf[0]);

        const auto run_stage = [&](int b_slot, int iter) {
            const int stage_idx   = k_part + iter * KParts;
            const int next_stage  = stage_idx + KParts;
            const bool has_next   = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp    = KParts == 1 || stage_idx < num_stages;
            auto& b_cur           = b_slot == 0 ? b_buf[0] : b_buf[1];
            auto& b_nxt           = b_slot == 0 ? b_buf[1] : b_buf[0];

            if(do_comp)
            {
                const int k1_off = stage_idx * BK + SubK;
                if(!AllowPackedTail || k1_off < k)
                    issue_a_sub(k1_off, 1);
                if constexpr(KSub > 2)
                {
                    #pragma unroll
                    for(int s = 2; s < KSub; ++s)
                    {
                        const int ks_off = stage_idx * BK + s * SubK;
                        if(!AllowPackedTail || ks_off < k)
                            issue_a_sub_vgpr(ks_off, a_vgpr[s - 2]);
                    }
                }
                const int k0_off = stage_idx * BK;
                if(!AllowPackedTail || k0_off < k)
                    compute_sub(0, 0, k0_off, b_cur, acc);
                wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
            }
            else if constexpr(WavesN > 1)
                __syncthreads();

            if(next_valid)
                issue_b_stage(next_stage, b_nxt);

            #pragma unroll
            for(int s = 1; s < KSub; ++s)
            {
                const int cur_a  = s & 1;
                const int nxt_a  = cur_a ^ 1;
                const int k_off  = stage_idx * BK + s * SubK;
                const bool v_cur = do_comp && (!AllowPackedTail || k_off < k);
                if constexpr(KSub > 2)
                {
                    if(s + 1 < KSub)
                    {
                        const int nk_off = stage_idx * BK + (s + 1) * SubK;
                        if(do_comp && (!AllowPackedTail || nk_off < k))
                            write_a_vgpr_to_lds(a_vgpr[s - 1], nxt_a);
                    }
                }
                if(s + 1 == KSub && next_valid)
                    issue_a_sub(next_stage * BK, 0);
                if(v_cur)
                    compute_sub(cur_a, s, k_off, b_cur, acc);
                if constexpr(KSub > 2)
                {
                    if(s + 1 < KSub)
                    {
                        const int nk_off = stage_idx * BK + (s + 1) * SubK;
                        if(do_comp && (!AllowPackedTail || nk_off < k))
                            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                        if constexpr(WavesN > 1)
                            __syncthreads();
                    }
                }
            }

            if(has_next)
            {
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                xpose_b(b_nxt, next_valid);
            }
        };

        int iter = 0;
        for(; iter + 1 < loop_iters; iter += 2)
        {
            run_stage(0, iter);
            run_stage(1, iter + 1);
        }
        if(iter < loop_iters)
            run_stage(0, iter);
    }
    else if constexpr(DeepRing)
    {
        (void)issue_a_sub;
        (void)issue_b_chunk_g;
        static_assert(KSub == 1 && KParts == 1 && ALoadsTotal >= WavesN && !HalfXpose);
        // At BK=128 one 16-byte load per lane covers the entire N16 tile.
        // Its register layout already matches MMAC, so the ring only stages A in LDS.
        static_assert(BOverlapMode == 9 ? (DirectB && BK == 128 && FixedStages > 0) : !DirectB);
        constexpr int RingSlots  = BOverlapMode == 9 ? 2 : BOverlapMode >= 10 ? 5 : BOverlapMode - 4;
        constexpr int StageLoads = ALoadsPerWave + N16Tiles * ChunksPerN16;
        static_assert(StageLoads * (RingSlots - 1) <= 63);
        dword4_t b_buf[RingSlots][N16Tiles][ChunksPerN16];
        dword4_t a_buf[RingSlots][ALoadsPerWave];
        const auto prefetch = [&](int st,
                                  dword4_t (&b_dst)[N16Tiles][ChunksPerN16],
                                  dword4_t (&a_dst)[ALoadsPerWave]) {
            issue_b_stage(st, b_dst);
            issue_a_sub_vgpr(st * BK, a_dst);
        };
        if constexpr(SplitDepth)
        {
            // Load the first two A slabs, then stream all five packed K
            // segments of the same B rows before advancing to the next rows.
            issue_a_sub_vgpr(0, a_buf[0]);
            issue_a_sub_vgpr(BK, a_buf[1]);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                    #pragma unroll
                    for(int st = 0; st < RingSlots; ++st)
                    {
                        const bool tail = st == RingSlots - 1 && tail_bytes != 0;
                        const bool half = tail && int(b_kbyte) + 8 == tail_bytes;
                        // Bias the scalar base, never the row-relative vector
                        // offset. Row zero may start with just eight valid bytes.
                        const uint32_t bias = st == RingSlots - 1 ? 8u : 0u;
                        const uint32_t vo = !tail || int(b_kbyte) < tail_bytes
                                                ? b_voff_0[g] + nt * b_nt_stride +
                                                      (half ? 0u : bias)
                                                : kBufferOutOfBounds;
                        load_b_vector(b_buf[st][nt][g], vo, st * PackedBK - bias);
                    }
        }
        else
        {
            #pragma unroll
            for(int i = 0; i < RingSlots - 1; ++i)
                if(i < loop_iters)
                    prefetch(i, b_buf[i], a_buf[i]);
        }

        const auto run_step = [&](auto slot_ic, int stage) {
            constexpr int slot = decltype(slot_ic)::value;
            const int next     = stage + RingSlots - 1;
            if constexpr(SplitDepth)
            {
                // Retire all packed rows before the first transpose.
                // Later stages may leave the next A slab in flight.
                constexpr bool prefetch_a = slot > 0 && slot + 1 < RingSlots;
                if constexpr(prefetch_a)
                    issue_a_sub_vgpr((slot + 1) * BK, a_buf[slot + 1]);
                constexpr int wait = prefetch_a ? ALoadsPerWave : 0;
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(wait) : "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            else if(next < loop_iters)
            {
                constexpr int next_slot = (slot + RingSlots - 1) % RingSlots;
                prefetch(next, b_buf[next_slot], a_buf[next_slot]);
                asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"((RingSlots - 1) * StageLoads)
                             : "memory");
            }
            else
            {
                const int rem = loop_iters - 1 - stage;
                if(rem == 0)
                    wasp_wait_vmcnt0();
                else if(rem == 1)
                    asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(StageLoads) : "memory");
                else if(rem == 2 || RingSlots < 5)
                    asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(2 * StageLoads) : "memory");
                else
                    asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(3 * StageLoads) : "memory");
            }
            if constexpr(PackedFinalStage)
            {
                if(stage == tail_stage && int(b_kbyte) + 8 == tail_bytes)
                {
                    #pragma unroll
                    for(int nt = 0; nt < N16Tiles; ++nt)
                        #pragma unroll
                        for(int g = 0; g < ChunksPerN16; ++g)
                        {
                            b_buf[slot][nt][g][0] = b_buf[slot][nt][g][2];
                            b_buf[slot][nt][g][1] = b_buf[slot][nt][g][3];
                        }
                }
            }
            if(stage > 0)
                __syncthreads();
            xpose_b(b_buf[slot]);
            write_a_vgpr_to_lds(a_buf[slot], 0);
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __syncthreads();
            compute_sub(0, 0, stage * BK, b_buf[slot], acc);
        };

        int stage = 0;
        constexpr int Unroll = FixedStages > 0 ? FixedStages / RingSlots : 1;
        static_assert(Unroll > 0);
        #pragma unroll Unroll
        for(; stage + RingSlots <= loop_iters; stage += RingSlots)
        {
            run_step(std::integral_constant<int, 0>{}, stage);
            run_step(std::integral_constant<int, 1>{}, stage + 1);
            if constexpr(RingSlots >= 3)
                run_step(std::integral_constant<int, 2>{}, stage + 2);
            if constexpr(RingSlots >= 4)
                run_step(std::integral_constant<int, 3>{}, stage + 3);
            if constexpr(RingSlots == 5)
                run_step(std::integral_constant<int, 4>{}, stage + 4);
        }
        if(stage < loop_iters)
            run_step(std::integral_constant<int, 0>{}, stage);
        if(stage + 1 < loop_iters)
            run_step(std::integral_constant<int, 1>{}, stage + 1);
        if constexpr(RingSlots >= 4)
        {
            if(stage + 2 < loop_iters)
                run_step(std::integral_constant<int, 2>{}, stage + 2);
        }
        if constexpr(RingSlots == 5)
        {
            if(stage + 3 < loop_iters)
                run_step(std::integral_constant<int, 3>{}, stage + 3);
        }
    }
    else if constexpr(FixedPrefetch)
    {
        // Every wave issues the same number of loads. The next slot may remain
        // outstanding while this wave consumes the current A and B fragments.
        static_assert(FixedStages >= 2 && FixedStages <= 4 && (FullA || KSub == 2));
        static_assert(!ParallelReduce || FullA || FixedStages <= 3);
        static_assert(ALoadsTotal >= WavesN && !HalfXpose && !MaskNTail && EarlyBChunks == 0);
        constexpr int StageLoads = KSub * ALoadsPerWave + N16Tiles * ChunksPerN16;
        // The eight-row slab fits all two or three stages in registers.
        // Full 16-row slabs use a rolling pair. Smaller split-K
        // tiles can hold the entire partition in flight.
        constexpr int Slots = ParallelReduce && (!FullA || ShortA) ? FixedStages : 2;
        static_assert(StageLoads * (Slots - 1) <= 63);
        dword4_t b_buf[Slots][N16Tiles][ChunksPerN16];
        dword4_t a_buf[Slots][KSub][ALoadsPerWave];
        const auto prefetch = [&](int stage, int slot) {
            const int part_stage = stage * KParts + k_part;
            issue_b_stage(part_stage, b_buf[slot]);
            #pragma unroll
            for(int sub = 0; sub < KSub; ++sub)
                issue_a_sub_vgpr(part_stage * BK + sub * SubK, a_buf[slot][sub]);
        };

        #pragma unroll
        for(int s = 0; s < Slots - 1; ++s)
            prefetch(s, s);
        #pragma unroll
        for(int stage = 0; stage < FixedStages; ++stage)
        {
            const int slot = stage % Slots;
            const int next = stage + Slots - 1;
            if(next < FixedStages)
            {
                prefetch(next, next % Slots);
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"((Slots - 1) * StageLoads) : "memory");
            }
            else if(stage + 1 < FixedStages)
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(StageLoads) : "memory");
            else
                wasp_wait_vmcnt0();

            // The transpose and A tiles share one LDS allocation.
            // Finish all reads before another wave can reuse that storage.
            if(stage > 0)
                __syncthreads();
            // xpose_b synchronizes after transposition when AliasA1 is set.
            xpose_b(b_buf[slot]);
            #pragma unroll
            for(int sub = 0; sub < KSub; ++sub)
            {
                if(sub > 0)
                    __syncthreads();
                write_a_vgpr_to_lds(a_buf[slot][sub], 0);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                __syncthreads();
                compute_sub(0, sub, (stage * KParts + k_part) * BK + sub * SubK,
                            b_buf[slot], acc);
            }
        }
    }
    else if constexpr(BOverlapMode == 5)
    {
        (void)issue_a_sub;
        dword4_t packed[N16Tiles][ChunksPerN16];
        issue_b_stage(0, packed);
        issue_a_sub_vgpr(0, prefetched_a);
        constexpr int Unroll = FixedStages > 0 ? FixedStages : 1;
        #pragma unroll Unroll
        for(int stage = 0; stage < loop_iters; ++stage)
        {
            // B precedes A in the VMEM queue. Only the A loads may remain
            // outstanding during the wave-local transpose.
            if constexpr(OverlapA)
            {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(%0)" ::"n"(ALoadsPerWave) : "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            else
                wasp_wait_vmcnt0();
            if(!PingPongA && (!OverlapA || stage > 0))
                __syncthreads();
            if(PackedFinalStage && stage == tail_stage && int(b_kbyte) + 8 == tail_bytes)
            {
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                    {
                        packed[nt][g][0] = packed[nt][g][2];
                        packed[nt][g][1] = packed[nt][g][3];
                    }
            }
            xpose_b(packed);
            if constexpr(OverlapA)
                wasp_wait_vmcnt0();
            const bool has_next = stage + 1 < loop_iters;
            #pragma unroll
            for(int sub = 0; sub < KSub; ++sub)
            {
                const int offset = stage * BK + sub * SubK;
                if(PackedFinalStage && offset >= k)
                    break;
                const int slot = PingPongA ? (sub & 1) : 0;
                if(!PingPongA || sub == 0)
                    write_a_vgpr_to_lds(prefetched_a, slot);
                asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                __syncthreads();
                if constexpr(PrefetchStage)
                {
                    if(sub + 1 == KSub)
                    {
                        // Only the final K128 fragment is still live. Preserve it
                        // while the next B and A loads reuse the stage registers.
                        dword4_t last[N16Tiles][ChunksPerN16];
                        #pragma unroll
                        for(int nt = 0; nt < N16Tiles; ++nt)
                            last[nt][sub] = packed[nt][sub];
                        if(has_next)
                        {
                            if constexpr(OverlapA)
                                __builtin_amdgcn_sched_barrier(0);
                            else
                                issue_a_sub_vgpr(offset + SubK, prefetched_a);
                            #pragma unroll
                            for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                                issue_b_chunk_g(stage + 1, g, packed);
                            if constexpr(OverlapA)
                            {
                                // B must precede A for the partial VMEM wait above.
                                __builtin_amdgcn_sched_barrier(0);
                                issue_a_sub_vgpr(offset + SubK, prefetched_a);
                            }
                        }
                        compute_sub(slot, sub, offset, last, acc);
                        continue;
                    }
                }
                if(PackedFinalStage ? offset + SubK < k : (sub + 1 < KSub || (has_next && !OverlapA)))
                    issue_a_sub_vgpr(offset + SubK, prefetched_a);
                compute_sub(slot, sub, offset, packed, acc);
                const bool prefetch_b = has_next && sub < EarlyBChunks;
                if(prefetch_b)
                    issue_b_chunk_g(stage + 1, sub, packed);
                if(!PingPongA && sub + 1 < KSub)
                {
                    if(prefetch_b)
                    {
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(N16Tiles) : "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    else
                        wasp_wait_vmcnt0();
                    __syncthreads();
                }
                else if(sub + 1 == KSub && has_next)
                {
                    if constexpr(EarlyBChunks == 0)
                        issue_b_stage(stage + 1, packed);
                    else
                    {
                        #pragma unroll
                        for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                            issue_b_chunk_g(stage + 1, g, packed);
                    }
                    if constexpr(OverlapA)
                        issue_a_sub_vgpr(offset + SubK, prefetched_a);
                }
            }
        }
    }
    else if constexpr(BOverlapMode == 13)
    {
        static_assert(BK == 512 && SubK == 256 && KParts == 1 && !AllowPackedTail &&
                      !DirectB && !BatchXpose && (EarlyBChunks == 0 || EarlyBChunks == 2));
        (void)issue_a_sub;
        dword4_t packed[N16Tiles][ChunksPerN16];
        dword4_t next_a[ALoadsPerWave];
        issue_b_stage(0, packed);
        issue_a_sub_vgpr(0, next_a);

        const auto publish_a = [&]() {
            write_a_vgpr_to_lds(next_a, 0);
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            __syncthreads();
        };
        for(int stage = 0; stage < loop_iters; ++stage)
        {
            const bool has_next = stage + 1 < loop_iters;
            const int offset    = stage * BK;
            wasp_wait_vmcnt0();
            __syncthreads();
            xpose_b(packed);
            publish_a();
            issue_a_sub_vgpr(offset + SubK, next_a);
            compute_sub(0, 0, offset, packed, acc);

            // The first half has retired. Its packed registers may receive B[next]
            // while we wait for the second half of A.
            if(has_next)
            {
                #pragma unroll
                for(int g = 0; g < EarlyBChunks; ++g)
                    issue_b_chunk_g(stage + 1, g, packed);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(EarlyBChunks * N16Tiles) : "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            else
                wasp_wait_vmcnt0();
            __syncthreads();
            publish_a();

            dword4_t incoming[N16Tiles][ChunksPerN16];
            if(has_next)
            {
                issue_a_sub_vgpr(offset + BK, next_a);
                #pragma unroll
                for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                    issue_b_chunk_g(stage + 1, g, incoming);
            }
            compute_sub(0, 1, offset + SubK, packed, acc);
            if(has_next)
            {
                // Inline-asm loads must complete before any register copies.
                wasp_wait_vmcnt0();
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                        packed[nt][g] = incoming[nt][g];
            }
        }
    }
    else if constexpr(BOverlapMode == 12)
    {
        static_assert(BK == 512 && SubK == 256 && KParts == 1 && N16Tiles == 1);
        static_assert(!MaskRows && !MaskNTail && !AllowPackedTail && !DirectB);
        static_assert(!HalfXpose && !AliasA1 && ALoadsTotal >= WavesN);
        static_assert(EarlyBChunks > 0 && EarlyBChunks <= ChunksPerN16);

        // The LDS destination is linear in lane ID. Apply the inverse of the
        // consumer's XOR to the source column, keeping the original NT pitch.
        const auto load_b_lds = [&](int stage, int first, int last) {
            const uint32_t soff = stage * PackedBK;
            #pragma unroll
            for(int g = 0; g < ChunksPerN16; ++g)
            {
                if(g < first || g >= last)
                    continue;
                const uint32_t row = b_r_local + g * BRowsPerLoad;
                const uint32_t vo  = uint32_t(b_row_base_0 + g * BRowsPerLoad) * b_pitch +
                                     (b_c_local ^ (row & 7u)) * 16u;
                const uint32_t m0  = __builtin_amdgcn_readfirstlane(lds_xpose_warp + g * 1024);
                asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, %3 offen lds\n"
                             : : "s"(m0), "v"(vo), "s"(b_rsrc), "s"(soff) : "memory");
            }
        };

        load_b_lds(0, 0, ChunksPerN16);
        issue_a_sub(0, 0);
        #pragma unroll 1
        for(int stage = 0; stage < loop_iters; ++stage)
        {
            wasp_wait_vmcnt0();
            dword4_t b[1][ChunksPerN16];
            #pragma unroll
            for(int ks = 0; ks < K128Steps; ++ks)
            {
                const uint32_t col  = (ks * 4 + b_cons_kgroup) ^ b_cons_sw;
                const uint32_t addr = b_xpose_rbase + col * 16u;
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b[0][ks]) : "v"(addr) : "memory");
            }
            // Retire B reads before refilling this wave's slab. The barrier
            // also publishes A[0] and retires the previous reads of A[1].
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __syncthreads();
            const bool more = stage + 1 < loop_iters;
            issue_a_sub(stage * BK + SubK, 1);
            if(more)
                load_b_lds(stage + 1, 0, EarlyBChunks);
            compute_sub(0, 0, stage * BK, b, acc);

            // Only the B loads issued after A[1] can remain outstanding.
            if(more)
                asm volatile("s_waitcnt vmcnt(%0)" : : "n"(EarlyBChunks) : "memory");
            else
                wasp_wait_vmcnt0();
            __syncthreads();
            if(more)
            {
                load_b_lds(stage + 1, EarlyBChunks, ChunksPerN16);
                issue_a_sub((stage + 1) * BK, 0);
            }
            compute_sub(1, 1, stage * BK + SubK, b, acc);
        }
    }
    else if constexpr(PairedB)
    {
        static_assert(BK == 512 && KSub == 2 && KParts == 1 && N16Tiles == 1 && !MaskNTail &&
                      !DirectB && !AllowPackedTail && HalfXpose && AliasA1);
        dword4_t packed[2][N16Tiles][ChunksPerN16];
        const auto issue_pair = [&](int stage) {
            // Fetch adjacent K segments of the same rows consecutively.
            #pragma unroll
            for(int g = 0; g < ChunksPerN16; ++g)
                #pragma unroll
                for(int j = 0; j < 2; ++j)
                    issue_b_chunk_g(stage + j, g, packed[j]);
        };
        issue_a_sub(0, 0);
        issue_pair(0);
        for(int pair = 0; pair < loop_iters; pair += 2)
        {
            #pragma unroll
            for(int j = 0; j < 2; ++j)
            {
                const int offset = (pair + j) * BK;
                // The last request belongs to packed[1]. It need not finish
                // before the first transpose. The A[1] wait drains it below.
                if(j == 0)
                    asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
                else
                    wasp_wait_vmcnt0();
                __syncthreads();
                xpose_b(packed[j]);
                issue_a_sub(offset + SubK, 1);
                compute_sub(0, 0, offset, packed[j], acc);
                wasp_wait_vmcnt0();
                __syncthreads();
                const bool more = pair + j + 1 < loop_iters;
                if(more)
                    issue_a_sub(offset + BK, 0);
                if(j == 0)
                    compute_sub(1, 1, offset + SubK, packed[0], acc);
                else
                {
                    // Retain the current operands until their final MMACs
                    // finish, even when both packed slots are refilled.
                    dword4_t last[N16Tiles][ChunksPerN16];
                    #pragma unroll
                    for(int g = 0; g < ChunksPerN16; ++g)
                        last[0][g] = packed[1][0][g];
                    if(more)
                        issue_pair(pair + 2);
                    compute_sub(1, 1, offset + SubK, last, acc);
                }
            }
        }
    }
    else if constexpr(BOverlapMode == 1)
    {
        (void)issue_a_sub_vgpr;
        (void)write_a_vgpr_to_lds;
        static_assert(EarlyBChunks == 0 ||
                      (KParts == 1 && EarlyBChunks <= ChunksPerN16 && !AllowPackedTail));
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        issue_b_stage(k_part, b_buf[0]);
        issue_a_sub(k_part * BK, 0);
        wasp_wait_vmcnt0();
        if constexpr(WavesN > 1)
            __syncthreads();
        xpose_b(b_buf[0]);

        const auto run_stage = [&](int b_slot, int iter) {
            const int stage_idx   = k_part + iter * KParts;
            const int next_stage  = stage_idx + KParts;
            const bool has_next   = iter + 1 < loop_iters;
            const bool next_valid = has_next && (KParts == 1 || next_stage < num_stages);
            const bool do_comp    = KParts == 1 || stage_idx < num_stages;
            auto& b_cur           = b_slot == 0 ? b_buf[0] : b_buf[1];
            auto& b_nxt           = b_slot == 0 ? b_buf[1] : b_buf[0];

            #pragma unroll
            for(int sub = 0; sub < KSub; ++sub)
            {
                const int cur_a      = sub & 1;
                const int nxt_a      = cur_a ^ 1;
                const int k_off      = stage_idx * BK + sub * SubK;
                const bool sub_valid = do_comp && (!AllowPackedTail || k_off < k);
                if(sub + 1 < KSub)
                {
                    const int nk_off = k_off + SubK;
                    if(do_comp && (!AllowPackedTail || nk_off < k))
                        issue_a_sub(nk_off, nxt_a);
                    // A full N tile with a fixed half-K tail has a known number
                    // of B loads. Issue the whole next tile one A substep early.
                    if(DirectHalf && sub == KSub - 2 && next_valid)
                        issue_b_stage(next_stage, b_nxt);
                    else if(EarlyBChunks > 0 && sub == KSub - 2 && next_valid)
                    {
                        #pragma unroll
                        for(int g = 0; g < EarlyBChunks; ++g)
                            issue_b_chunk_g(next_stage, g, b_nxt);
                    }
                }
                else if(next_valid)
                {
                    constexpr bool AFirst = (XposeOpt & 65536) != 0;
                    if constexpr(AFirst)
                        issue_a_sub(next_stage * BK, 0);
                    if constexpr(EarlyBChunks > 0)
                    {
                        #pragma unroll
                        for(int g = EarlyBChunks; g < ChunksPerN16; ++g)
                            issue_b_chunk_g(next_stage, g, b_nxt);
                    }
                    else if constexpr(!DirectHalf)
                        issue_b_stage(next_stage, b_nxt);
                    if constexpr(!AFirst)
                        issue_a_sub(next_stage * BK, 0);
                }

                if(sub_valid)
                    compute_sub(cur_a, sub, k_off, b_cur, acc);

                if(sub + 1 < KSub)
                {
                    if(DirectHalf && sub == KSub - 2 && next_valid)
                    {
                        // Only A must be ready here. The final direct B read
                        // transfers half as many vectors as a complete tile.
                        constexpr int Loads = ChunksPerN16 * N16Tiles;
                        if(next_stage == tail_stage)
                            asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(Loads / 2) : "memory");
                        else
                            asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(Loads) : "memory");
                    }
                    else if(EarlyBChunks > 0 && sub == KSub - 2 && next_valid)
                        asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(EarlyBChunks * N16Tiles)
                                     : "memory");
                    else
                        wasp_wait_vmcnt0();
                    if constexpr(WavesN > 1)
                        __syncthreads();
                }
            }
            if(has_next)
            {
                if(next_valid)
                    wasp_wait_vmcnt0();
                if constexpr(WavesN > 1)
                    __syncthreads();
                xpose_b(b_nxt, next_valid && !(DirectHalf && next_stage == tail_stage));
            }
        };

        int iter = 0;
        constexpr int Unroll = FixedStages >= 2 ? FixedStages / 2 : 1;
        #pragma unroll Unroll
        for(; iter + 1 < loop_iters; iter += 2)
        {
            run_stage(0, iter);
            run_stage(1, iter + 1);
        }
        if(iter < loop_iters)
            run_stage(0, iter);
    }
    else
    {
        (void)issue_a_sub_vgpr;
        (void)write_a_vgpr_to_lds;
        (void)issue_b_chunk_g;
        dword4_t b_buf[N16Tiles][ChunksPerN16];
        for(int iter = 0; iter < loop_iters; ++iter)
        {
            const int stage_idx = k_part + iter * KParts;
            const bool do_comp  = KParts == 1 || stage_idx < num_stages;
            issue_b_stage(stage_idx, b_buf);
            if(do_comp)
                issue_a_sub(stage_idx * BK, 0);
            wasp_wait_vmcnt0();
            if constexpr(WavesN > 1)
                __syncthreads();
            if constexpr(HalfXpose || AliasA1)
                xpose_b(b_buf, do_comp);
            if(do_comp)
            {
                if constexpr(!(HalfXpose || AliasA1))
                    xpose_b(b_buf);
                #pragma unroll
                for(int sub = 0; sub < KSub; ++sub)
                {
                    const int cur_a      = sub & 1;
                    const int nxt_a      = cur_a ^ 1;
                    const int k_off      = stage_idx * BK + sub * SubK;
                    const bool sub_valid = !AllowPackedTail || k_off < k;
                    if(sub + 1 < KSub)
                    {
                        const int nk_off = k_off + SubK;
                        if(!AllowPackedTail || nk_off < k)
                            issue_a_sub(nk_off, nxt_a);
                    }
                    if(sub_valid)
                        compute_sub(cur_a, sub, k_off, b_buf, acc);
                    if(sub + 1 < KSub)
                    {
                        wasp_wait_vmcnt0();
                        if constexpr(WavesN > 1)
                            __syncthreads();
                    }
                }
            }
            else if constexpr(WavesN > 1)
            {
                #pragma unroll
                for(int sub = 0; sub + 1 < KSub; ++sub)
                    __syncthreads();
            }
        }
    }

    if constexpr(PairStore)
    {
        static_assert(!ColumnStore && TotalLdsBytes >= 2 * WavesN * W4a8WaveSize * (PairRows / 4) * 4);
        pair_scales.template store<C, WavesN>(
            smem, arg, acc[0], k_part, n_wave, mb, first_n + 16 * k_part, lane);
    }
    else if constexpr(ColumnStore)
    {
        column_scales.template store<C, MaskNTail>(arg, acc, mb, first_n, lane, n);
    }
    else if constexpr(ParallelReduce)
    {
        // All N waves in a partition read the same A tile.
        // Drain those reads before switching the LDS allocation to partials.
        __syncthreads();
        constexpr int SlotBytes = StagedRows * BN * sizeof(int32_t);
        static_assert(KParts * SlotBytes <= TotalLdsBytes);
        w4a8_store_kparts_parallel<C, N16Tiles, WavesN, KParts, SlotBytes, OutputRows>(
            smem, arg, scales[blockIdx.z], acc, k_part, n_wave, mb, nb, valid_m, n,
            EarlyScale ? &k_scales : nullptr);
    }
    else
    {
        if(w4a8_reduce_kparts_smem<MIters, N16Tiles, WavesN, KParts>(smem, k_part, n_wave, lane, acc))
            return;

        constexpr bool StreamC = (XposeOpt & 1024) != 0;
        if constexpr(PrefetchM16)
        {
            const bool valid = !MaskRows || output_row < arg.M;
            C* dst = static_cast<C*>(arg.e_ptr) + int64_t(valid ? output_row : 0) * arg.stride_E;
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
            {
                const int col = first_col + nt * 16;
                const auto v  = acc[0][nt];
                int r0 = v[0], r1 = v[1], r2 = v[2], r3 = v[3];
                transpose_mmac_4x4(lane, lane / 16, r0, r1, r2, r3);
                if(!valid || (MaskNTail && col >= n))
                    continue;
                w4a8_store_mmac_packed<C, true, true, StreamC>(
                    dst + col, r0, r1, r2, r3, sa, sb[nt]);
            }
        }
        else
            w4a8_store_mmac_tile<C, MIters, N16Tiles, MaskRows, MaskNTail,
                                 StreamC, ContiguousColumns>(
                arg, scales[blockIdx.z], acc, mb, nb, n_wave, lane, n);
    }
}

} // namespace ck_tile
