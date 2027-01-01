// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/epilogue/w4a8_int8_nt_epilogue.hpp"

namespace ck_tile {

/// Barrier-free double-buffered K-partitioned wide-B kernel for small-M decode:
/// each wave owns its BN = 16 * N16Tiles stripe and an independent K-slice,
/// transposing B in a wave-private LDS slot without intra-loop barriers while
/// keeping A fragments directly in registers.
template <typename C,
          int BM,
          int KParts,
          int N16Tiles,
          int BK,
          bool MaskRows,
          bool AllowPackedTail,
          bool MaskNTail,
          bool ParallelReduce = false,
          int StagesPerWave = 0,
          int OutputRows = 16>
__global__ __launch_bounds__(KParts * W4a8WaveSize) void grouped_w4a8_nt_wave_kparts_kernel(
    const W4a8KernelArgs* args, const W4a8ScaleArgs* scales, int n, int k)
{
    using namespace grouped_int8_nt_wasp_core_detail;
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.M <= 0 || arg.N != n || arg.K != k)
        return;

    constexpr int BN           = 16 * N16Tiles;
    constexpr int MIters       = BM / 16;
    constexpr int K128Steps    = BK / 128;
    constexpr int PackedBK     = BK / 2;
    constexpr int BColsPerLoad = PackedBK / 16;
    constexpr int BRowsPerLoad = 64 / BColsPerLoad;
    constexpr int ChunksPerN16 = K128Steps;
    // Three N16 tiles fit the two-round register budget. Read each packed
    // K128 fragment in MMAC lane order and reserve LDS for reduction only.
    constexpr bool DirectTail = ParallelReduce && AllowPackedTail && StagesPerWave == 2 &&
                                BK == 256 && N16Tiles == 3;

    static_assert(BM == 16 || BM == 32);
    static_assert(BK == 128 || BK == 256 || BK == 512);
    static_assert(!ParallelReduce || (KParts > 1 && BM == 16 && !MaskNTail));
    static_assert(BColsPerLoad * BRowsPerLoad == 64);

    const int mb = int(blockIdx.y) * BM;
    const int nb = int(blockIdx.x) * BN;
    if(mb >= arg.M || nb >= n)
        return;

    const auto a_alignment = reinterpret_cast<uintptr_t>(arg.as_ptr[0]) | uint32_t(arg.stride_As[0]);
    const auto b_alignment = reinterpret_cast<uintptr_t>(arg.bs_ptr[0]) | uint32_t(arg.stride_Bs[0]);
    const auto c_alignment =
        reinterpret_cast<uintptr_t>(arg.e_ptr) | (uint64_t{uint32_t(arg.stride_E)} * 2);
    if((OutputRows < 16 && arg.M > OutputRows) ||
       (a_alignment & 15u) != 0 || (b_alignment & 7u) != 0 || (c_alignment & 7u) != 0 ||
       (!MaskRows && arg.M % BM != 0) || (!MaskNTail && n % BN != 0) ||
       (!AllowPackedTail && k % BK != 0) || (AllowPackedTail && (k % 16 != 0 || (ParallelReduce && k < 32))))
    {
        constexpr int FallbackM = W4a8Mmac::kM;
        constexpr int FallbackN = 2 * W4a8Mmac::kN;
        const int tiles_m       = (min(BM, arg.M - mb) - 1) / FallbackM + 1;
        const int tiles_n       = (min(BN, n - nb) - 1) / FallbackN + 1;
        const int lane          = threadIdx.x & 63;
        const auto& scale       = scales[blockIdx.z];
        for(int t = threadIdx.x / 64; t < tiles_m * tiles_n; t += KParts)
            w4a8_compute_tile<C, 1, 2, false, true>(
                arg, scale, mb + (t / tiles_n) * FallbackM, nb + (t % tiles_n) * FallbackN, lane);
        return;
    }

    // With parallel reduction a wave can start storing partials while another
    // is still transposing. Both phases must use the same private slot pitch.
    constexpr int XposeBytes = ChunksPerN16 * 1024;
    constexpr int TileBytes  = BM * BN * sizeof(int32_t);
    constexpr int SlotBytes  = ParallelReduce && TileBytes > XposeBytes ? TileBytes : XposeBytes;
    constexpr int ReduceBytes = (ParallelReduce ? KParts : KParts - 1) * TileBytes;
    constexpr int TotalLdsBytes =
        KParts * SlotBytes > ReduceBytes ? KParts * SlotBytes : ReduceBytes;
    __shared__ __align__(16) int8_t smem[TotalLdsBytes];

    const int tid    = threadIdx.x;
    const int k_part = KParts == 1 ? 0 : __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane   = tid & 63;

    const int valid_m          = MaskRows ? min(BM, arg.M - mb) : BM;
    const uint32_t a_pitch     = uint32_t(arg.stride_As[0]);
    const auto* a_base         = static_cast<const int8_t*>(arg.as_ptr[0]) + int64_t(mb) * a_pitch;
    const buffer_rsrc_t a_rsrc = wasp_make_buffer_rsrc(a_base, a_pitch, uint32_t(valid_m) * a_pitch, false);

    const uint32_t a_row_local   = lane & 15u;
    const uint32_t a_kgroup_byte = (lane >> 4) * 32u;
    uint32_t a_voff[MIters];
    #pragma unroll
    for(int m = 0; m < MIters; ++m)
    {
        const int row   = m * 16 + int(a_row_local);
        const uint32_t v = uint32_t(row) * a_pitch + a_kgroup_byte;
        a_voff[m]       = (!MaskRows || row < valid_m) ? v : (v | kBufferOutOfBounds);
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
    const buffer_rsrc_t b_rsrc = wasp_make_buffer_rsrc(b_base, b_stride, b_size, !ParallelReduce);

    const uint32_t b_r_local   = uint32_t(lane) / uint32_t(BColsPerLoad);
    const uint32_t b_c_local   = uint32_t(lane) % uint32_t(BColsPerLoad);
    const uint32_t b_kbyte     = b_c_local * 16u;
    const int b_row_base_0     = nb + int(b_r_local);
    const uint32_t b_nt_stride = 16u * b_pitch;
    uint32_t b_voff_0[ChunksPerN16];
    #pragma unroll
    for(int g = 0; g < ChunksPerN16; ++g)
        b_voff_0[g] = uint32_t(b_row_base_0 + g * BRowsPerLoad) * b_pitch + b_kbyte;

    const int num_stages = AllowPackedTail ? ((k - 1) / BK + 1) : (k / BK);
    const int tail_stage = AllowPackedTail ? ((k - 1) / BK) : -1;
    const int tail_bytes = AllowPackedTail ? ((k - tail_stage * BK + 1) / 2) : 0;

    const uint32_t lds_xpose_warp =
        uint32_t(reinterpret_cast<uintptr_t>(smem)) + uint32_t(k_part * SlotBytes);
    constexpr uint32_t SwizzleMask = uint32_t(BColsPerLoad - 1);
    const uint32_t b_xpose_w0 =
        lds_xpose_warp + b_r_local * uint32_t(PackedBK) + (b_c_local ^ (b_r_local & SwizzleMask)) * 16u;
    const uint32_t b_cons_row    = lane & 15u;
    const uint32_t b_cons_sw     = b_cons_row & SwizzleMask;
    const uint32_t b_cons_kgroup = lane >> 4;
    const uint32_t b_xpose_rbase = lds_xpose_warp + b_cons_row * uint32_t(PackedBK);

    const auto issue_b = [&](int stage_idx, dword4_t (&b_dst)[N16Tiles][ChunksPerN16]) {
        const uint32_t b_soff = __builtin_amdgcn_readfirstlane(uint32_t(stage_idx * PackedBK));
        const bool is_tail_b  = AllowPackedTail && tail_bytes > 0 && stage_idx == tail_stage;
        if constexpr(ParallelReduce)
        {
            // If only 8 bytes remain, end the vector at the row boundary. The
            // preceding 8 bytes are in this row even for a one-fragment stage.
            // In an unrolled final round some waves have no remaining K slice.
            const bool valid = (!AllowPackedTail || stage_idx < num_stages) &&
                               (!is_tail_b || int(b_kbyte) < tail_bytes);
            const bool half8 = is_tail_b && int(b_kbyte) + 8 == tail_bytes;
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const uint32_t vo = valid ? b_voff_0[g] + uint32_t(nt) * b_nt_stride +
                                                    b_soff - (half8 ? 8u : 0u)
                                              : kBufferOutOfBounds;
                    if constexpr(AllowPackedTail)
                        asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen"
                                     : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc) : "memory");
                    else
                        asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen slc"
                                     : "=&v"(b_dst[nt][g]) : "v"(vo), "s"(b_rsrc) : "memory");
                }
        }
        else if(is_tail_b)
        {
            const int kb       = int(b_kbyte);
            const bool full16  = (kb + 16 <= tail_bytes);
            const bool half8   = !full16 && (kb + 8 <= tail_bytes);
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const int row    = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                    const uint32_t vo = (full16 && (!MaskNTail || row < n))
                                            ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                            : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(b_dst[nt][g])
                                 : "v"(vo), "s"(b_rsrc), "s"(b_soff)
                                 : "memory");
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
                                         : "v"(vo), "s"(b_rsrc), "s"(b_soff)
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
        }
        else
        {
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    const int row    = b_row_base_0 + nt * 16 + g * BRowsPerLoad;
                    const uint32_t vo = (!MaskNTail || row < n)
                                            ? (b_voff_0[g] + uint32_t(nt) * b_nt_stride)
                                            : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(b_dst[nt][g])
                                 : "v"(vo), "s"(b_rsrc), "s"(b_soff)
                                 : "memory");
                }
        }
    };

    const auto issue_a = [&](int stage_idx, dword4_t (&a_dst)[MIters][K128Steps][2]) {
        #pragma unroll
        for(int ks = 0; ks < K128Steps; ++ks)
        {
            const int k_base = stage_idx * BK + ks * 128;
            #pragma unroll
            for(int h = 0; h < 2; ++h)
            {
                const int k_h         = k_base + h * 16;
                const bool oob        = AllowPackedTail && (k_h + int(a_kgroup_byte) >= k);
                const uint32_t a_soff = __builtin_amdgcn_readfirstlane(uint32_t(k_h));
                #pragma unroll
                for(int m = 0; m < MIters; ++m)
                {
                    const uint32_t vo = !oob ? a_voff[m] : kBufferOutOfBounds;
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
                                 : "=&v"(a_dst[m][ks][h])
                                 : "v"(vo), "s"(a_rsrc), "s"(a_soff)
                                 : "memory");
                }
            }
        }
    };

    const auto issue_stage = [&](int stage_idx,
                                 dword4_t (&b_dst)[N16Tiles][ChunksPerN16],
                                 dword4_t (&a_dst)[MIters][K128Steps][2]) {
        issue_b(stage_idx, b_dst);
        issue_a(stage_idx, a_dst);
    };

    const auto xpose_b = [&](dword4_t (&b_arr)[N16Tiles][ChunksPerN16]) {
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
                                (b_c_local ^ (row_w & SwizzleMask)) * 16u);
                asm volatile("ds_write_b128 %0, %1\n" ::"v"(waddr), "v"(b_arr[nt][g]) : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
            #pragma unroll
            for(int ks = 0; ks < K128Steps; ++ks)
            {
                const uint32_t c_r   = uint32_t(ks * 4) + b_cons_kgroup;
                const uint32_t raddr = b_xpose_rbase + (c_r ^ b_cons_sw) * 16u;
                asm volatile("ds_read_b128 %0, %1\n" : "=&v"(b_arr[nt][ks]) : "v"(raddr) : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        }
    };

    const auto compute_stage = [&](int stage_idx,
                                   const dword4_t (&b_ready)[N16Tiles][ChunksPerN16],
                                   const dword4_t (&a_ready)[MIters][K128Steps][2],
                                   frag_c_t (&acc)[MIters][N16Tiles]) {
        #pragma unroll
        for(int ks = 0; ks < K128Steps; ++ks)
        {
            if(AllowPackedTail && (stage_idx * BK + ks * 128 >= k))
                continue;
            #pragma unroll
            for(int h = 0; h < 2; ++h)
            {
                #pragma unroll
                for(int kw = 0; kw < 2; ++kw)
                {
                    const int d_idx = h * 2 + kw;
                    frag_a_t b_frag[N16Tiles];
                    #pragma unroll
                    for(int nt = 0; nt < N16Tiles; ++nt)
                        b_frag[nt] = w4a8_unpack_b_frag<ParallelReduce>(uint32_t(b_ready[nt][ks][d_idx]));
                    #pragma unroll
                    for(int m = 0; m < MIters; ++m)
                    {
                        const frag_a_t af{int32_t(a_ready[m][ks][h][kw * 2]),
                                          int32_t(a_ready[m][ks][h][kw * 2 + 1])};
                        if constexpr(ParallelReduce)
                        {
                            // Match the low/high nibble order once per A fragment.
                            // B as the first operand gives contiguous output columns.
                            const frag_a_t ordered{
                                int32_t(__builtin_amdgcn_perm(af[1], af[0], 0x06040200u)),
                                int32_t(__builtin_amdgcn_perm(af[1], af[0], 0x07050301u))};
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[m][nt] = mmac_i8(b_frag[nt], ordered, acc[m][nt]);
                        }
                        else
                        {
                            #pragma unroll
                            for(int nt = 0; nt < N16Tiles; ++nt)
                                acc[m][nt] = mmac_i8(af, b_frag[nt], acc[m][nt]);
                        }
                    }
                }
            }
        }
    };

    const auto fix_tail = [&](int st, dword4_t (&bc)[N16Tiles][ChunksPerN16]) {
        if(ParallelReduce && AllowPackedTail && st == tail_stage &&
           (DirectTail || int(b_kbyte) + 8 == tail_bytes))
        {
            // Only the low half contributes. The matching high A half is zero.
            #pragma unroll
            for(int nt = 0; nt < N16Tiles; ++nt)
                #pragma unroll
                for(int g = 0; g < ChunksPerN16; ++g)
                {
                    if(DirectTail && (lane / 16) * 16 + g * 64 + 8 != tail_bytes)
                        continue;
                    bc[nt][g][0] = bc[nt][g][2];
                    bc[nt][g][1] = bc[nt][g][3];
                }
        }
    };

    // Compact reductions write only the live half of each M16 accumulator.
    // Fetch the per-row and per-column scales before issuing the first K loads.
    constexpr bool PrefetchScales = OutputRows < 16 || DirectTail;
    static_assert(OutputRows == 16 || (OutputRows == 8 && MaskRows && ParallelReduce));
    W4a8KPartScales<N16Tiles, 1, KParts, OutputRows> output_scales;
    if constexpr(PrefetchScales)
        output_scales.load(scales[blockIdx.z], mb, nb, valid_m, n);

    frag_c_t acc[MIters][N16Tiles]{};
    if constexpr(StagesPerWave > 0)
    {
        static_assert(ParallelReduce);
        static_assert(!AllowPackedTail || StagesPerWave == 2);
        constexpr int Loads = MIters * K128Steps * 2 + N16Tiles * ChunksPerN16;
        static_assert(Loads <= 63);
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_buf[2][MIters][K128Steps][2];
        // Issue both B slots before A. The first round is complete, so
        // only the second slot can need the final 8-byte adjustment.
        if constexpr((KParts == 4 || AllowPackedTail) && StagesPerWave == 2)
        {
            constexpr int ALoads = MIters * K128Steps * 2;
            static_assert(Loads + ALoads <= 63);
            if constexpr(DirectTail)
            {
                // Keep both K slices of each N16 stripe adjacent in the
                // memory queue. The last slice can be absent or end in K16.
                #pragma unroll
                for(int nt = 0; nt < N16Tiles; ++nt)
                    #pragma unroll
                    for(int slot = 0; slot < 2; ++slot)
                        #pragma unroll
                        for(int g = 0; g < ChunksPerN16; ++g)
                        {
                            const int stage = k_part + slot * KParts;
                            const int off = stage * PackedBK + (lane / 16) * 16 + g * 64;
                            const uint32_t row = uint32_t(nb + nt * 16 + lane % 16);
                            const bool half = off + 8 == k / 2;
                            const uint32_t vo = off < k / 2
                                                    ? row * b_pitch + off - (half ? 8u : 0u)
                                                    : kBufferOutOfBounds;
                            asm volatile("buffer_load_dwordx4 %0, %1, %2, 0 offen"
                                         : "=&v"(b_buf[slot][nt][g])
                                         : "v"(vo), "s"(b_rsrc) : "memory");
                        }
            }
            else
            {
                issue_b(k_part, b_buf[0]);
                issue_b(k_part + KParts, b_buf[1]);
            }
            issue_a(k_part, a_buf[0]);
            issue_a(k_part + KParts, a_buf[1]);

            asm volatile("s_waitcnt vmcnt(%0)" :: "n"(Loads + ALoads) : "memory");
            if constexpr(!DirectTail)
                xpose_b(b_buf[0]);
            asm volatile("s_waitcnt vmcnt(%0)" :: "n"(ALoads) : "memory");
            compute_stage(k_part, b_buf[0], a_buf[0], acc);
            fix_tail(k_part + KParts, b_buf[1]);
            if constexpr(!DirectTail)
                xpose_b(b_buf[1]);
            wasp_wait_vmcnt0();
            compute_stage(k_part + KParts, b_buf[1], a_buf[1], acc);
        }
        else
        {
            issue_stage(k_part, b_buf[0], a_buf[0]);
            #pragma unroll
            for(int it = 0; it < StagesPerWave; ++it)
            {
                const int st   = k_part + KParts * it;
                const int slot = it % 2;
                if(it + 1 < StagesPerWave)
                {
                    issue_stage(st + KParts, b_buf[1 - slot], a_buf[1 - slot]);
                    // Only the next slot's vector loads may still be outstanding.
                    asm volatile("s_waitcnt vmcnt(%0)" :: "n"(Loads) : "memory");
                }
                else
                    wasp_wait_vmcnt0();
                xpose_b(b_buf[slot]);
                compute_stage(st, b_buf[slot], a_buf[slot], acc);
            }
        }
    }
    else if(k_part < num_stages)
    {
        dword4_t b_buf[2][N16Tiles][ChunksPerN16];
        dword4_t a_buf[2][MIters][K128Steps][2];
        issue_stage(k_part, b_buf[0], a_buf[0]);
        const auto run_slot = [&](int slot, int st) {
            auto& bc      = (slot == 0) ? b_buf[0] : b_buf[1];
            auto& bn      = (slot == 0) ? b_buf[1] : b_buf[0];
            auto& ac      = (slot == 0) ? a_buf[0] : a_buf[1];
            auto& an      = (slot == 0) ? a_buf[1] : a_buf[0];
            const int nxt = st + KParts;
            wasp_wait_vmcnt0();
            if(nxt < num_stages)
                issue_stage(nxt, bn, an);
            fix_tail(st, bc);
            xpose_b(bc);
            compute_stage(st, bc, ac, acc);
        };
        int st = k_part;
        for(; st + KParts < num_stages; st += 2 * KParts)
        {
            run_slot(0, st);
            run_slot(1, st + KParts);
        }
        if(st < num_stages)
            run_slot(0, st);
    }

    if constexpr(ParallelReduce)
    {
        w4a8_store_kparts_parallel<C, N16Tiles, 1, KParts, SlotBytes, OutputRows>(
            smem, arg, scales[blockIdx.z], acc, k_part, 0, mb, nb, valid_m, n,
            PrefetchScales ? &output_scales : nullptr);
    }
    else
    {
        if(w4a8_reduce_kparts_smem<MIters, N16Tiles, 1, KParts>(smem, k_part, 0, lane, acc))
            return;
        w4a8_store_mmac_tile<C, MIters, N16Tiles, MaskRows, MaskNTail>(
            arg, scales[blockIdx.z], acc, mb, nb, 0, lane, n);
    }
}

} // namespace ck_tile
