// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Unified 128x128x16 Direct-to-LDS V7 Decode pipelines for BF16 NN:
// - Bf16NNScheduleV7M128N128K16Miwt8x2 (5007): 128x128x16, 4x1 waves, 32KB LDS, 2 CTAs/CU
// - Bf16NNScheduleV7Square128Pgr4      (5018): 128x128x16, 2x2 waves PGR4, 32KB LDS, 2 CTAs/CU
#pragma once
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_gemm_pipeline_bf16_nn_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_gemm_pipeline_v7_small_m.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
namespace ck_tile {

namespace v7sq {
template <typename G, uint32_t Offset>
CK_TILE_DEVICE void read_a(uint32_t base, v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
{
    v7u::ds_read_b64_x4<Offset>(base, out[0], out[1], out[2], out[3]);
}
} // namespace v7sq

struct V7Miwt8x2Geometry
{
    static constexpr index_t kBlockM           = 128;
    static constexpr index_t kBlockN           = 128;
    static constexpr index_t kStageK           = 16;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kThreads          = 256;
    static constexpr index_t kWaveTileM        = 32;
    static constexpr index_t kWaveTileN        = 128;
    static constexpr index_t kMTilesPerWave    = 2;
    static constexpr index_t kNTilesPerWave    = 8;
    static constexpr index_t kMmacPerStage     = kMTilesPerWave * kNTilesPerWave; // 16
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave / 2; // 6
    static constexpr index_t kLoadsPerStage    = 2;
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 2;
    static constexpr index_t kPhaseCycle       = 4;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kLdsBytesA        = 4096;
    static constexpr index_t kLdsBytesB        = 4096;
    static constexpr index_t kLdsBytesPerStage = 8192;
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

template <typename Problem, index_t TileN, bool kSlcB = false, int FixedStages = 0>
struct Bf16NNScheduleV7M128N128K16Miwt8x2 : Bf16NNMatrixPipelineTraits<Problem, V7Miwt8x2Geometry, V7SmallMAccTile<V7Miwt8x2Geometry>>
{
    using G = V7Miwt8x2Geometry;
    static_assert(TileN == 128);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t a_pair, b_pair;
        uint32_t a_rd;
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
        }
        v7u::set_prio<1>();
    }

    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
        const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        if constexpr(kSlcB)
            v7u::buffer_load_dwordx4_idxen_lds_t(s.b_rsrc, s.b_pair, so_b, m0_b);
        else
            v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
    }

    template <int kPos,
              bool kSteady      = true,
              int kBankCur      = kPos % G::kOpRing,
              int kBankNext     = (kPos + 1) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 1) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        if constexpr(kSteady)
        {
            v7u::ds_read_m32x16_x8<kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7sm::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
            v7u::wait_all_warp_arrived();
        }
        else
        {
            const bool do_read = (kt + 1) < s.n_stages;
            if(do_read)
            {
                v7u::ds_read_m32x16_x8<kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7sm::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            if(do_read)
                v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            else
                v7u::wait_lds_data_arrived<false>(0);
            if(kt + G::kPrefetchDist < s.n_stages)
                issue_loads(s, kt + G::kPrefetchDist, kLoadSlot);
            mmac_tile(acc, a_bank, b_bank, kBankCur);
            if(kt + G::kPrefetchDist < s.n_stages)
            {
                v7u::wait_all_buffer_data_arrived<false>(2 * G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 3 < s.n_stages)
            {
                v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
                v7u::wait_all_warp_arrived();
            }
            else if(kt + 2 < s.n_stages)
            {
                v7u::wait_all_buffer_data_arrived<false>(0);
                v7u::wait_all_warp_arrived();
            }
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, index_t TileN, bool kSlcB, int FixedStages>
CK_TILE_DEVICE void Bf16NNScheduleV7M128N128K16Miwt8x2<Problem, TileN, kSlcB, FixedStages>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;

    const index_t tid       = threadIdx.x;
    const int wid           = (int)(tid >> 6);
    const int lane          = (int)(tid & (G::kWaveSize - 1));
    const int wave_m_start  = wid * (int)G::kWaveTileM;
    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i)
        acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;
    S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
    S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

    // A = [M, K], K-contiguous (no slc)
    {
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_row_global   = m_block_start + wid * 32 + (lane >> 1);
        const uint32_t a_kh      = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
        const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        const uint32_t a_index =
            (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                ? (uint32_t)a_row_global
                : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu  = (uint32_t)(lane >> 4);
        const uint32_t a_t   = (a_rho >> 2) & 1;
        const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
        S.a_rd               = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
    }

    // B = [K, N], N-contiguous
    {
        const uint32_t b_k    = (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t octet  = (uint32_t)(lane & 15) ^ (4u * (b_k & 1u));
        const uint32_t col    = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride       = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t index  = octet < (uint32_t)(G::kBlockN / 8) ? (uint32_t)b_k : 0xffffffffu;
        const uint32_t offset = (uint32_t)b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair              = (uint64_t)index | ((uint64_t)offset << 32);
        S.b_rsrc              = make_buffer_rsrc(
            p.b_ptr, stride, (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(4 * r + (lane & 3));
        S.b_rb[r]            = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

    if constexpr(FixedStages > 0)
    {
        static_assert(FixedStages >= 8 && (FixedStages % 4 == 0));
        issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        v7u::ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
        v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);

        int kt = 0;
#pragma unroll 1
        for(; kt + 7 < FixedStages; kt += (int)G::kPhaseCycle)
        {
            stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        }
        stage_step<0, false>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1, false>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2, false>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3, false>(S, acc, a_bank, b_bank, kt + 3);
        return;
    }

    if(S.n_stages >= 4)
    {
        issue_loads(S, 0, 0 * G::kLdsBytesPerStage);
        issue_loads(S, 1, 1 * G::kLdsBytesPerStage);
        issue_loads(S, 2, 2 * G::kLdsBytesPerStage);
        issue_loads(S, 3, 3 * G::kLdsBytesPerStage);
        wait_all_buffer_data_arrived<true>(2 * G::kLoadsPerStage);
        wait_all_warp_arrived();
        v7u::ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
        v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);
    }
    else
    {
        for(int kt = 0; kt < S.n_stages; ++kt)
        {
            const uint32_t slot = (uint32_t)((kt % G::kNumStages) * G::kLdsBytesPerStage);
            issue_loads(S, kt, slot);
            wait_all_buffer_data_arrived<true>(0);
            wait_all_warp_arrived();
            if(kt == 0)
            {
                v7u::ds_read_m32x16_x8<0>(S.b_rb, b_bank[0]);
                v7sm::read_a<G, 0>(S.a_rd, a_bank[0]);
            }
            else if(kt == 1)
            {
                v7u::ds_read_m32x16_x8<1 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
                v7sm::read_a<G, 1 * G::kLdsBytesPerStage>(S.a_rd, a_bank[0]);
            }
            else
            {
                v7u::ds_read_m32x16_x8<2 * G::kLdsBytesPerStage>(S.b_rb, b_bank[0]);
                v7sm::read_a<G, 2 * G::kLdsBytesPerStage>(S.a_rd, a_bank[0]);
            }
            wait_lds_data_arrived<false>(0);
            mmac_tile(acc, a_bank, b_bank, 0);
            wait_all_warp_arrived();
        }
        return;
    }

    int kt = 0;
#pragma unroll 1
    for(bool go = (kt + 7 < S.n_stages); go;)
    {
        stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        kt += (int)G::kPhaseCycle;
        go = (kt + 7 < S.n_stages);
    }
    if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<3, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<0, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, false>(S, acc, a_bank, b_bank, kt); ++kt; }
}

struct V7Square128Pgr4Geometry
{
    static constexpr index_t kBlockM           = 128;
    static constexpr index_t kBlockN           = 128;
    static constexpr index_t kStageK           = 16;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 4;
    static constexpr index_t kThreads          = 256;
    static constexpr index_t kWaveTileM        = 64;
    static constexpr index_t kWaveTileN        = 64;
    static constexpr index_t kMTilesPerWave    = 4;
    static constexpr index_t kNTilesPerWave    = 4;
    static constexpr index_t kMmacPerStage     = 16;
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave / 2; // 6
    static constexpr index_t kLoadsPerStage    = 2;
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 3;
    static constexpr index_t kPhaseCycle       = 12;
    static constexpr index_t kWaveGroup        = 2;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kLdsBytesA        = 4096;
    static constexpr index_t kLdsBytesB        = 4096;
    static constexpr index_t kLdsBytesPerStage = 8192;
    static constexpr index_t kLdsBytes         = kNumStages * kLdsBytesPerStage;
};

template <typename Problem, index_t TileN>
struct Bf16NNScheduleV7Square128Pgr4 : Bf16NNMatrixPipelineTraits<Problem, V7Square128Pgr4Geometry, V7SmallMAccTile<V7Square128Pgr4Geometry>>
{
    using G = V7Square128Pgr4Geometry;
    static_assert(TileN == 128);
    using AccTile = V7SmallMAccTile<G>;
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t b_pair;
        uint64_t a_pair;
        uint32_t a_rd;
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
        int wid;
    };

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
        }
        v7u::set_prio<1>();
    }

    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
        const uint32_t so_b =
            __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
        const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
        const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, so_b, m0_b);
    }

    template <int kPos,
              bool kBarrier = true,
              bool kSteady  = true,
              int kBankCur  = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        const int kStage = (kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0;
        if constexpr(kSteady)
        {
            v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            issue_loads(s, kStage, kLoadSlot);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
        }
        else
        {
            const bool do_read = (kt + 2) < s.n_stages;
            if(do_read)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            issue_loads(s, kStage, kLoadSlot);
            if(do_read)
                v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            else
                v7u::wait_lds_data_arrived<false>(0);
        }
        mmac_tile(acc, a_bank, b_bank, kBankCur);
        v7u::wait_all_buffer_data_arrived<false>(G::kLoadsPerStage);
        if constexpr(kBarrier)
            v7u::wait_all_warp_arrived();
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem);
};

template <typename Problem, index_t TileN>
CK_TILE_DEVICE void Bf16NNScheduleV7Square128Pgr4<Problem, TileN>::run_tile(
    const V7UniformTileParams& p, AccTile& acc, void* smem)
{
    using namespace v7u_detail;
    (void)smem;

    const index_t tid       = threadIdx.x;
    const int wid           = (int)(tid >> 6);
    const int lane          = (int)(tid & (G::kWaveSize - 1));
    const int wave_m        = wid >> 1;
    const int wave_n        = wid & 1;
    const int wave_m_start  = wave_m * (int)G::kWaveTileM;
    const int m_block_start = p.m_start;
    const int n_block_start = p.n_start;

#pragma unroll
    for(index_t i = 0; i < G::kMmacPerStage; ++i)
        acc.v[i] = vec4_fp32{0, 0, 0, 0};

    Addr S;
    S.wid            = wid;
    S.n_stages       = (int)(p.k / G::kStageK);
    S.b_stride_bytes = (int)p.b_stride * 2;
    S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
    S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

    // A = [M, K], K-contiguous (no slc)
    {
        const int a_stride_bytes = (int)p.a_stride * 2;
        const int a_row_global   = m_block_start + wid * 32 + (lane >> 1);
        const uint32_t a_kh      = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
        const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
        const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
        const uint32_t a_index =
            (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                ? (uint32_t)a_row_global
                : 0xffffffffu;
        S.a_pair = (uint64_t)a_index |
                   ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
        const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
        S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

        const uint32_t a_rho = (uint32_t)(lane & 15);
        const uint32_t a_uu  = (uint32_t)(lane >> 4);
        const uint32_t a_t   = (a_rho >> 2) & 1;
        const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
        S.a_rd               = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
    }

    // B = [K, N], N-contiguous
    {
        const uint32_t b_k    = (uint32_t)(wid * 4 + (lane >> 4));
        const uint32_t octet  = (uint32_t)(lane & 15) ^ (4u * (b_k & 1u));
        const uint32_t col    = (uint32_t)n_block_start + 8u * octet;
        const uint32_t stride       = v7u::fast_srd_stride((uint32_t)S.b_stride_bytes);
        const uint32_t index  = octet < (uint32_t)(G::kBlockN / 8) ? (uint32_t)b_k : 0xffffffffu;
        const uint32_t offset = (uint32_t)b_k * ((uint32_t)S.b_stride_bytes - stride) + col * 2u;
        S.b_pair              = (uint64_t)index | ((uint64_t)offset << 32);
        S.b_rsrc              = make_buffer_rsrc(
            p.b_ptr, stride, (uint32_t)((int64_t)p.k * S.b_stride_bytes), false);
    }
    const uint32_t rk = (uint32_t)(lane >> 2);
    const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
    for(int r = 0; r < G::kNTilesPerWave / 2; ++r)
    {
        const uint32_t octet = (uint32_t)(G::kWaveTileN / 8 * wave_n + 4 * r + (lane & 3));
        S.b_rb[r]            = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (octet ^ ph);
    }

    AOpBank a_bank;
    BOpBank b_bank;

#pragma unroll
    for(index_t st = 0; st < G::kNumStages; ++st)
    {
        const int kStage    = (st < S.n_stages) ? (int)st : 0;
        const uint32_t slot = (uint32_t)(st * G::kLdsBytesPerStage);
        issue_loads(S, kStage, slot);
    }

    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage * (G::kNumStages - 2));
    wait_all_warp_arrived();
    v7sq::read_a<G, 0>(S.a_rd, a_bank[0]);
    v7sm::read_b<G, 0>(S.b_rb, b_bank[0]);
    wait_all_buffer_data_arrived<true>(G::kLoadsPerStage);
    if(S.n_stages > 1)
    {
        v7sq::read_a<G, G::kLdsBytesPerStage>(S.a_rd, a_bank[1]);
        v7sm::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
        wait_lds_data_arrived<false>(G::kReadsPerStage);
    }
    else
    {
        wait_lds_data_arrived<false>(0);
    }
    wait_all_warp_arrived();

    int kt = 0;
#pragma unroll 1
    for(bool go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages); go;)
    {
        stage_step<0>(S, acc, a_bank, b_bank, kt + 0);
        stage_step<1>(S, acc, a_bank, b_bank, kt + 1);
        stage_step<2>(S, acc, a_bank, b_bank, kt + 2);
        stage_step<3>(S, acc, a_bank, b_bank, kt + 3);
        stage_step<4>(S, acc, a_bank, b_bank, kt + 4);
        stage_step<5>(S, acc, a_bank, b_bank, kt + 5);
        stage_step<6>(S, acc, a_bank, b_bank, kt + 6);
        stage_step<7>(S, acc, a_bank, b_bank, kt + 7);
        stage_step<8>(S, acc, a_bank, b_bank, kt + 8);
        stage_step<9>(S, acc, a_bank, b_bank, kt + 9);
        stage_step<10>(S, acc, a_bank, b_bank, kt + 10);
        stage_step<11, false>(S, acc, a_bank, b_bank, kt + 11);
        kt += (int)G::kPhaseCycle;
        go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages);
        wait_all_warp_arrived();
    }
    if(kt < S.n_stages) { stage_step<0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<1, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<2, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<3, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<4, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<5, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<6, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<7, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<8, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<9, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<10, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<11, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    if(kt < S.n_stages) { stage_step<0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
}

template <index_t BM, index_t BN, int ResidentRows = 0>
struct V7RectK16W8Geometry
{
    static_assert((BM == 128 && BN == 256) || (BM == 256 && BN == 128));
    static constexpr index_t kBlockM           = BM;
    static constexpr index_t kBlockN           = BN;
    static constexpr index_t kStageK           = 16;
    static constexpr index_t kWaveSize         = 64;
    static constexpr index_t kWaves            = 8;
    static constexpr index_t kThreads          = 512;
    static constexpr index_t kWaveTileM        = 64;
    static constexpr index_t kWaveTileN        = 64;
    static constexpr index_t kMTilesPerWave    = 4;
    static constexpr index_t kNTilesPerWave    = 4;
    static constexpr index_t kMmacPerStage     = 16;
    static constexpr index_t kReadsPerStage    = kMTilesPerWave + kNTilesPerWave / 2; // 6
    static constexpr index_t kNumStages        = 4;
    static constexpr index_t kOpRing           = 3;
    static constexpr index_t kPhaseCycle       = 12;
    static constexpr index_t kPrefetchDist     = 4;
    static constexpr index_t kResidentK        = 7168;
    static constexpr index_t kResidentRowBytes = kResidentK * 2;
    static constexpr index_t kLdsBytesA        = ResidentRows == 0 ? BM * kStageK * 2 : 0;
    static constexpr index_t kLdsBytesB        = kStageK * BN * 2;
    static constexpr index_t kLdsBytesPerStage = kLdsBytesA + kLdsBytesB;
    static constexpr index_t kResidentBase     = kNumStages * kLdsBytesPerStage;
    static constexpr index_t kZeroBase         = kResidentBase + ResidentRows * kResidentRowBytes;
    static constexpr index_t kLdsBytes         = kZeroBase + (ResidentRows == 0 ? 0 : kStageK * 2);
    static_assert(kLdsBytes <= 65536);
};

using V7M128N256K16W8Geometry = V7RectK16W8Geometry<128, 256>;
using V7M256N128K16W8Geometry = V7RectK16W8Geometry<256, 128>;

template <bool M256_N128, int ResidentRows>
using V7RectK16Geometry = std::conditional_t<M256_N128,
                                             V7M256N128K16W8Geometry,
                                             V7RectK16W8Geometry<128, 256, ResidentRows>>;

template <typename Problem, bool M256_N128 = false, bool kSlcB = false, int FixedStages = 0,
          bool kMLe32 = false, int ResidentRows = 0>
struct Bf16NNScheduleV7RectK16W8 : Bf16NNMatrixPipelineTraits<
    Problem, V7RectK16Geometry<M256_N128, ResidentRows>,
    V7SmallMAccTile<V7RectK16Geometry<M256_N128, ResidentRows>>>
{
    using G = V7RectK16Geometry<M256_N128, ResidentRows>;
    using AccTile = V7SmallMAccTile<G>;
    static constexpr index_t kOperandReads =
        ResidentRows > 0 ? 1 + G::kNTilesPerWave / 2 : G::kReadsPerStage;
    static_assert(ResidentRows == 0 || (!M256_N128 && ResidentRows <= 2 &&
                  FixedStages * G::kStageK == G::kResidentK));
    static constexpr V7UniformKind kKind      = V7UniformKind::NN;

    static constexpr V7UniformKind kind       = kKind;

    using ADataType = remove_cvref_t<typename Problem::ADataType>;
    using BDataType = remove_cvref_t<typename Problem::BDataType>;
    using ALayout   = remove_cvref_t<typename Problem::ALayout>;
    using BLayout   = remove_cvref_t<typename Problem::BLayout>;
    using CLayout   = remove_cvref_t<typename Problem::CLayout>;

    using AOpBank = v7u::vec4_bf16[G::kOpRing][G::kMTilesPerWave];
    using BOpBank = v7u::vec4_bf16[G::kOpRing][G::kNTilesPerWave];

    struct Addr
    {
        v7u::buffer_rsrc_t a_rsrc, b_rsrc;
        uint64_t a_pair;
        uint32_t b_vaddr;
        uint32_t a_rd;
        uint32_t a_stage_mask;
        uint32_t b_rb[G::kNTilesPerWave / 2];
        uint32_t m0_a_base, m0_b_base;
        int b_stride_bytes;
        int n_stages;
    };

    CK_TILE_DEVICE static void preload_a(const V7UniformTileParams& p, int tid)
    {
        constexpr uint32_t kLaneBytes = 16;
        constexpr uint32_t kWaveBytes = G::kWaveSize * kLaneBytes;
        constexpr uint32_t kStripesPerRow = G::kResidentRowBytes / kWaveBytes;
        static_assert(G::kResidentRowBytes % kWaveBytes == 0);
        const uint32_t wave = static_cast<uint32_t>(tid) / G::kWaveSize;
        const uint32_t lane_bytes = (static_cast<uint32_t>(tid) % G::kWaveSize) * kLaneBytes;
        const uint32_t row_pitch = static_cast<uint32_t>(p.a_stride) * 2;
        const auto rsrc = v7u::make_buffer_rsrc(
            p.a_ptr, row_pitch, (static_cast<uint32_t>(p.m) - 1) * row_pitch + G::kResidentRowBytes,
            false);

        if(tid < G::kStageK / 4)
        {
            const uint32_t addr = G::kZeroBase + static_cast<uint32_t>(tid) * 8;
            const v7u::vec4_bf16 zeros{0, 0, 0, 0};
            asm volatile("ds_write_b64 %0, %1" :: "v"(addr), "v"(zeros) : "memory");
        }
        for(uint32_t stripe = wave; stripe < ResidentRows * kStripesPerRow; stripe += G::kWaves)
        {
            const uint32_t row = static_cast<uint32_t>(p.m_start) + stripe / kStripesPerRow;
            const uint32_t offset = row * row_pitch + (stripe % kStripesPerRow) * kWaveBytes;
            v7u::buffer_load_dwordx4_offen_lds(
                rsrc, lane_bytes, __builtin_amdgcn_readfirstlane(offset),
                __builtin_amdgcn_readfirstlane(G::kResidentBase + stripe * kWaveBytes));
        }
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<true>(0);
    }

    template <uint32_t Offset>
    CK_TILE_DEVICE static void read_a(const Addr& s,
                                     int kStage,
                                     v7u::vec4_bf16 (&out)[G::kMTilesPerWave])
    {
        if constexpr(ResidentRows > 0)
        {
            const uint32_t addr = s.a_rd + (static_cast<uint32_t>(kStage * G::kStageK * 2) &
                                             s.a_stage_mask);
            asm volatile("ds_read_b64 %0, %1" : "=&v"(out[0]) : "v"(addr) : "memory");
            const v7u::vec4_bf16 zeros{0, 0, 0, 0};
            out[1] = zeros;
            out[2] = zeros;
            out[3] = zeros;
        }
        else
            v7sq::read_a<G, Offset>(s.a_rd, out);
    }

    CK_TILE_DEVICE static void load_b_lds(const v7u::buffer_rsrc_t& rsrc,
                                          uint32_t vaddr,
                                          uint32_t soffset,
                                          uint32_t m0)
    {
        if constexpr(kSlcB)
        {
            asm volatile("s_mov_b32 m0, %[m0]\n\t"
                         "buffer_load_dwordx4 %[v], %[rsrc], %[so] offen slc lds\n"
                         :
                         : [v] "v"(vaddr), [rsrc] "s"(rsrc), [so] "s"(soffset), [m0] "s"(m0)
                         : "memory");
        }
        else
        {
            v7u::buffer_load_dwordx4_offen_lds(rsrc, vaddr, soffset, m0);
        }
    }

    CK_TILE_DEVICE static void mmac_tile(AccTile& acc,
                                         const AOpBank& a_bank,
                                         const BOpBank& b_bank,
                                         int bank)
    {
        acc.v[0] = v7u::mmac_bf16(a_bank[bank][0], b_bank[bank][0], acc.v[0]);
        v7u::set_prio<3>();
#pragma unroll
        for(index_t i = 1; i < G::kMmacPerStage; ++i)
        {
            const index_t m = i / G::kNTilesPerWave;
            const index_t n = i % G::kNTilesPerWave;
            acc.v[i]       = v7u::mmac_bf16(a_bank[bank][m], b_bank[bank][n], acc.v[i]);
        }
        v7u::set_prio<1>();
    }

    template <bool kLoadA, bool kLoadB>
    CK_TILE_DEVICE static void issue_loads(const Addr& s, int kStage, uint32_t slot)
    {
        if constexpr(kLoadA)
        {
            const uint32_t so_a = __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * 2u));
            const uint32_t m0_a = __builtin_amdgcn_readfirstlane(s.m0_a_base + slot);
            v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, so_a, m0_a);
        }
        if constexpr(kLoadB)
        {
            const uint32_t so_b =
                __builtin_amdgcn_readfirstlane((uint32_t)(kStage * G::kStageK * s.b_stride_bytes));
            const uint32_t m0_b = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
            load_b_lds(s.b_rsrc, s.b_vaddr, so_b, m0_b);
        }
    }

    template <bool kLoadA,
              bool kLoadB,
              int kPos,
              bool kBarrier      = true,
              bool kSteady       = true,
              int kBankCur       = kPos % G::kOpRing,
              uint32_t kBankNext = (kPos + 2) % G::kOpRing,
              uint32_t kReadSlot = (uint32_t)(((kPos + 2) % G::kNumStages) * G::kLdsBytesPerStage),
              uint32_t kLoadSlot = (uint32_t)((kPos % G::kNumStages) * G::kLdsBytesPerStage)>
    CK_TILE_DEVICE static void
    stage_step(Addr& s, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank, int kt)
    {
        constexpr int kLoads = (kLoadA ? 1 : 0) + (kLoadB ? 1 : 0);
        if constexpr(FixedStages >= 16)
        {
            if constexpr(kSteady)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                read_a<kReadSlot>(s, kt + 2, a_bank[kBankNext]);
                issue_loads<kLoadA, kLoadB>(s, kt + G::kPrefetchDist, kLoadSlot);
                v7u::wait_lds_data_arrived<false>(kOperandReads);
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                v7u::wait_all_buffer_data_arrived<false>(kLoads);
                if constexpr(kBarrier)
                    v7u::wait_all_warp_arrived();
            }
            else
            {
                const bool do_read = (kt + 2) < FixedStages;
                if(do_read)
                {
                    v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                    read_a<kReadSlot>(s, kt + 2, a_bank[kBankNext]);
                    v7u::wait_lds_data_arrived<false>(kOperandReads);
                }
                else
                {
                    v7u::wait_lds_data_arrived<false>(0);
                }
                mmac_tile(acc, a_bank, b_bank, kBankCur);
                if(do_read)
                {
                    v7u::wait_all_buffer_data_arrived<false>(0);
                    if constexpr(kBarrier)
                        v7u::wait_all_warp_arrived();
                }
            }
            return;
        }
        const int kStage     = (kt + G::kPrefetchDist < s.n_stages) ? kt + G::kPrefetchDist : 0;
        if constexpr(kSteady)
        {
            v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
            v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            issue_loads<kLoadA, kLoadB>(s, kStage, kLoadSlot);
            v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
        }
        else
        {
            const bool do_read = (kt + 2) < s.n_stages;
            if(do_read)
            {
                v7sm::read_b<G, kReadSlot>(s.b_rb, b_bank[kBankNext]);
                v7sq::read_a<G, kReadSlot>(s.a_rd, a_bank[kBankNext]);
            }
            issue_loads<kLoadA, kLoadB>(s, kStage, kLoadSlot);
            if(do_read)
                v7u::wait_lds_data_arrived<false>(G::kReadsPerStage);
            else
                v7u::wait_lds_data_arrived<false>(0);
        }
        mmac_tile(acc, a_bank, b_bank, kBankCur);
        v7u::wait_all_buffer_data_arrived<false>(kLoads);
        if constexpr(kBarrier)
            v7u::wait_all_warp_arrived();
    }

    template <bool kLoadA, bool kLoadB>
    CK_TILE_DEVICE static void run_loop(Addr& S, AccTile& acc, AOpBank& a_bank, BOpBank& b_bank)
    {
        using namespace v7u_detail;
        constexpr int kLoads = (kLoadA ? 1 : 0) + (kLoadB ? 1 : 0);
#pragma unroll
        for(index_t st = 0; st < G::kNumStages; ++st)
        {
            const int kStage    = (st < S.n_stages) ? (int)st : 0;
            const uint32_t slot = (uint32_t)(st * G::kLdsBytesPerStage);
            issue_loads<kLoadA, kLoadB>(S, kStage, slot);
        }
        wait_all_buffer_data_arrived<true>(kLoads * (G::kNumStages - 2));
        wait_all_warp_arrived();
        read_a<0>(S, 0, a_bank[0]);
        v7sm::read_b<G, 0>(S.b_rb, b_bank[0]);
        wait_all_buffer_data_arrived<true>(kLoads);
        if(S.n_stages > 1)
        {
            read_a<G::kLdsBytesPerStage>(S, 1, a_bank[1]);
            v7sm::read_b<G, G::kLdsBytesPerStage>(S.b_rb, b_bank[1]);
            wait_lds_data_arrived<false>(kOperandReads);
        }
        else
        {
            wait_lds_data_arrived<false>(0);
        }
        wait_all_warp_arrived();

        if constexpr(FixedStages >= 16)
        {
            constexpr int kSteadyCyclesEnd =
                ((FixedStages - (int)G::kPrefetchDist) / (int)G::kPhaseCycle) * (int)G::kPhaseCycle;
#pragma unroll 1
            for(int kt = 0; kt < kSteadyCyclesEnd; kt += (int)G::kPhaseCycle)
            {
                stage_step<kLoadA, kLoadB, 0>(S, acc, a_bank, b_bank, kt + 0);
                stage_step<kLoadA, kLoadB, 1>(S, acc, a_bank, b_bank, kt + 1);
                stage_step<kLoadA, kLoadB, 2>(S, acc, a_bank, b_bank, kt + 2);
                stage_step<kLoadA, kLoadB, 3>(S, acc, a_bank, b_bank, kt + 3);
                stage_step<kLoadA, kLoadB, 4>(S, acc, a_bank, b_bank, kt + 4);
                stage_step<kLoadA, kLoadB, 5>(S, acc, a_bank, b_bank, kt + 5);
                stage_step<kLoadA, kLoadB, 6>(S, acc, a_bank, b_bank, kt + 6);
                stage_step<kLoadA, kLoadB, 7>(S, acc, a_bank, b_bank, kt + 7);
                stage_step<kLoadA, kLoadB, 8>(S, acc, a_bank, b_bank, kt + 8);
                stage_step<kLoadA, kLoadB, 9>(S, acc, a_bank, b_bank, kt + 9);
                stage_step<kLoadA, kLoadB, 10>(S, acc, a_bank, b_bank, kt + 10);
                stage_step<kLoadA, kLoadB, 11, false>(S, acc, a_bank, b_bank, kt + 11);
                wait_all_warp_arrived();
            }
            static_for<0, FixedStages - kSteadyCyclesEnd, 1>{}([&](auto ti) {
                constexpr int kOff         = decltype(ti)::value;
                constexpr int kKt          = kSteadyCyclesEnd + kOff;
                constexpr bool kSteadyStep = (kKt + (int)G::kPrefetchDist) < FixedStages;
                stage_step<kLoadA, kLoadB, kOff % 12, true, kSteadyStep>(
                    S, acc, a_bank, b_bank, kKt);
            });
            return;
        }

        int kt = 0;
#pragma unroll 1
        for(bool go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages); go;)
        {
            stage_step<kLoadA, kLoadB, 0>(S, acc, a_bank, b_bank, kt + 0);
            stage_step<kLoadA, kLoadB, 1>(S, acc, a_bank, b_bank, kt + 1);
            stage_step<kLoadA, kLoadB, 2>(S, acc, a_bank, b_bank, kt + 2);
            stage_step<kLoadA, kLoadB, 3>(S, acc, a_bank, b_bank, kt + 3);
            stage_step<kLoadA, kLoadB, 4>(S, acc, a_bank, b_bank, kt + 4);
            stage_step<kLoadA, kLoadB, 5>(S, acc, a_bank, b_bank, kt + 5);
            stage_step<kLoadA, kLoadB, 6>(S, acc, a_bank, b_bank, kt + 6);
            stage_step<kLoadA, kLoadB, 7>(S, acc, a_bank, b_bank, kt + 7);
            stage_step<kLoadA, kLoadB, 8>(S, acc, a_bank, b_bank, kt + 8);
            stage_step<kLoadA, kLoadB, 9>(S, acc, a_bank, b_bank, kt + 9);
            stage_step<kLoadA, kLoadB, 10>(S, acc, a_bank, b_bank, kt + 10);
            stage_step<kLoadA, kLoadB, 11, false>(S, acc, a_bank, b_bank, kt + 11);
            kt += (int)G::kPhaseCycle;
            go = (kt + (int)G::kPhaseCycle + 2 <= S.n_stages);
            wait_all_warp_arrived();
        }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 1, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 2, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 3, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 4, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 5, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 6, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 7, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 8, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 9, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 10, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 11, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
        if(kt < S.n_stages) { stage_step<kLoadA, kLoadB, 0, true, false>(S, acc, a_bank, b_bank, kt); ++kt; }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        using namespace v7u_detail;
        (void)smem;

        const index_t tid       = threadIdx.x;
        const int wid           = (int)(tid >> 6);
        const int lane          = (int)(tid & (G::kWaveSize - 1));
        const int wave_m        = M256_N128 ? (wid >> 1) : (wid >> 2);
        const int wave_n        = M256_N128 ? (wid & 1) : (wid & 3);
        const int wave_m_start  = wave_m * (int)G::kWaveTileM;
        const int m_block_start = p.m_start;
        const int n_block_start = p.n_start;

#pragma unroll
        for(index_t i = 0; i < G::kMmacPerStage; ++i)
            acc.v[i] = vec4_fp32{0, 0, 0, 0};

        Addr S;
        S.n_stages       = FixedStages > 0 ? FixedStages : (int)(p.k / G::kStageK);
        S.b_stride_bytes = (int)p.b_stride * 2;
        S.m0_a_base      = __builtin_amdgcn_readfirstlane((uint32_t)(wid * 1024));
        S.m0_b_base      = __builtin_amdgcn_readfirstlane((uint32_t)(G::kLdsBytesA + wid * 1024));

        // A = [M, K], K-contiguous
        if constexpr(ResidentRows > 0)
        {
            const int row = wave_m_start + (lane & 15);
            const bool active = row < ResidentRows;
            S.a_rd = active ? G::kResidentBase + row * G::kResidentRowBytes + (lane >> 4) * 8
                            : G::kZeroBase;
            S.a_stage_mask = active ? 0xffffffffu : 0;
        }
        else
        {
            const int a_stride_bytes = (int)p.a_stride * 2;
            const int a_row_global   = m_block_start + (M256_N128 ? wid : (wid & 3)) * 32 + (lane >> 1);
            const uint32_t a_kh      = ((((lane >> 1) & 15) >> 2) & 1) ^ (uint32_t)(lane & 1);
            const uint32_t a_stride_desc = v7u::fast_srd_stride((uint32_t)a_stride_bytes);
            const uint32_t a_off_rem = (uint32_t)a_stride_bytes - a_stride_desc;
            const uint32_t a_index =
                (a_row_global < p.m && a_row_global < m_block_start + G::kBlockM)
                    ? (uint32_t)a_row_global
                    : 0xffffffffu;
            S.a_pair = (uint64_t)a_index |
                       ((uint64_t)((uint32_t)(a_row_global * (int)a_off_rem + a_kh * 16)) << 32);
            const uint32_t a_size_bytes = (uint32_t)((int64_t)p.m * a_stride_bytes);
            S.a_rsrc = make_buffer_rsrc(p.a_ptr, a_stride_desc, a_size_bytes, /*swizzle=*/true);

            const uint32_t a_rho = (uint32_t)(lane & 15);
            const uint32_t a_uu  = (uint32_t)(lane >> 4);
            const uint32_t a_t   = (a_rho >> 2) & 1;
            const uint32_t a_du  = a_t ? ((a_uu < 2u) ? 16u + 8u * a_uu : 8u * a_uu - 16u) : 8u * a_uu;
            S.a_rd               = (uint32_t)(wave_m_start * 32 + a_rho * 32 + a_du);
        }

        // B = [K, N], N-contiguous
        {
            const int b_k_in_stage = M256_N128
                ? ((wid & 3) * 4 + (lane >> 4))
                : (wid * 2 + (lane >> 5));
            const int b_n_global = M256_N128
                ? (n_block_start + 8 * ((lane & 15) ^ (4 * (b_k_in_stage & 1))))
                : (n_block_start + 8 * (((lane >> 3) & 3) * 8 + ((lane & 7) ^ (4 * ((lane >> 5) & 1)))));
            S.b_vaddr                   = (uint32_t)(b_k_in_stage * S.b_stride_bytes + b_n_global * 2);
            const uint32_t b_size_bytes = (uint32_t)((int64_t)p.k * S.b_stride_bytes);
            S.b_rsrc = make_buffer_rsrc(p.b_ptr, (uint32_t)S.b_stride_bytes, b_size_bytes, false);
        }

        if constexpr(M256_N128)
        {
            const uint32_t rk = (uint32_t)(lane >> 2);
            const uint32_t ph = 4u * (rk & 1u);
#pragma unroll
            for(int r = 0; r < 2; ++r)
            {
                const uint32_t o = (uint32_t)(8 * wave_n) + 4u * (uint32_t)r + (uint32_t)(lane & 3);
                S.b_rb[r]        = (uint32_t)G::kLdsBytesA + rk * 256u + 16u * (o ^ ph);
            }
        }
        else
        {
            const uint32_t rw    = (uint32_t)((lane >> 2) & 1);
            const uint32_t ph    = 4u * rw;
            const uint32_t b_rd0 = (uint32_t)G::kLdsBytesA + (uint32_t)(1024 * (lane >> 3)) + 512u * rw;
#pragma unroll
            for(int r = 0; r < 2; ++r)
            {
                const uint32_t o = (uint32_t)(8 * wave_n) + 4u * (uint32_t)r + (uint32_t)(lane & 3);
                S.b_rb[r]        = b_rd0 + 16u * (o ^ ph);
            }
        }

        AOpBank a_bank;
        BOpBank b_bank;
        if constexpr(ResidentRows > 0)
        {
            preload_a(p, tid);
            run_loop<false, true>(S, acc, a_bank, b_bank);
        }
        else if constexpr(M256_N128)
        {
            if(wid < 4)
                run_loop<true, true>(S, acc, a_bank, b_bank);
            else
                run_loop<true, false>(S, acc, a_bank, b_bank);
        }
        else
        {
            if constexpr(kMLe32)
            {
                if(__builtin_amdgcn_readfirstlane(wid) == 0)
                    run_loop<true, true>(S, acc, a_bank, b_bank);
                else
                    run_loop<false, true>(S, acc, a_bank, b_bank);
            }
            else
            {
                if(wid < 4)
                    run_loop<true, true>(S, acc, a_bank, b_bank);
                else
                    run_loop<false, true>(S, acc, a_bank, b_bank);
            }
        }
    }
};

template <typename Problem, bool kSlcB = false, int FixedStages = 0, bool kMLe32 = false,
          int ResidentRows = 0>
using GemmPipelineV7M128N256K16W8 = Bf16NNMatrixPipeline<
    Bf16NNScheduleV7RectK16W8<Problem, false, kSlcB, FixedStages, kMLe32, ResidentRows>>;

template <typename Problem>
using GemmPipelineV7M256N128K16W8 = Bf16NNMatrixPipeline<Bf16NNScheduleV7RectK16W8<Problem, true>>;

// Compatibility names select policies; they are not independent pipelines.
template <typename Problem, index_t TileN, bool kSlcB = false, int FixedStages = 0>
using GemmPipelineV7M128N128K16Miwt8x2 = Bf16NNMatrixPipeline<Bf16NNScheduleV7M128N128K16Miwt8x2<Problem, TileN, kSlcB, FixedStages>>;

template <typename Problem, index_t TileN>
using GemmPipelineV7Square128Pgr4 = Bf16NNMatrixPipeline<Bf16NNScheduleV7Square128Pgr4<Problem, TileN>>;

template <typename Problem, bool M256_N128 = false>
using GemmPipelineV7RectK16W8 = Bf16NNMatrixPipeline<Bf16NNScheduleV7RectK16W8<Problem, M256_N128>>;

} // namespace ck_tile
#pragma clang diagnostic pop
