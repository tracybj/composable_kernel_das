// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_packed_store.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"

namespace ck_tile::bf16_packed {
using Vector = decode_nn_mainline::F32x4;
using Params = decode_nn_mainline::Params;
using Descriptor = UniversalGemmKernelArgs<1, 1, 0>;

// Translate the cooperative accumulator layout to the existing BF16 epilogue.
template <int Rows, int Depth, int Stages, bool Packed>
struct Cooperative
{
    using G = decode_nn_cooperative::Geometry<Rows, 32, Depth, 4>;
    static constexpr int kBlockSize = 256;
    static constexpr int kLdsBytes = G::LdsBytes;
    static constexpr int kMinOccupancy = kLdsBytes <= 32768 ? 2 : 1;

    struct Layout
    {
        static constexpr int kWaves = 4, kWaveSize = 64, kBlockN = 128;
        static constexpr int kWaveTileM = G::WaveM, kWaveTileN = G::WaveN;
        static constexpr int kMTilesPerWave = G::MFragments, kNTilesPerWave = G::NFragments;
        static constexpr int kLdsBytes = G::LdsBytes;
    };
    struct Acc { Vector v[G::MFragments * G::NFragments]; };

    CK_TILE_DEVICE static void write(const Params& p, Vector (&c)[G::MFragments][G::NFragments],
                                     uint32_t lane, int wave)
    {
        retire_inputs();
        if constexpr(Packed)
        {
            Acc a;
#pragma unroll
            for(int row = 0; row < G::MFragments; ++row)
#pragma unroll
                for(int col = 0; col < G::NFragments; ++col)
                    a.v[row * G::NFragments + col] = c[row][col];
            const V7UniformTileParams out{
                p.a, p.b, p.c, p.m, p.n, p.k, p.lda, p.ldb, p.ldc, 0, p.n0};
            GroupedGemmV7DecodePackedBf16Epilogue<Layout, Acc>::template store_tile<true>(
                out, a, nullptr);
        }
        else if((p.ldc & 7) || (reinterpret_cast<uintptr_t>(p.c) & 15))
            decode_nn_cooperative::store_direct<Rows, 32, Depth, 4>(p, c, lane, wave);
        else if constexpr(Rows == 4 && Stages == 24)
            decode_nn_cooperative::store_batched<Rows, 32, Depth, 4>(p, c, lane, wave);
        else
            decode_nn_cooperative::store<Rows, 32, Depth, 4>(p, c, lane, wave);
    }

    CK_TILE_DEVICE static void run_tile(const Descriptor& d, int tile, int)
    {
        const Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                       static_cast<const uint16_t*>(d.bs_ptr[0]),
                       static_cast<uint16_t*>(d.e_ptr),
                       d.M, d.N, d.K, d.stride_As[0], d.stride_Bs[0], d.stride_E, tile * 128};
        constexpr bool fixed_pitch = Rows == 2 && Stages == 64;
        decode_nn_cooperative::run<Rows, 32, Depth, true, true, 4, false, Stages,
            fixed_pitch ? 2048 : 0, fixed_pitch ? 1536 : 0, ck_tile::bf16_t, false, Cooperative>(p);
    }
};

template <bool Packed, int Rows, int Stages, int Tiles = 0>
int cooperative(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Schedule = Cooperative<Rows, Rows == 4 ? 4 : 3, Stages, Packed>;
    const int tpg = static_cast<int>(p.n.extent / 128);
    return launch_bf16_nn_decode_grid<Schedule, Tiles>(
        args, p.group_count, stream, static_cast<uint64_t>(p.group_count) * tpg, tpg);
}

template <bool Packed>
int run_coop(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto r = route(Coop, p);
    if(r == Route::C1K512)
        return cooperative<Packed, 1, 16, 16>(p, args, stream);
    if(r == Route::C1K768)
        return cooperative<Packed, 1, 24, 16>(p, args, stream);
    if(r == Route::C1K1024)
        return cooperative<Packed, 1, 32>(p, args, stream);
    if(r == Route::C1K1536)
        return cooperative<Packed, 1, 48>(p, args, stream);
    if(r == Route::C1K2048)
        return cooperative<Packed, 1, 64>(p, args, stream);
    if(r == Route::C1Long)
        return cooperative<Packed, 1, 0>(p, args, stream);
    if(r == Route::C2K512)
        return cooperative<Packed, 2, 16, 16>(p, args, stream);
    if(r == Route::C2K768)
        return cooperative<Packed, 2, 24, 16>(p, args, stream);
    if(r == Route::C2K1536)
        return cooperative<Packed, 2, 48, 32>(p, args, stream);
    if(r == Route::C2K2048)
        return cooperative<Packed, 2, 64, 12>(p, args, stream);
    if(r == Route::C2Long)
        return cooperative<Packed, 2, 0, 24>(p, args, stream);
    if(r == Route::C4K512)
        return cooperative<Packed, 4, 16, 16>(p, args, stream);
    if(r == Route::C4K768)
        return cooperative<Packed, 4, 24, 16>(p, args, stream);
    if(r == Route::C4Narrow)
        return cooperative<Packed, 4, 16>(p, args, stream);
    return -1;
}
} // namespace ck_tile::bf16_packed

int launch_bf16_packed_coop(const ck_tile::GroupedGemmProblem& p, void* args,
                            hipStream_t stream, bool packed)
{
    using ck_tile::bf16_packed::run_coop;
    return packed ? run_coop<true>(p, args, stream) : run_coop<false>(p, args, stream);
}
