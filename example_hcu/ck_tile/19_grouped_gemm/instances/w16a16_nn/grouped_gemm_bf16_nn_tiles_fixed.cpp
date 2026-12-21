// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_tiles.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"

namespace ck_tile::bf16_tiles {
namespace {
using Params = decode_nn_mainline::Params;
using GroupArg = UniversalGemmKernelArgs<1, 1, 0>;

template <int M, int K, int Columns, int Waves, bool CacheB>
struct FixedRows
{
    static constexpr int Rows = (M + 15) / 16;
    using G = decode_nn_cooperative::Geometry<Rows, 32, 4, Waves>;
    static constexpr int kBlockSize = Waves * 64;
    static constexpr int kLdsBytes = G::LdsBytes;
    static constexpr int kMinOccupancy = Waves == 4 && kLdsBytes <= 32768 ? 2 : 1;

    // Offset rows may not satisfy the vector-store alignment contract.
    CK_TILE_DEVICE static void write(const Params& p,
                                     decode_nn_mainline::F32x4 (&acc)[G::MFragments][G::NFragments],
                                     uint32_t lane, int wave)
    {
        if((p.ldc & 7) || (reinterpret_cast<uintptr_t>(p.c) & 15))
            decode_nn_cooperative::store_direct<Rows, 32, 4, Waves>(p, acc, lane, wave);
        else
            decode_nn_cooperative::store<Rows, 32, 4, Waves>(p, acc, lane, wave);
    }

    CK_TILE_DEVICE static void compute(const Params& p)
    {
        using Store = std::conditional_t<(M <= 4), void, FixedRows>;
        decode_nn_cooperative::run<Rows, 32, 4, false, CacheB, Waves, (M <= 4),
                                   K / 32, K, Columns, ck_tile::bf16_t, false, Store>(p);
    }

    CK_TILE_DEVICE static void run_tile(const GroupArg& d, int tile, int)
    {
        Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                 static_cast<const uint16_t*>(d.bs_ptr[0]),
                 static_cast<uint16_t*>(d.e_ptr),
                 M, d.N, K, d.stride_As[0], d.stride_Bs[0], d.stride_E, tile * 128};
        if(p.lda == K && p.ldb == Columns)
        {
            p.lda = K;
            p.ldb = Columns;
            compute(p);
        }
        else
            compute(p);
    }
};

template <int M, int K, int Columns, int Waves, bool CacheB, bool SpecializeN = true>
int fixed(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Schedule = FixedRows<M, K, Columns, Waves, CacheB>;
    const int tpg = static_cast<int>(p.n.extent / 128);
    const auto tiles = static_cast<uint64_t>(p.group_count) * tpg;
    if constexpr(SpecializeN)
        if(tpg == Columns / 128)
            return launch_bf16_nn_decode_grid<Schedule, Columns / 128>(args, p.group_count, stream, tiles, tpg);
    return launch_bf16_nn_decode_grid<Schedule>(args, p.group_count, stream, tiles, tpg);
}

template <bool CacheB>
int small(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.m.extent)
    {
    case 1:  return fixed<1, 1536, 4096, 4, CacheB>(p, args, stream);
    case 2:  return fixed<2, 1536, 4096, 4, CacheB>(p, args, stream);
    case 4:  return fixed<4, 1536, 4096, 4, CacheB>(p, args, stream);
    case 8:  return fixed<8, 1536, 4096, 4, CacheB>(p, args, stream);
    case 16: return fixed<16, 1536, 4096, 4, CacheB>(p, args, stream);
    default: return -1;
    }
}
} // namespace
} // namespace ck_tile::bf16_tiles

int launch_bf16_tiles_fixed(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                            void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_tiles;
    if(implementation(id) == FixedSmall)
        return is_control(id) ? small<false>(p, args, stream) : small<true>(p, args, stream);
    if(implementation(id) == Fixed16)
        return is_control(id) ? fixed<16, 2048, 1024, 4, true>(p, args, stream)
                              : fixed<16, 2048, 1024, 4, false>(p, args, stream);
    if(implementation(id) == EightWaves)
        return is_control(id) ? fixed<32, 2048, 1024, 4, false, false>(p, args, stream)
                              : fixed<32, 2048, 1024, 8, false, false>(p, args, stream);
    return -1;
}
