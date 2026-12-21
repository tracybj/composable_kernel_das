// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"

namespace ck_tile {
namespace bf16_nn_coop4 {

using Params = decode_nn_mainline::Params;
using Vector = decode_nn_mainline::F32x4;
using Coop   = decode_nn_cooperative::Geometry<2, 32, 4, 4>;

// The four waves cover adjacent 32-column stripes. The accumulator ordering
// matches the existing BF16 epilogue, including the two 16-row fragments.
struct Geometry
{
    static constexpr int kWaves = 4, kWaveSize = 64, kBlockN = 128;
    static constexpr int kWaveTileM = Coop::WaveM, kWaveTileN = Coop::WaveN;
    static constexpr int kMTilesPerWave = Coop::MFragments, kNTilesPerWave = Coop::NFragments;
    static constexpr int kLdsBytes = Coop::LdsBytes;
    static_assert(kMTilesPerWave == 2 && kNTilesPerWave == 2);
};

struct Acc
{
    Vector v[4];
};

template <bool Packed, int K>
struct Store
{
    CK_TILE_DEVICE static void write(const Params& p, Vector (&c)[2][2], uint32_t lane, int wave)
    {
        if constexpr(Packed)
        {
            // The output slabs reuse the input ring after all readers retire.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            const Acc tile{{c[0][0], c[0][1], c[1][0], c[1][1]}};
            const V7UniformTileParams params{
                p.a, p.b, p.c, p.m, p.n, p.k, p.lda, p.ldb, p.ldc, 0, p.n0};
            GroupedGemmV7DecodePackedBf16Epilogue<Geometry, Acc>::store_tile<true>(
                params, tile, nullptr);
        }
        else if((p.ldc & 7) != 0 || (reinterpret_cast<uintptr_t>(p.c) & 15) != 0)
            decode_nn_cooperative::store_direct<2, 32, 4, 4>(p, c, lane, wave);
        else if constexpr(K == 768)
            decode_nn_cooperative::store_batched<2, 32, 4, 4>(p, c, lane, wave);
        else
            decode_nn_cooperative::store<2, 32, 4, 4>(p, c, lane, wave);
    }
};

template <int K, bool Packed>
struct FixedK
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        const auto* desc = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& g = desc[blockIdx.y].group_karg;
        const int row = static_cast<int>(blockIdx.z) * 32;
        const int rows = g.M - row < 32 ? g.M - row : 32;
        const Params p{
            static_cast<const uint16_t*>(g.as_ptr[0]) + static_cast<int64_t>(row) * g.stride_As[0],
            static_cast<const uint16_t*>(g.bs_ptr[0]),
            static_cast<uint16_t*>(g.e_ptr) + static_cast<int64_t>(row) * g.stride_E,
            rows, g.N, g.K, g.stride_As[0], g.stride_Bs[0], g.stride_E,
            static_cast<int>(blockIdx.x) * 128};
        decode_nn_cooperative::run<2, 32, 4, false, true, 4, false, K / 32, K, 0, ck_tile::bf16_t, false, Store<Packed, K>>(p);
    }
};

template <int K, bool Packed = false>
int launch(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    constexpr int min_blocks = Coop::LdsBytes <= 32768 ? 2 : 1;
    const dim3 grid(static_cast<unsigned>(p.n.extent / 128), static_cast<unsigned>(p.group_count),
                    static_cast<unsigned>((p.m.extent + 31) / 32));
    const auto kernel = make_kernel<256, min_blocks>(
        FixedK<K, Packed>{}, grid, dim3(256), Coop::LdsBytes, cast_pointer_to_constant_address_space(args));
    launch_kernel(stream_config{stream}, kernel);
    return 0;
}

template <typename G, typename Tile>
struct GuardedSteadyStore : GroupedGemmV7DecodePackedBf16Epilogue<G, Tile>
{
    using Base = GroupedGemmV7DecodePackedBf16Epilogue<G, Tile>;
    static_assert(G::kNumStages == 4);
    static_assert(Base::kSlicesPerBatch * Base::kSliceBytes * G::kWaves <= 2 * G::kLdsBytesPerStage);

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Tile& tile, void* lds)
    {
        // The fixed-length K loop releases two input slots at its last barrier.
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
            Base::store_tile(p, tile, lds);
        else
            Base::template store_tile<true>(p, tile, lds);
    }
};

template <int FixedTiles>
int steady(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = tensor_layout::gemm::RowMajor;
    using Config = GemmConfigV7Steady<0, 4096 / 32>;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;
    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using Epilogue = GuardedSteadyStore<typename Pipeline::G, typename Pipeline::AccTile>;
    const auto tpg = static_cast<index_t>(p.n.extent / 128);
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Epilogue, 256, FixedTiles, true, 0, Row, Row, Row,
        bf16_t, bf16_t, float, bf16_t>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
} // namespace bf16_nn_coop4
} // namespace ck_tile

int launch_bf16_nn_coop4(const ck_tile::GroupedGemmProblem& p, void* args,
                         hipStream_t stream, bool packed)
{
    using ck_tile::bf16_nn_coop4::launch;
    switch(p.k.extent)
    {
    case 512:  return packed ? launch<512, true>(p, args, stream) : launch<512>(p, args, stream);
    case 768:  return packed ? launch<768, true>(p, args, stream) : launch<768>(p, args, stream);
    case 1536: return packed ? launch<1536, true>(p, args, stream) : launch<1536>(p, args, stream);
    default: break;
    }
    if(packed)
        return -1;
    switch(p.k.extent)
    {
    case 1024: return launch<1024>(p, args, stream);
    case 2048: return launch<2048>(p, args, stream);
    case 3072: return launch<3072>(p, args, stream);
    case 4096: return launch<4096>(p, args, stream);
    default:   return -1;
    }
}

int launch_bf16_nn_m64_steady(const ck_tile::GroupedGemmProblem& p, void* args,
                              hipStream_t stream)
{
    using ck_tile::bf16_nn_coop4::steady;
    return p.n.extent == 3072 ? steady<24>(p, args, stream) : steady<0>(p, args, stream);
}
