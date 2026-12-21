// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_candidates.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_splitk.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_roofline_coop.hpp"
#include <type_traits>

namespace ck_tile::w16a16_tiles {
namespace {
using Params   = decode_nn_mainline::Params;
using GroupArg = UniversalGemmKernelArgs<1, 1, 0>;

template <typename T, int M, int K, int Columns, int Waves, bool CacheB>
struct FixedRows
{
    static constexpr int Rows          = (M + 15) / 16;
    using G                            = decode_nn_cooperative::Geometry<Rows, 32, 4, Waves>;
    static constexpr int kBlockSize    = Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = Waves == 4 && kLdsBytes <= 32768 ? 2 : 1;

    // Offset rows may not satisfy the vector-store alignment contract.
    CK_TILE_DEVICE static void write(const Params& p,
                                     decode_nn_mainline::F32x4 (&acc)[G::MFragments][G::NFragments],
                                     uint32_t lane,
                                     int wave)
    {
        if((p.ldc & 7) || (reinterpret_cast<uintptr_t>(p.c) & 15))
            decode_nn_cooperative::store_direct<Rows, 32, 4, Waves>(p, acc, lane, wave);
        else
            decode_nn_cooperative::store<Rows, 32, 4, Waves>(p, acc, lane, wave);
    }

    CK_TILE_DEVICE static void compute(const Params& p)
    {
        using Store = std::conditional_t<(M <= 4) || std::is_same_v<T, half_t>, void, FixedRows>;
        decode_nn_cooperative::
            run<Rows, 32, 4, false, CacheB, Waves, (M <= 4), K / 32, K, Columns, T, false, Store>(
                p);
    }

    CK_TILE_DEVICE static void run_tile(const GroupArg& d, int tile, int)
    {
        Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                 static_cast<const uint16_t*>(d.bs_ptr[0]),
                 static_cast<uint16_t*>(d.e_ptr),
                 M,
                 d.N,
                 K,
                 d.stride_As[0],
                 d.stride_Bs[0],
                 d.stride_E,
                 tile * 128};
        // Preserve the operand check order of the two tuned dense paths.
        const bool dense = std::is_same_v<T, half_t> ? p.ldb == Columns && p.lda == K
                                                      : p.lda == K && p.ldb == Columns;
        if(dense)
        {
            p.lda = K;
            p.ldb = Columns;
            compute(p);
        }
        else
            compute(p);
    }
};

template <typename T, int M, int K, int Columns, int Waves, bool CacheB, bool SpecializeN = true>
int fixed(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Schedule   = FixedRows<T, M, K, Columns, Waves, CacheB>;
    const int tpg    = static_cast<int>(p.n.extent / 128);
    const auto tiles = static_cast<uint64_t>(p.group_count) * tpg;
    if constexpr(SpecializeN)
        if(tpg == Columns / 128)
            return launch_bf16_nn_decode_grid<Schedule, Columns / 128>(
                args, p.group_count, stream, tiles, tpg);
    return launch_bf16_nn_decode_grid<Schedule>(args, p.group_count, stream, tiles, tpg);
}

template <typename T, bool CacheB>
int small(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.m.extent)
    {
    case 1: return fixed<T, 1, 1536, 4096, 4, CacheB>(p, args, stream);
    case 2: return fixed<T, 2, 1536, 4096, 4, CacheB>(p, args, stream);
    case 4: return fixed<T, 4, 1536, 4096, 4, CacheB>(p, args, stream);
    case 8: return fixed<T, 8, 1536, 4096, 4, CacheB>(p, args, stream);
    case 16: return fixed<T, 16, 1536, 4096, 4, CacheB>(p, args, stream);
    default: return -1;
    }
}
} // namespace
} // namespace ck_tile::w16a16_tiles

int launch_bf16_tiles_fixed(const ck_tile::GroupedGemmProblem& p,
                            ck_tile::GroupedGemmInstanceId id,
                            void* args,
                            hipStream_t stream)
{
    using namespace ck_tile::bf16_tiles;
    using namespace ck_tile::w16a16_tiles;
    using T = ck_tile::bf16_t;
    if(implementation(id) == FixedSmall)
        return is_control(id) ? small<T, false>(p, args, stream) : small<T, true>(p, args, stream);
    if(implementation(id) == Fixed16)
        return is_control(id) ? fixed<T, 16, 2048, 1024, 4, true>(p, args, stream)
                              : fixed<T, 16, 2048, 1024, 4, false>(p, args, stream);
    if(implementation(id) == EightWaves)
        return is_control(id) ? fixed<T, 32, 2048, 1024, 4, false, false>(p, args, stream)
                              : fixed<T, 32, 2048, 1024, 8, false, false>(p, args, stream);
    return -1;
}

int launch_fp16_nn_coopfixed(const ck_tile::GroupedGemmProblem& p,
                             ck_tile::GroupedGemmInstanceId id,
                             void* args,
                             hipStream_t stream)
{
    using namespace ck_tile::w16a16_tiles;
    using T  = ck_tile::half_t;
    using Id = ck_tile::GroupedGemmInstanceId;
    if(id == Id::fp16_nn_coop_fixed_w8)
    {
        if(p.m.extent == 32 && p.k.extent == 2048)
            return fixed<T, 32, 2048, 1024, 8, false>(p, args, stream);
    }
    if(id == Id::fp16_nn_coop_fixed_rows_slc)
    {
        if(p.k.extent == 1536)
            return small<T, true>(p, args, stream);
    }
    if(id == Id::fp16_nn_coop_fixed_rows)
    {
        if(p.m.extent == 16 && p.k.extent == 2048)
            return fixed<T, 16, 2048, 1024, 4, false>(p, args, stream);
    }
    return -1;
}

namespace ck_tile::bf16_tiles {
namespace {
using GroupArg = UniversalGemmKernelArgs<1, 1, 0>;

template <int Depth, int Stages>
struct DirectWrite
{
    using G                            = decode_nn_cooperative::Geometry<1, 32, Depth, 4>;
    static constexpr int kBlockSize    = 256;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = kLdsBytes <= 32768 ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupArg& d, int tile, int)
    {
        const decode_nn_mainline::Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                                           static_cast<const uint16_t*>(d.bs_ptr[0]),
                                           static_cast<uint16_t*>(d.e_ptr),
                                           d.M,
                                           d.N,
                                           d.K,
                                           d.stride_As[0],
                                           d.stride_Bs[0],
                                           d.stride_E,
                                           tile * 128};
        decode_nn_cooperative::run<1, 32, Depth, true, true, 4, true, Stages>(p);
    }
};

template <int Iters>
struct Split64
{
    static constexpr int kBlockSize = 256, kLdsBytes = 32768, kMinOccupancy = 2;

    CK_TILE_DEVICE static void run_tile(const GroupArg& d, int tile, int)
    {
        const decode_nn_splitk::Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                                         static_cast<const uint16_t*>(d.bs_ptr[0]),
                                         static_cast<uint16_t*>(d.e_ptr),
                                         d.M,
                                         d.N,
                                         d.K,
                                         d.stride_As[0],
                                         d.stride_Bs[0],
                                         d.stride_E,
                                         0,
                                         tile * 64};
        decode_nn_splitk::run<2, 4, 1, false, true, 4, false, Iters, true, bf16_t, true>(p);
    }
};

template <bool Control>
int direct(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    constexpr int depth = Control ? 4 : 3;
    const int groups    = p.group_count;
    const int tpg       = static_cast<int>(p.n.extent / 128);
    const auto tiles    = static_cast<uint64_t>(groups) * tpg;
    switch(p.k.extent)
    {
    case 512:
        if(tpg == 16)
            return launch_bf16_nn_decode_grid<DirectWrite<depth, 16>, 16>(
                args, groups, stream, tiles, tpg);
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 16>>(args, groups, stream, tiles, tpg);
    case 1024:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 32>, 32>(
            args, groups, stream, tiles, tpg);
    case 1536:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 48>, 32>(
            args, groups, stream, tiles, tpg);
    case 2048:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 64>, 32>(
            args, groups, stream, tiles, tpg);
    case 4096:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 0>, 24>(
            args, groups, stream, tiles, tpg);
    case 6144:
        return launch_bf16_nn_decode_grid<DirectWrite<Control ? 4 : 6, 192>>(
            args, groups, stream, tiles, tpg);
    default: return -1;
    }
}
} // namespace
} // namespace ck_tile::bf16_tiles

int launch_bf16_tiles_direct(const ck_tile::GroupedGemmProblem& p,
                             ck_tile::GroupedGemmInstanceId id,
                             void* args,
                             hipStream_t stream)
{
    using namespace ck_tile::bf16_tiles;
    if(implementation(id) == Direct)
        return is_control(id) ? direct<true>(p, args, stream) : direct<false>(p, args, stream);
    const auto tiles = static_cast<uint64_t>(p.group_count) * 32;
    if(implementation(id) != Split)
        return -1;
    if(is_control(id))
        return ck_tile::launch_bf16_nn_decode_grid<Split64<0>, 32>(
            args, p.group_count, stream, tiles, 32);
    return ck_tile::launch_bf16_nn_decode_grid<Split64<8>, 32>(
        args, p.group_count, stream, tiles, 32);
}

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
        const auto& g  = desc[blockIdx.y].group_karg;
        const int row  = static_cast<int>(blockIdx.z) * 32;
        const int rows = g.M - row < 32 ? g.M - row : 32;
        const Params p{static_cast<const uint16_t*>(g.as_ptr[0]) +
                           static_cast<int64_t>(row) * g.stride_As[0],
                       static_cast<const uint16_t*>(g.bs_ptr[0]),
                       static_cast<uint16_t*>(g.e_ptr) + static_cast<int64_t>(row) * g.stride_E,
                       rows,
                       g.N,
                       g.K,
                       g.stride_As[0],
                       g.stride_Bs[0],
                       g.stride_E,
                       static_cast<int>(blockIdx.x) * 128};
        decode_nn_cooperative::run<2,
                                   32,
                                   4,
                                   false,
                                   true,
                                   4,
                                   false,
                                   K / 32,
                                   K,
                                   0,
                                   ck_tile::bf16_t,
                                   false,
                                   Store<Packed, K>>(p);
    }
};

template <int K, bool Packed = false>
int launch(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    constexpr int min_blocks = Coop::LdsBytes <= 32768 ? 2 : 1;
    const dim3 grid(static_cast<unsigned>(p.n.extent / 128),
                    static_cast<unsigned>(p.group_count),
                    static_cast<unsigned>((p.m.extent + 31) / 32));
    const auto kernel = make_kernel<256, min_blocks>(FixedK<K, Packed>{},
                                                     grid,
                                                     dim3(256),
                                                     Coop::LdsBytes,
                                                     cast_pointer_to_constant_address_space(args));
    launch_kernel(stream_config{stream}, kernel);
    return 0;
}

template <typename G, typename Tile>
struct GuardedSteadyStore : GroupedGemmV7DecodePackedBf16Epilogue<G, Tile>
{
    using Base = GroupedGemmV7DecodePackedBf16Epilogue<G, Tile>;
    static_assert(G::kNumStages == 4);
    static_assert(Base::kSlicesPerBatch * Base::kSliceBytes * G::kWaves <=
                  2 * G::kLdsBytesPerStage);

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
    using Row     = tensor_layout::gemm::RowMajor;
    using Config  = GemmConfigV7Steady<0, 4096 / 32>;
    using Problem = typename ck_tile_v7_launch_detail::
        V7ProblemOf<Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;
    using Pipeline = typename Config::template ExperimentPipeline<Problem>;
    using Epilogue = GuardedSteadyStore<typename Pipeline::G, typename Pipeline::AccTile>;
    const auto tpg = static_cast<index_t>(p.n.extent / 128);
    return ck_tile_v7_launch_detail::launch_kernel_common<Config,
                                                          Pipeline,
                                                          Epilogue,
                                                          256,
                                                          FixedTiles,
                                                          true,
                                                          0,
                                                          Row,
                                                          Row,
                                                          Row,
                                                          bf16_t,
                                                          bf16_t,
                                                          float,
                                                          bf16_t>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
} // namespace bf16_nn_coop4
} // namespace ck_tile

int launch_bf16_nn_coop4(const ck_tile::GroupedGemmProblem& p,
                         void* args,
                         hipStream_t stream,
                         bool packed)
{
    using ck_tile::bf16_nn_coop4::launch;
    switch(p.k.extent)
    {
    case 512: return packed ? launch<512, true>(p, args, stream) : launch<512>(p, args, stream);
    case 768: return packed ? launch<768, true>(p, args, stream) : launch<768>(p, args, stream);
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
    default: return -1;
    }
}

int launch_bf16_nn_m64_steady(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using ck_tile::bf16_nn_coop4::steady;
    return p.n.extent == 3072 ? steady<24>(p, args, stream) : steady<0>(p, args, stream);
}

int launch_fp16_nn_coop4(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using ck_tile::fp16_nn_stream::launch_cooperative;
    switch(p.k.extent)
    {
    case 512: return launch_cooperative<4, 512>(p, args, stream);
    case 768: return launch_cooperative<4, 768>(p, args, stream);
    case 1024: return launch_cooperative<4, 1024>(p, args, stream);
    case 1536: return launch_cooperative<4, 1536>(p, args, stream);
    case 2048: return launch_cooperative<4, 2048>(p, args, stream);
    case 3072: return launch_cooperative<4, 3072>(p, args, stream);
    case 4096: return launch_cooperative<4, 4096>(p, args, stream);
    default: return -1;
    }
}

int launch_fp16_nn_coop_packed(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using ck_tile::fp16_nn_stream::launch_cooperative_kernel;
    using ck_tile::fp16_nn_stream::PackedCooperative32;
    switch(p.k.extent)
    {
    case 512: return launch_cooperative_kernel<PackedCooperative32<4, 512>>(p, args, stream);
    case 768: return launch_cooperative_kernel<PackedCooperative32<4, 768>>(p, args, stream);
    case 1536: return launch_cooperative_kernel<PackedCooperative32<4, 1536>>(p, args, stream);
    default: return -1;
    }
}
