// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <limits>
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "grouped_gemm_bf16_nn_candidates.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"

namespace v7_tu_0 {
// P6f independent experimental instance 5013; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_fulltile_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}

template <class Base>
struct ComputeFirstProblem : Base, ck_tile::V7ComputeFirst
{
};

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_packed_device_args(
    void* args, int groups, hipStream_t stream, std::uint64_t tiles,
    ck_tile::index_t tiles_per_group)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Cfg = GemmConfigV7Tail128;
    using Base = typename ck_tile_v7_launch_detail::V7ProblemOf<
        Cfg, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;
    using Pipe = ck_tile::GemmPipelineV7Tail128<ComputeFirstProblem<Base>, 128, 128, true>;
    using Store = ck_tile::GroupedGemmV7TransposedBf16Epilogue<Pipe::G, Pipe::AccTile>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Cfg, Pipe, Store, Pipe::BlockSize, 16, false, 8,
        Row, Row, Row, Bf16, Bf16, float, Bf16>(args, groups, tiles, tiles_per_group, stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail128_k_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int fixed_k)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(fixed_k == 2048)
    {
        if(groups == 4 && tiles_per_group == 24)
            return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,0,24,12>(args,groups,tiles,tiles_per_group,stream);
        if(groups == 8 && tiles_per_group == 16)
            return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,0,16,8>(args,groups,tiles,tiles_per_group,stream);
    }
    return v7_tail_launch::launch<GemmConfigV7Tail128,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_0

namespace v7_tu_1 {
// P6f independent experimental instance 5016; attribute contract in selector.
extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_fulltile_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_tail256_k_device_args(
    void* args, int groups, std::uint32_t num_cu, hipStream_t stream,
    std::uint64_t tiles, ck_tile::index_t tiles_per_group, int fixed_k)
{
    (void)num_cu;
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups || tiles == 0)
        return -1;
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    if(fixed_k == 768)
    {
        if(groups == 4 && tiles_per_group == 16)
            return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,48,16,8>(args,groups,tiles,tiles_per_group,stream);
        return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,48>(args,groups,tiles,tiles_per_group,stream);
    }
    if(fixed_k == 1536)
        return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,96>(args,groups,tiles,tiles_per_group,stream);
    if(fixed_k == 2048)
    {
        if(groups == 8 && tiles_per_group == 6)
            return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,128,6,6>(args,groups,tiles,tiles_per_group,stream);
        return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true,128>(args,groups,tiles,tiles_per_group,stream);
    }
    return v7_tail256_launch::launch<GemmConfigV7Tail256,Row,Row,Row,ck_tile::bf16_t,ck_tile::bf16_t,float,ck_tile::bf16_t,true>(args,groups,tiles,tiles_per_group,stream);
}
} // namespace v7_tu_1

namespace ck_tile::bf16_packed {
CK_TILE_DEVICE void retire_inputs()
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

template <class G, class Acc, bool Full, bool Drain, bool Packed, bool IsTail>
struct Output : GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>
{
    using Base = GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>;
    using Standard = GroupedGemmV7SmallMStoreEpilogue<bf16_t, Acc, G, Full, IsTail>;

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Acc& tile, void* lds)
    {
        const bool aligned = (p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0;
        if constexpr(!Packed)
        {
            // The stock epilogue already drains the input ring. Its vector
            // stores require aligned rows, so protect offset outputs below.
            if(aligned)
                return Standard::store_tile(p, tile, lds);
        }
        if constexpr(Drain)
            retire_inputs();
        else
        {
            // With a multiple of four stages the M64 pipeline has finished
            // the first two slots at its last block-wide barrier.
            static_assert(G::kNumStages == 4);
            static_assert(Base::kSlicesPerBatch * Base::kSliceBytes * G::kWaves <=
                          2 * G::kLdsBytesPerStage);
        }
        if constexpr(!Full)
        {
            // Waves that have no output may leave only after the barrier.
            const int wave_row = (threadIdx.x / G::kWaveSize / Base::kWaveColumns) * G::kWaveTileM;
            if(p.m_start + wave_row >= p.m)
                return;
        }
        if(Full && aligned)
            Base::store_tile(p, tile, lds);
        else
            Base::template store_tile<true>(p, tile, lds);
    }
};

using Row = tensor_layout::gemm::RowMajor;
template <class Config>
using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
    Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;
} // namespace ck_tile::bf16_packed

namespace ck_tile::bf16_packed {
template <bool Packed, int Stages, int Fixed, bool Single, int NCols = 0>
int tail(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Config = GemmConfigV7Tail128;
    using Pipe = GemmPipelineV7Tail128<Problem<Config>, 128, Stages, false>;
    using Store = Output<typename Pipe::G, typename Pipe::AccTile, true, true, Packed, true>;
    const auto tpg = static_cast<index_t>((p.n.extent / 128) * (p.m.extent / 128));
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipe, Store, 256, Fixed, Single, NCols, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}

template <bool Packed>
int run_tail(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto r = route(Tail, p);
    if(r == Route::Single2)
        return tail<Packed, 32, 2, true>(p, args, stream);
    if(r == Route::Single16)
        return tail<Packed, 32, 16, true>(p, args, stream);
    if(r == Route::SingleDynamic)
        return tail<Packed, 64, 0, true>(p, args, stream);
    if(r == Route::Double4)
        return tail<Packed, 32, 4, false, 2>(p, args, stream);
    if(r == Route::DoubleDynamic)
        return tail<Packed, 0, 0, false>(p, args, stream);
    return -1;
}
} // namespace ck_tile::bf16_packed

int launch_bf16_packed_tail(const ck_tile::GroupedGemmProblem& p, void* args,
                            hipStream_t stream, bool packed)
{
    using ck_tile::bf16_packed::run_tail;
    return packed ? run_tail<true>(p, args, stream) : run_tail<false>(p, args, stream);
}

namespace ck_tile::bf16_packed {
struct ByteOffsetB : GemmConfigV7Steady<0, 64>
{
    template <class P>
    using ExperimentPipeline = GemmPipelineV7SmallMK32Pgr4<P, 128, false, 64, 4, true, true, false>;
};

template <bool Packed, int M, int Stages, int Fixed, bool Bytes = false>
int steady(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    static_assert(M != 64 || (Stages > 0 && Stages % 4 == 0));
    using Config = std::conditional_t<Bytes, ByteOffsetB, GemmConfigV7Steady<(M <= 32), Stages>>;
    using Pipe = typename Config::template ExperimentPipeline<Problem<Config>>;
    using Store = Output<typename Pipe::G, typename Pipe::AccTile, M != 16, M != 64, Packed, false>;
    const auto tpg = static_cast<index_t>(p.n.extent / 128);
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipe, Store, 256, Fixed, true, 0, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}

template <bool Packed>
int run_steady(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto r = route(Steady, p);
    if(r == Route::M16K1024)
        return steady<Packed, 16, 32, 32>(p, args, stream);
    if(r == Route::M32K512)
        return steady<Packed, 32, 16, 16>(p, args, stream);
    if(r == Route::M32K1024)
        return steady<Packed, 32, 32, 32>(p, args, stream);
    if(r == Route::M32K1536)
        return steady<Packed, 32, 48, 32>(p, args, stream);
    if(r == Route::M32K2048)
        return steady<Packed, 32, 64,  0>(p, args, stream);
    if(r == Route::M64K512)
        return steady<Packed, 64, 16, 16>(p, args, stream);
    if(r == Route::M64K768)
        return steady<Packed, 64, 24, 16>(p, args, stream);
    if(r == Route::M64K1536N24)
        return steady<Packed, 64, 48, 24>(p, args, stream);
    if(r == Route::M64K1536N32)
        return steady<Packed, 64, 48, 32>(p, args, stream);
    if(r == Route::M64K2048N8)
        return steady<Packed, 64, 64, 8, true>(p, args, stream);
    if(r == Route::M64K2048N12)
        return steady<Packed, 64, 64, 12>(p, args, stream);
    if(r == Route::M64K3072)
        return steady<Packed, 64, 96, 24>(p, args, stream);
    return -1;
}
} // namespace ck_tile::bf16_packed

int launch_bf16_packed_steady(const ck_tile::GroupedGemmProblem& p, void* args,
                              hipStream_t stream, bool packed)
{
    using ck_tile::bf16_packed::run_steady;
    return packed ? run_steady<true>(p, args, stream) : run_steady<false>(p, args, stream);
}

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

// Half-M schedules from f1bab84a and 614dd2b5, isolated from the default selector.

namespace {
// CK_TILE_CONSTANT_ADDRESS_SPACE expands to these CK Tile names.
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

struct HalfMPackedKernel
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        GemmConfigV7SmallExperiment<5>, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;

    template<bool Compact, bool DirectStore>
    CK_TILE_DEVICE static void compute(ck_tile::V7UniformTileParams p)
    {
        using Pipeline = ck_tile::GemmPipelineV7M128K32<
            Problem, 128, false, Compact ? 4096 : 0, Compact ? 2048 : 0, 128, DirectStore>;
        static_assert(Pipeline::G::kBlockM == 128 && Pipeline::G::kBlockN == 128 &&
                      Pipeline::G::kStageK == 32 && Pipeline::G::kWaves == 4);
        typename Pipeline::AccTile acc;
        Pipeline{}.run_tile(p, acc, nullptr);
        // All four waves finish the input ring. The first two own the 64 valid output rows.
        ck_tile::v7u::wait_all_buffer_data_arrived<true>(0);
        if(threadIdx.x < 2 * Pipeline::G::kWaveSize)
        {
            using Geometry = typename Pipeline::G;
            using AccTile = typename Pipeline::AccTile;
            using Epilogue = std::conditional_t<DirectStore,
                ck_tile::GroupedGemmV7TransposedBf16Epilogue<Geometry, AccTile>,
                ck_tile::GroupedGemmV7DecodePackedBf16Epilogue<Geometry, AccTile>>;
            if constexpr(DirectStore)
                Epilogue::store_tile(p, acc, nullptr);
            else if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
                Epilogue::store_tile(p, acc, nullptr);
            else
                Epilogue::template store_tile<true>(p, acc, nullptr);
        }
    }

    template<bool DirectStore>
    CK_TILE_DEVICE static void run(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args)
    {
        const int block = ck_tile::get_block_1d_id();
        const auto* descs = reinterpret_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(
            ck_tile::cast_pointer_to_generic_address_space(args));
        const auto& d = descs[block / 16].group_karg;
        ck_tile::V7UniformTileParams p{};
        p.a_ptr = d.as_ptr[0];
        p.b_ptr = d.bs_ptr[0];
        p.d_ptr = d.e_ptr;
        p.m = 64;
        p.n = 2048;
        p.k = 4096;
        p.a_stride = d.stride_As[0];
        p.b_stride = d.stride_Bs[0];
        p.d_stride = d.stride_E;
        p.n_start = (block % 16) * 128;
        if(p.a_stride == 4096 && p.b_stride == 2048)
            compute<true, DirectStore>(p);
        else
            compute<false, DirectStore>(p);
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        run<false>(args);
    }
};

struct HalfMDirectStoreKernel : HalfMPackedKernel
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        run<true>(args);
    }
};

template<typename Kernel>
int launch_half_m(
    void* args, int groups, hipStream_t stream)
{
    const auto kernel = ck_tile::make_kernel<256, 1>(
        Kernel{}, dim3(groups * 16), dim3(256), 65536,
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}
} // namespace

int launch_bf16_half_m(const ck_tile::GroupedGemmProblem& p,
                        ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_half_m;
    if(!args || !supports(id, p))
        return -1;
    return id == Direct ? launch_half_m<HalfMDirectStoreKernel>(args, p.group_count, stream)
                        : launch_half_m<HalfMPackedKernel>(args, p.group_count, stream);
}

namespace ck_tile::bf16_split_write {
namespace {
using Row = tensor_layout::gemm::RowMajor;
template<int Config>
using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
    GemmConfigV7SmallExperiment<Config>, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;

// Only the last MMAC flag transposes the accumulators. Both pipelines keep 64 K steps
// and use the actual leading dimensions from each group's device descriptor.
using Head = GemmPipelineV7M128K32<Problem<5>, 128, false, 0, 0, 64, true>;
using Tail = GemmPipelineV7SmallMK32Pgr4<Problem<1>, 128, false, 64, 4, false, false, true>;
static_assert(Head::BlockSize == 256 && Tail::BlockSize == Head::BlockSize);
static_assert(Head::G::kLdsBytes >= Tail::G::kLdsBytes);
static_assert(Head::G::kBlockM == 128 && Tail::G::kBlockM == 64);
static_assert(Head::G::kBlockN == 128 && Tail::G::kBlockN == 128);

struct SplitWrite
{
    static constexpr int TilesPerGroup = 1024 / Head::G::kBlockN;
    static constexpr int Tiles = 32 * TilesPerGroup;
    static constexpr int HeadTiles = (Tiles / 80) * 80;
    static constexpr int Blocks = HeadTiles + 2 * (Tiles - HeadTiles);

    template<class Pipe>
    CK_TILE_DEVICE static void compute(const V7UniformTileParams& p)
    {
        typename Pipe::AccTile acc;
        Pipe::run_tile(p, acc, nullptr);
        // With reversed MMAC operands, adjacent lanes own adjacent output columns.
        GroupedGemmV7TransposedBf16Epilogue<typename Pipe::G, typename Pipe::AccTile>
            ::store_tile(p, acc, nullptr);
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        const int b = get_block_1d_id();
        // First 240 blocks compute whole tiles. The last 32 blocks own disjoint row halves.
        const int tile = b < HeadTiles ? b : HeadTiles + (b - HeadTiles) / 2;
        const auto* desc = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& arg = desc[tile / TilesPerGroup].group_karg;
        V7UniformTileParams p{};
        p.a_ptr = arg.as_ptr[0];
        p.b_ptr = arg.bs_ptr[0];
        p.d_ptr = arg.e_ptr;
        p.a_stride = arg.stride_As[0];
        p.b_stride = arg.stride_Bs[0];
        p.d_stride = arg.stride_E;
        p.m = 128;
        p.n = 1024;
        p.k = 2048;
        p.n_start = (tile % TilesPerGroup) * Head::G::kBlockN;
        if(b < HeadTiles)
            compute<Head>(p);
        else
        {
            p.m_start = ((b - HeadTiles) % 2) * Tail::G::kBlockM;
            compute<Tail>(p);
        }
    }
};
} // namespace
} // namespace ck_tile::bf16_split_write

int launch_bf16_split_write(const ck_tile::GroupedGemmProblem& p,
                            ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_split_write;
    if(!args || !supports(id, p))
        return -1;
    const auto kernel = ck_tile::make_kernel<Head::BlockSize, 1>(
        SplitWrite{}, dim3(SplitWrite::Blocks), dim3(Head::BlockSize), Head::G::kLdsBytes,
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

namespace ck_tile::bf16_dense_tail {
namespace {
constexpr index_t M = 256, N = 1536, K = 2048;
using Row     = tensor_layout::gemm::RowMajor;
using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
    GemmConfigV7Tail256, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;
using Pipe   = GemmPipelineV7Tail256<Problem, 256, K / 16>;
using G      = typename Pipe::G;
using Acc    = typename Pipe::AccTile;
using Packed = GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>;
static_assert(M == 2 * G::kBlockM && N % G::kBlockN == 0 && G::kStageK == 16);

struct PairedRows
{
    static constexpr unsigned TilesPerGroup = 2 * (N / G::kBlockN);

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        run<N>(args);
    }

    template <index_t Columns>
    CK_TILE_DEVICE static void run(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args)
    {
        static_assert(Columns % G::kBlockN == 0);
        constexpr unsigned tiles = 2 * (Columns / G::kBlockN);
        const unsigned bid   = static_cast<unsigned>(get_block_1d_id());
        const unsigned group = bid / tiles;
        const unsigned local = bid % tiles;
        const auto* desc     = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& d = desc[group].group_karg;
        V7UniformTileParams p{};
        p.a_ptr    = d.as_ptr[0];
        p.b_ptr    = d.bs_ptr[0];
        p.d_ptr    = d.e_ptr;
        p.a_stride = d.stride_As[0];
        p.b_stride = d.stride_Bs[0];
        p.d_stride = d.stride_E;
        p.m        = M;
        p.n        = Columns;
        p.k        = K;
        // Adjacent blocks read the same B panel and own disjoint halves of M.
        p.m_start = static_cast<index_t>(local % 2) * G::kBlockM;
        p.n_start = static_cast<index_t>(local / 2) * G::kBlockN;
        Acc acc;
        Pipe{}.run_tile(p, acc, nullptr);

        // Retire the full input ring before reusing its LDS for the two output slices.
        v7u::wait_all_buffer_data_arrived<true>(0);
        const bool vector_store = (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0 &&
                                  (p.d_stride & 7) == 0 && p.d_stride >= Columns &&
                                  p.d_stride <= std::numeric_limits<index_t>::max() / M;
        if(vector_store && !bf16_wave_has_nan<G::kMmacPerStage>(acc))
            Packed::template store_tile<false, false>(p, acc, nullptr);
        else
            Packed::template store_tile<true>(p, acc, nullptr);
    }
};

struct PairedRows1024
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        PairedRows::run<1024>(args);
    }
};

template <class Config, class... Policies>
struct DenseProblem : ck_tile_v7_launch_detail::V7ProblemOf<
                          Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem,
                      Policies...
{
};

template <class Config, class P, class Store, int Tiles, bool Fixed = false>
int launch_rows(void* args, int groups, hipStream_t stream)
{
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, P, Store, P::BlockSize, Fixed ? Tiles : 0, Fixed, 0,
        Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, groups, static_cast<std::uint64_t>(groups) * Tiles, Tiles, stream);
}
} // namespace

int launch_fixed(void* args, int groups, hipStream_t stream, GroupedGemmInstanceId id, int k)
{
    if(!args || groups <= 0 || groups > kGroupedGemmV7NnMaxGroups)
        return -1;
    if(id == GroupedGemmInstanceId::v7_bf16_nn_tail256)
    {
        constexpr unsigned tiles = 2 * (1024 / G::kBlockN);
        const auto kernel = ck_tile::make_kernel<Pipe::BlockSize, 1>(
            PairedRows1024{}, dim3(tiles * static_cast<unsigned>(groups)), dim3(Pipe::BlockSize),
            G::kLdsBytes, cast_pointer_to_constant_address_space(args));
        launch_kernel(stream_config{stream}, kernel);
        return 0;
    }
    if(id != GroupedGemmInstanceId::v7_bf16_nn_small_m_k16_steady)
        return -1;
    if(k == 2048)
    {
        // Consume the current register bank before waiting for the next LDS panel.
        using Cfg = GemmConfigV7Steady<0, 64>;
        using P   = GemmPipelineV7SmallMK32Pgr4<
            DenseProblem<Cfg, V7LinearA>, 128, false, 64, 4, true, false, true>;
        using Store = GroupedGemmV7TransposedBf16Epilogue<P::G, P::AccTile>;
        return launch_rows<Cfg, P, Store, 8, true>(args, groups, stream);
    }
    if(k != 4096)
        return -1;
    using Cfg = GemmConfigV7Steady<0, 128>;
    using P   = GemmPipelineV7SmallMK32Pgr4<
        DenseProblem<Cfg, V7IssueBFirst>, 128, false, 128, 4, true, true, false>;
    using Store = GroupedGemmV7DecodePackedBf16Epilogue<P::G, P::AccTile>;
    return launch_rows<Cfg, P, Store, 16>(args, groups, stream);
}

int launch(void* args, int groups, hipStream_t stream, GroupedGemmInstanceId id)
{
    if(!args || groups <= 0 || groups > kGroupedGemmV7NnMaxGroups)
        return -1;
    if(id == GroupedGemmInstanceId::v7_bf16_nn_tail128)
    {
        // Four wide waves store contiguous columns directly from the accumulators.
        constexpr int columns = N / 128;
        constexpr int tiles   = (M / 128) * columns;
        return v7_tail_launch::launch<GemmConfigV7Tail128, Row, Row, Row, bf16_t, bf16_t, float,
                                      bf16_t, true, K / 16, tiles, columns,
                                      v7_tail_launch::StoreMode::TransposedWideWave>(
            args, groups, static_cast<std::uint64_t>(groups) * tiles, tiles, stream);
    }
    if(id != GroupedGemmInstanceId::v7_bf16_nn_tail256)
        return -1;
    const dim3 grid(PairedRows::TilesPerGroup * static_cast<unsigned>(groups));
    const auto kernel = ck_tile::make_kernel<Pipe::BlockSize, 1>(
        PairedRows{}, grid, dim3(Pipe::BlockSize), G::kLdsBytes,
        cast_pointer_to_constant_address_space(args));
    launch_kernel(stream_config{stream}, kernel);
    return 0;
}
} // namespace ck_tile::bf16_dense_tail

namespace ck_tile::bf16_long_k {
namespace {
using Row = tensor_layout::gemm::RowMajor;

template <class Config>
using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
    Config, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>::Problem;

struct WideProblem : Problem<GemmConfigV7NnBf16>, V7TransposeK4096
{
};
using SmallConfig = GemmConfigV7SmallExperiment<1>;
struct SmallProblem : Problem<SmallConfig>, V7PrefetchA6144
{
};

// The caller has checked that all groups have the same dimensions.
// Read the actual pointers and leading dimensions from each group descriptor.
struct DenseLongProblem : SmallProblem, V7DenseRows6144
{
};

struct DenseRows6144
{
    using Pipe  = GemmPipelineV7SmallMK32S2A3B<DenseLongProblem, false, 0, false, false>;
    using G     = typename Pipe::G;
    using Store = GroupedGemmV7SmallMStoreEpilogue<bf16_t, Pipe::AccTile, G, true>;
    static constexpr index_t Columns = 4096;
    static constexpr index_t Tiles   = Columns / G::kBlockN;
    static_assert(G::kBlockM == 64 && Columns % G::kBlockN == 0);

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        const unsigned bid = static_cast<unsigned>(get_block_1d_id());
        const auto* desc   = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& d = desc[bid / Tiles].group_karg;
        V7UniformTileParams p{};
        p.a_ptr    = d.as_ptr[0];
        p.b_ptr    = d.bs_ptr[0];
        p.d_ptr    = d.e_ptr;
        p.a_stride = d.stride_As[0];
        p.b_stride = d.stride_Bs[0];
        p.d_stride = d.stride_E;
        p.m        = G::kBlockM;
        p.n        = Columns;
        p.k        = 6144;
        p.n_start  = static_cast<index_t>(bid % Tiles) * G::kBlockN;
        Pipe::AccTile acc;
        Pipe::run_tile(p, acc, nullptr);
        Store::store_tile(p, acc, nullptr);
    }
};
} // namespace

int launch(void* args, int groups, hipStream_t stream, GroupedGemmInstanceId id)
{
    if(!args || groups <= 0 || groups > kGroupedGemmV7NnMaxGroups)
        return -1;
    if(id == GroupedGemmInstanceId::v7_bf16_nn_small_m_k32)
    {
        if(groups == 16)
        {
            using Tile = DenseRows6144;
            const auto kernel = ck_tile::make_kernel<Tile::Pipe::BlockSize, 2>(
                Tile{}, dim3(Tile::Tiles * static_cast<unsigned>(groups)), dim3(Tile::Pipe::BlockSize),
                Tile::G::kLdsBytes, cast_pointer_to_constant_address_space(args));
            launch_kernel(stream_config{stream}, kernel);
            return 0;
        }
        using Pipe = GemmPipelineV7SmallMK32S2A3B<SmallProblem>;
        using Store = GroupedGemmV7SmallMStoreEpilogue<bf16_t, Pipe::AccTile, Pipe::G, true>;
        constexpr int tiles = 4096 / Pipe::G::kBlockN;
        static_assert(Pipe::G::kBlockM == 64 && tiles == 32);
        return ck_tile_v7_launch_detail::launch_kernel_common<
            SmallConfig, Pipe, Store, Pipe::BlockSize, tiles, true, 0,
            Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
                args, groups, static_cast<std::uint64_t>(groups) * tiles, tiles, stream);
    }

    if(id != GroupedGemmInstanceId::v7_bf16_nn_a_noslc &&
       id != GroupedGemmInstanceId::v7_bf16_nn_cache_noslc_m01_5)
        return -1;
    using Pipe = GemmPipelineV7CacheNoSlc<WideProblem, V7UniformKind::NN>;
    using Store = GroupedGemmV7TransposedBf16Epilogue<Pipe::G, Pipe::AccTile>;
    constexpr int tiles = 3072 / Pipe::G::kBlockN;
    static_assert(Pipe::G::kBlockM == 256 && tiles == 12);
    return ck_tile_v7_launch_detail::launch_kernel_common<
        GemmConfigV7NnBf16, Pipe, Store, Pipe::BlockSize, 0, false, 0,
        Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, groups, static_cast<std::uint64_t>(groups) * tiles, tiles, stream);
}
} // namespace ck_tile::bf16_long_k
