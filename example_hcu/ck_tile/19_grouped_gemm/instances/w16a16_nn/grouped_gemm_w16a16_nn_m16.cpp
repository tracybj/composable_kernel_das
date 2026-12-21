// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_candidates.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_decode_packed_epilogue.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include <type_traits>

namespace ck_tile {
template <typename Problem>
struct M16NWavesProblem : Problem
{
};

// Retain the two A slots, three B slots and per-wave global load addresses of 7102.
// All four consumers use the same 16 A rows and disjoint 32-column B panels.
struct M16NWavesGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr index_t kBlockM        = 16;
    static constexpr index_t kWaveTileM     = kBlockM;
    static constexpr index_t kWaveTileN     = kBlockN / kWaves;
    static constexpr index_t kMTilesPerWave = kWaveTileM / 16;
    static constexpr index_t kNTilesPerWave = kWaveTileN / 16;
    static constexpr index_t kMmacPerStage  = kMTilesPerWave * kNTilesPerWave;
    static constexpr index_t kReadsPerStage = kMTilesPerWave + kNTilesPerWave;
};

template <typename Problem>
struct V7S2A3BGeometryOf<M16NWavesProblem<Problem>>
{
    using type = M16NWavesGeometry;
};

template <typename Problem>
struct M16SingleAWaveProblem : Problem
{
};

struct M16CompactAGeometry : M16NWavesGeometry
{
    static constexpr bool kSingleAWave  = true;
    static constexpr index_t kLdsBytesA = kBlockM * kStageK * sizeof(uint16_t);
    static constexpr index_t kLdsBaseB  = 0;
    static constexpr index_t kLdsBaseA  = kNumStagesB * kLdsBytesB;
    static constexpr index_t kLdsBytes  = kLdsBaseA + kNumStagesA * kLdsBytesA;

    // After the final CTA barrier, some waves may start the 4 KiB output
    // staging while others are still reading the last two K32 panels.
    static constexpr index_t kStages     = 768 / kStageK;
    static constexpr index_t kStoreBytes = kBlockM * kBlockN * sizeof(uint16_t);
    static_assert(kLdsBaseA >= kStoreBytes &&
                  (kStages - 2) % kNumStagesB * kLdsBytesB >= kStoreBytes &&
                  (kStages - 1) % kNumStagesB * kLdsBytesB >= kStoreBytes);
};

template <typename Problem>
struct V7S2A3BGeometryOf<M16NWavesProblem<M16SingleAWaveProblem<Problem>>>
{
    using type = M16CompactAGeometry;
};

template <typename Problem>
struct M16FixedBStrideProblem : Problem
{
};

template <typename>
inline constexpr bool kM16FixedBStride = false;

template <typename Problem>
inline constexpr bool kM16FixedBStride<M16FixedBStrideProblem<Problem>> = true;

template <typename Problem, int FixedStages>
struct M16NWavesSchedule
    : Bf16NNScheduleV7SmallMK32S2A3B<M16NWavesProblem<Problem>, false, FixedStages>
{
    using Base = Bf16NNScheduleV7SmallMK32S2A3B<M16NWavesProblem<Problem>, false, FixedStages>;
    using typename Base::AccTile;
    using typename Base::G;

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        if(p.a_stride == p.k && p.b_stride == (kM16FixedBStride<Problem> ? 2048 : p.n) &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) ==
               0)
        {
            if constexpr(kM16FixedBStride<Problem>)
            {
                auto dense     = p;
                dense.b_stride = 2048;
                Base::run_tile(dense, acc, smem);
            }
            else
                Base::run_tile(p, acc, smem);
            return;
        }
        // Arbitrary row pitches and two-byte aligned subviews cannot use the dense SRDs.
        // Pack the same four K values per lane for the same hardware matrix operation.
        const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
        const int row = p.m_start + lane % 16;
        const int col = p.n_start + wave * G::kWaveTileN + lane % 16;
        const auto* a = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b = static_cast<const uint16_t*>(p.b_ptr);
        acc           = {};
        for(int base = 0; base < p.k; base += 16)
        {
            const int k = base + 4 * (lane / 16);
            v7u::vec4_bf16 av{};
            if(row < p.m)
                __builtin_memcpy(&av, a + static_cast<int64_t>(row) * p.a_stride + k, sizeof(av));
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                v7u::vec4_bf16 bv;
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[decltype(j)::value] =
                        b[static_cast<int64_t>(k + j) * p.b_stride + col + 16 * n];
                });
                acc.v[n] = v7u::mmac_w16<typename Base::ADataType>(av, bv, acc.v[n]);
            });
        }
    }
};

template <typename T, typename AccTile>
struct M16NWavesStore : GroupedGemmV7SmallMStoreEpilogue<T, AccTile, M16NWavesGeometry>
{
    using Base = GroupedGemmV7SmallMStoreEpilogue<T, AccTile, M16NWavesGeometry>;
    CK_TILE_DEVICE static void
    store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        if(p.d_stride == p.n && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
        {
            Base::store_tile(p, acc, smem);
            return;
        }
        const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
        const int row = p.m_start + lane % 16;
        if(row < p.m)
        {
            auto* dest = static_cast<T*>(p.d_ptr) + static_cast<int64_t>(row) * p.d_stride +
                         p.n_start + wave * M16NWavesGeometry::kWaveTileN + lane / 16;
            static_for<0, M16NWavesGeometry::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    dest[n * 16 + j * 4] = v7u_epi_detail::fp32_to<T>(acc.v[n][decltype(j)::value]);
                });
            });
        }
    }
};

// After the last CTA barrier the two youngest B panels may still be read by
// another wave. Use the third slot for the output, away from the A panels.
template <int Stages>
struct M16ShortKOutput : M16CompactAGeometry
{
    static_assert(Stages == 16 || Stages == 24);
    static_assert(kNumStagesB == 3);
    static constexpr unsigned kOutputSlot = Stages % kNumStagesB;
    static constexpr unsigned kOutputBase = kLdsBaseB + kOutputSlot * kLdsBytesB;
    static_assert(kOutputSlot != (Stages - 2) % kNumStagesB &&
                  kOutputSlot != (Stages - 1) % kNumStagesB);
    static_assert(kOutputBase + kLdsBytesB <= kLdsBaseA);
};

namespace v7u_epi_detail {
template <int Stages>
inline constexpr uint32_t kStoreOffset<M16ShortKOutput<Stages>> =
    M16ShortKOutput<Stages>::kOutputBase;
} // namespace v7u_epi_detail

template <typename T, typename AccTile, int Stages, bool Packed>
struct M16ShortKStore : M16NWavesStore<T, AccTile>
{
    using G        = M16ShortKOutput<Stages>;
    using Standard = GroupedGemmV7SmallMStoreEpilogue<T, AccTile, G>;
    using Paired =
        std::conditional_t<std::is_same_v<T, half_t>,
                           GroupedGemmV7DecodePackedFp16Epilogue<G, AccTile, false, false>,
                           GroupedGemmV7DecodePackedBf16Epilogue<G, AccTile>>;
    static_assert(Standard::kSliceB * G::kWaves <= G::kLdsBytesB);
    static_assert(Paired::kSlicesPerBatch * Paired::kSliceBytes * G::kWaves <= G::kLdsBytesB);

    CK_TILE_DEVICE static void
    store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        if(p.d_stride != p.n || (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) != 0)
        {
            M16NWavesStore<T, AccTile>::store_tile(p, acc, smem);
            return;
        }
        if constexpr(!Packed)
            Standard::store_tile(p, acc, smem);
        else if constexpr(std::is_same_v<T, half_t>)
            Paired::store_tile(p, acc, smem);
        else
            Paired::template store_tile<true>(p, acc, smem);
    }
};

// Each variant isolates a different part of the short-K schedule.
template <typename Problem, int Variant>
struct M16FillProblem : Problem
{
};

template <int Variant>
struct M16FillGeometry : M16CompactAGeometry
{
    static_assert(Variant == 0 || Variant == 1);
    static constexpr bool kPrimeB          = Variant == 0;
    static constexpr bool kTransposeOutput = false;
    static constexpr index_t kNumStagesA   = Variant == 1 ? 3 : 2;
    static constexpr index_t kLdsBytes     = kLdsBaseA + kNumStagesA * kLdsBytesA;
    static_assert(kLdsBytes <= 32768 && kNumStagesB == 3);
};

template <typename Problem, int Variant>
struct V7S2A3BGeometryOf<M16NWavesProblem<M16FillProblem<Problem, Variant>>>
{
    using type = M16FillGeometry<Variant>;
};

template <typename Problem, int Variant>
inline constexpr bool kM16FixedBStride<M16FillProblem<Problem, Variant>> = true;

template <typename T, typename AccTile>
struct M16TransposedStore : M16NWavesStore<T, AccTile>
{
    CK_TILE_DEVICE static void
    store_tile(const V7UniformTileParams& p, const AccTile& acc, void* smem)
    {
        // The scalar input fallback uses the original (A,B) accumulator layout.
        if(p.a_stride != p.k || p.b_stride != 2048 ||
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) !=
               0)
        {
            M16NWavesStore<T, AccTile>::store_tile(p, acc, smem);
            return;
        }
        // MMAC(B,A) gives 16 adjacent columns to each quarter-wave. No output LDS is used.
        const int lane   = threadIdx.x % 64;
        const int column = p.n_start + (threadIdx.x / 64) * 32 + lane % 16;
        auto* dst        = static_cast<T*>(p.d_ptr);
        static_for<0, 4, 1>{}([&](auto j) {
            const int row = p.m_start + lane / 16 + 4 * j;
            if(row < p.m)
                static_for<0, 2, 1>{}([&](auto n) {
                    dst[static_cast<int64_t>(row) * p.d_stride + column + 16 * n] =
                        v7u_epi_detail::fp32_to<T>(acc.v[n][decltype(j)::value]);
                });
        });
    }
};

enum class M16APlan
{
    Rotate,
    Group,
    Resident
};

template <typename Problem, M16APlan Plan>
struct M16SteadyProblem : Problem
{
};

template <M16APlan Plan>
struct M16SteadyGeometry : M16CompactAGeometry
{
    static constexpr bool kTransposeOutput = true;
    static constexpr index_t kSlots        = Plan == M16APlan::Rotate ? 2 : 8;
    static constexpr index_t kLdsBytes     = kLdsBaseA + kSlots * kLdsBytesA;
    static_assert(kLdsBytes <= 32768 && kLdsBytesB == 8192 && kLdsBytesA == 1024);
};

template <typename P, M16APlan Plan>
struct V7S2A3BGeometryOf<M16NWavesProblem<M16SteadyProblem<P, Plan>>>
{
    using type = M16SteadyGeometry<Plan>;
};

template <typename P, M16APlan Plan>
inline constexpr bool kM16FixedBStride<M16SteadyProblem<P, Plan>> = true;

template <typename P, int Stages, M16APlan Plan>
struct M16SteadySchedule : M16NWavesSchedule<M16SteadyProblem<P, Plan>, Stages>
{
    using Base = M16NWavesSchedule<M16SteadyProblem<P, Plan>, Stages>;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    using typename Base::G;
    static constexpr bool rotate          = Plan == M16APlan::Rotate;
    static constexpr bool resident        = Plan == M16APlan::Resident;
    static constexpr unsigned rows        = resident ? (Stages == 16 ? 8u : 4u) : 16u;
    static constexpr unsigned panel_bytes = rows * 64;
    static_assert(Stages == 16 || Stages == 24);
    static_assert(!resident || Stages * panel_bytes <= G::kSlots * G::kLdsBytesA);

    // One 1 KiB request per wave. In the compact layout each wave reads
    // several adjacent K32 panels instead of loading the padded rows.
    template <int First>
    CK_TILE_DEVICE static void load_a(const Addr& s)
    {
        if constexpr(rotate)
        {
            if(threadIdx.x / 64 != First % 4)
                return;
        }
        constexpr unsigned dest = (First * panel_bytes) % (G::kSlots * G::kLdsBytesA);
        v7u::buffer_load_dwordx4_idxen_lds(s.a_rsrc, s.a_pair, First * 64u, s.m0_a_base + dest);
    }

    template <int Stage>
    CK_TILE_DEVICE static void read(const Addr& s, AOpBank& a, BOpBank& b)
    {
        constexpr unsigned off_a = (Stage * panel_bytes) % (G::kSlots * G::kLdsBytesA);
        constexpr unsigned off_b = (Stage % 3) * G::kLdsBytesB;
        v7k32::read_b<G, off_b>(s.b_rb, b[Stage % 2]);
        Base::template read_a<off_a>(s, a[Stage % 2]);
    }

    template <int I>
    CK_TILE_DEVICE static void step(Addr& s, AccTile& acc, AOpBank& a, BOpBank& b)
    {
        if constexpr(I + 1 < Stages)
            read<I + 1>(s, a, b);
        if constexpr(rotate && I + 2 < Stages)
            load_a<I + 2>(s);
        if constexpr(I + 3 < Stages)
            Base::issue_load_b(s, I + 3, (I % 3) * G::kLdsBytesB);

        // The previous users of slots [I+4,I+7] mod 8 have finished their
        // reads before the preceding barrier. A[I+4] is first read at I+3.
        constexpr bool refill = Plan == M16APlan::Group && I % 4 == 0 && I + 4 < Stages;
        if constexpr(refill)
            load_a<I + 4>(s);
        Base::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(I + 3 < Stages)
        {
            // The current B pair and optional A batch may remain outstanding.
            // The following step waits for that batch before any read can use it.
            v7u::wait_all_buffer_data_arrived<false>(refill ? 3 : 2);
            v7u::wait_all_warp_arrived();
        }
        else if constexpr(I + 2 < Stages)
        {
            v7u::wait_all_buffer_data_arrived<false>(0);
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void* smem)
    {
        if(p.a_stride != p.k || p.b_stride != 2048 ||
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) !=
               0)
        {
            Base::run_tile(p, acc, smem);
            return;
        }
        const unsigned lane = threadIdx.x % 64;
        const unsigned wid  = threadIdx.x / 64;
        Addr s;
        s.n_stages         = Stages;
        s.b_stride_bytes   = 4096;
        s.m0_b_base        = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned row = wid * 4 + lane / 16;
        const unsigned b_k = (row & 3u) + 8u * (row / 4);
        const unsigned col =
            static_cast<unsigned>(p.n_start) + 8 * ((lane & 15u) ^ (4u * (row & 1u)));
        s.b_pair = b_k | (static_cast<uint64_t>(col * 2u) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, 4096u, Stages * 32u * 4096u, false);
        Base::issue_load_b(s, 0, 0);
        __builtin_amdgcn_sched_barrier(0);

        constexpr unsigned pitch = Stages * 64u;
        const unsigned stride    = v7u::fast_srd_stride(pitch);
        const unsigned a_row     = (lane / 4) % rows;
        const unsigned a_kh      = (lane % 4) ^ ((a_row / 2) % 4);
        const unsigned panel     = rotate ? 0u : (wid * 16 + lane / 4) / rows;
        const unsigned offset    = a_row * (pitch - stride) + a_kh * 16 + panel * 64;
        const unsigned index     = a_row < static_cast<unsigned>(p.m) ? a_row : 0xffffffffu;
        s.a_pair                 = index | (static_cast<uint64_t>(offset) << 32);
        s.a_rsrc = v7u::make_buffer_rsrc(p.a_ptr, stride, static_cast<unsigned>(p.m) * pitch, true);
        s.m0_a_base = __builtin_amdgcn_readfirstlane(G::kLdsBaseA + (rotate ? 0u : wid * 1024));
        load_a<0>(s);
        if constexpr(rotate)
            load_a<1>(s);
        if constexpr(resident)
        {
            // The last two waves have no second request for K=768.
            if constexpr(Stages == 16)
                load_a<8>(s);
            else if(wid < 2)
                load_a<16>(s);
        }
        Base::issue_load_b(s, 1, G::kLdsBytesB);
        Base::issue_load_b(s, 2, 2 * G::kLdsBytesB);

        // Unused MMAC rows may read a valid row again. The store tests each
        // output row independently, so no out-of-range address is written.
        const unsigned r = lane % rows;
        s.a_rd[0]        = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u;
        s.b_rb[0] = (lane / 4) * 256u + 16u * ((4u * wid + lane % 4) ^ (4u * ((lane / 4) & 1u)));
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(4);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(2);
        v7u::wait_all_warp_arrived();
        static_for<0, Stages, 1>{}([&](auto i) { step<decltype(i)::value>(s, acc, a, b); });
    }
};
} // namespace ck_tile

namespace {
using Id   = ck_tile::GroupedGemmInstanceId;
using Plan = ck_tile::M16APlan;
using Row  = ck_tile::tensor_layout::gemm::RowMajor;

struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};

// Both precisions use the same four-wave tile and stage plan. The problem's
// element type selects the matrix instruction and the epilogue conversion.
template <typename T>
struct M16Launch
{
    using Problem = typename ck_tile_v7_launch_detail::
        V7ProblemOf<Config, Row, Row, Row, T, T, float, T>::Problem;
    using Compact = ck_tile::M16SingleAWaveProblem<Problem>;

    const ck_tile::GroupedGemmProblem& p;
    void* args;
    std::uint32_t num_cu;
    hipStream_t stream;

    template <typename Schedule, typename Store, bool FixedGroup = false>
    int run() const
    {
        using Pipeline    = ck_tile::Bf16NNMatrixPipeline<Schedule>;
        constexpr int tpg = FixedGroup ? 2048 / Config::N_Tile : 0;
        const auto blocks = FixedGroup
                                ? static_cast<std::uint64_t>(p.group_count) * tpg
                                : v7_small_m_launch::block_id_range(p, num_cu, Config::N_Tile);
        const auto tiles = FixedGroup ? tpg : v7_small_m_launch::tiles_per_group(p, Config::N_Tile);
        return ck_tile_v7_launch_detail::launch_kernel_common<Config,
                                                              Pipeline,
                                                              Store,
                                                              Pipeline::BlockSize,
                                                              tpg,
                                                              FixedGroup,
                                                              0,
                                                              Row,
                                                              Row,
                                                              Row,
                                                              T,
                                                              T,
                                                              float,
                                                              T>(
            args, p.group_count, blocks, tiles, stream);
    }

    template <typename P, int Stages, bool FixedGroup = false>
    int nwaves() const
    {
        using Schedule = ck_tile::M16NWavesSchedule<P, Stages>;
        using Store    = ck_tile::M16NWavesStore<T, typename Schedule::AccTile>;
        return run<Schedule, Store, FixedGroup>();
    }

    template <int Stages, int Variant>
    int fill() const
    {
        using Tagged   = ck_tile::M16FillProblem<Problem, Variant>;
        using Schedule = ck_tile::M16NWavesSchedule<Tagged, Stages>;
        using Store    = ck_tile::M16ShortKStore<T, typename Schedule::AccTile, Stages, true>;
        return run<Schedule, Store>();
    }

    template <int Stages, Plan Mode>
    int steady() const
    {
        using Schedule = ck_tile::M16SteadySchedule<Problem, Stages, Mode>;
        using Store    = ck_tile::M16TransposedStore<T, typename Schedule::AccTile>;
        return run<Schedule, Store>();
    }

    template <int Stages>
    int dispatch_stages(Id id) const
    {
        if(id == ck_tile::Bf16M16PrimeBId || id == Id::fp16_nn_m16_prime_b)
            return fill<Stages, 0>();
        if(id == ck_tile::Bf16M16TripleAId || id == Id::fp16_nn_m16_triple_a)
            return fill<Stages, 1>();
        if(id == ck_tile::Bf16M16RotateAId || id == Id::fp16_nn_m16_rotate_a)
            return steady<Stages, Plan::Rotate>();
        if(id == ck_tile::Bf16M16ResidentAId || id == Id::fp16_nn_m16_resident_a)
        {
            if(p.m.extent <= (Stages == 16 ? 8 : 4))
                return steady<Stages, Plan::Resident>();
            return steady<Stages, Plan::Group>();
        }
        if(id == ck_tile::Bf16M16GroupAId || id == Id::fp16_nn_m16_group_a)
            return steady<Stages, Plan::Group>();
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
    }

    int dispatch(Id id) const
    {
        if(id == ck_tile::Bf16M16NWaveId || id == Id::fp16_nn_m16_nwaves)
            return nwaves<Problem, 0>();
        if(id == ck_tile::Bf16M16FixedGroupId || id == Id::fp16_nn_m16_fixed_group)
            return nwaves<Problem, 24, true>();
        if(id == ck_tile::Bf16M16CompactAId || id == Id::fp16_nn_m16_compact_a)
            return nwaves<Compact, 24, true>();
        if(id == ck_tile::Bf16M16FixedBId || id == Id::fp16_nn_m16_scan_fixed_b_stride)
            return nwaves<ck_tile::M16FixedBStrideProblem<Problem>, 24>();
        if(id == ck_tile::Bf16M16ShortKId || id == Id::fp16_nn_m16_nwaves_k16)
            return nwaves<Problem, 16>();
        if(id == ck_tile::Bf16M16ShortCompactId || id == Id::fp16_nn_m16_compact_k16)
        {
            using Schedule = ck_tile::M16NWavesSchedule<Compact, 16>;
            using Store    = ck_tile::M16ShortKStore<T, typename Schedule::AccTile, 16, false>;
            return run<Schedule, Store>();
        }
        return p.k.extent == 512 ? dispatch_stages<16>(id) : dispatch_stages<24>(id);
    }
};
} // namespace

int launch_w16a16_nn_m16(const ck_tile::GroupedGemmProblem& p,
                         ck_tile::GroupedGemmInstanceId id,
                         void* args,
                         std::uint32_t num_cu,
                         hipStream_t stream)
{
    if(p.data_type == ck_tile::GroupedGemmDataType::fp16)
        return M16Launch<ck_tile::half_t>{p, args, num_cu, stream}.dispatch(id);
    return M16Launch<ck_tile::bf16_t>{p, args, num_cu, stream}.dispatch(id);
}
