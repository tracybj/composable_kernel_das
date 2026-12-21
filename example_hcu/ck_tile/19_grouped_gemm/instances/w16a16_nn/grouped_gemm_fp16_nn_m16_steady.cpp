// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_fp16_nn_m16_fill.hpp"

namespace ck_tile {
enum class Fp16M16APlan { Rotate, Group, Resident };

template <typename Problem, Fp16M16APlan Plan>
struct Fp16M16SteadyProblem : Problem {};

template <Fp16M16APlan Plan>
struct Fp16M16SteadyGeometry : Fp16M16CompactAGeometry
{
    static constexpr bool kTransposeOutput = true;
    static constexpr index_t kSlots = Plan == Fp16M16APlan::Rotate ? 2 : 8;
    static constexpr index_t kLdsBytes = kLdsBaseA + kSlots * kLdsBytesA;
    static_assert(kLdsBytes <= 32768 && kLdsBytesB == 8192 && kLdsBytesA == 1024);
};

template <typename P, Fp16M16APlan Plan>
struct V7S2A3BGeometryOf<Fp16M16NWavesProblem<Fp16M16SteadyProblem<P, Plan>>>
{
    using type = Fp16M16SteadyGeometry<Plan>;
};

template <typename P, Fp16M16APlan Plan>
inline constexpr bool kFp16M16FixedBStride<Fp16M16SteadyProblem<P, Plan>> = true;

template <typename P, int Stages, Fp16M16APlan Plan>
struct Fp16M16SteadySchedule : Fp16M16NWavesSchedule<Fp16M16SteadyProblem<P, Plan>, Stages>
{
    using Base = Fp16M16NWavesSchedule<Fp16M16SteadyProblem<P, Plan>, Stages>;
    using typename Base::G;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    static constexpr bool rotate = Plan == Fp16M16APlan::Rotate;
    static constexpr bool resident = Plan == Fp16M16APlan::Resident;
    static constexpr unsigned rows = resident ? (Stages == 16 ? 8u : 4u) : 16u;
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
        constexpr bool refill = Plan == Fp16M16APlan::Group && I % 4 == 0 && I + 4 < Stages;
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
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) != 0)
        {
            Base::run_tile(p, acc, smem);
            return;
        }
        const unsigned lane = threadIdx.x % 64;
        const unsigned wid = threadIdx.x / 64;
        Addr s;
        s.n_stages = Stages;
        s.b_stride_bytes = 4096;
        s.m0_b_base = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned row = wid * 4 + lane / 16;
        const unsigned b_k = (row & 3u) + 8u * (row / 4);
        const unsigned col = static_cast<unsigned>(p.n_start) + 8 * ((lane & 15u) ^ (4u * (row & 1u)));
        s.b_pair = b_k | (static_cast<uint64_t>(col * 2u) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, 4096u, Stages * 32u * 4096u, false);
        Base::issue_load_b(s, 0, 0);
        __builtin_amdgcn_sched_barrier(0);

        constexpr unsigned pitch = Stages * 64u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned a_row = (lane / 4) % rows;
        const unsigned a_kh = (lane % 4) ^ ((a_row / 2) % 4);
        const unsigned panel = rotate ? 0u : (wid * 16 + lane / 4) / rows;
        const unsigned offset = a_row * (pitch - stride) + a_kh * 16 + panel * 64;
        const unsigned index = a_row < static_cast<unsigned>(p.m) ? a_row : 0xffffffffu;
        s.a_pair = index | (static_cast<uint64_t>(offset) << 32);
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
        s.a_rd[0] = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u;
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
using Plan = ck_tile::Fp16M16APlan;
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 16, M_Warp = 1, N_Warp = 4;
};

template <int Stages, Plan Mode>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t num_cu, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Half = ck_tile::half_t;
    using Problem = ck_tile_v7_launch_detail::V7ProblemOf<Config, Row, Row, Row, Half, Half, float, Half>::Problem;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::Fp16M16SteadySchedule<Problem, Stages, Mode>>;
    using Store = ck_tile::Fp16M16TransposedStore<typename Pipeline::AccTile>;
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipeline, Store, Pipeline::BlockSize, 0, false, 0, Row, Row, Row, Half, Half, float, Half>(
        args, p.group_count, v7_small_m_launch::block_id_range(p, num_cu, Config::N_Tile),
        v7_small_m_launch::tiles_per_group(p, Config::N_Tile), stream);
}

template <int Stages>
int dispatch(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
             void* args, std::uint32_t num_cu, hipStream_t stream)
{
    using Id = ck_tile::GroupedGemmInstanceId;
    if(id == Id::fp16_nn_m16_rotate_a)
        return launch<Stages, Plan::Rotate>(p, args, num_cu, stream);
    if(id == Id::fp16_nn_m16_resident_a && p.m.extent <= (Stages == 16 ? 8 : 4))
        return launch<Stages, Plan::Resident>(p, args, num_cu, stream);
    return launch<Stages, Plan::Group>(p, args, num_cu, stream);
}
} // namespace

int launch_fp16_nn_m16_steady(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                              void* args, std::uint32_t num_cu, hipStream_t stream)
{
    return p.k.extent == 512 ? dispatch<16>(p, id, args, num_cu, stream)
                             : dispatch<24>(p, id, args, num_cu, stream);
}
