// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include <type_traits>

namespace ck_tile {
// All four waves cover the same 32 rows and disjoint 32-column output stripes.
// The four A slots are filled in pairs, separately from the B ring.
template <typename P, int Depth>
struct M32PanelProblem : P
{
};

template <int Depth>
struct M32PanelGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr bool kTransposeOutput = true;
    static constexpr index_t kBlockM = 32, kWaveTileN = 32, kNTilesPerWave = 2;
    static constexpr index_t kMmacPerStage = 4, kReadsPerStage = 4;
    static constexpr index_t kNumStagesA = 4, kNumStagesB = Depth;
    static constexpr index_t kLdsBytesA = 2048, kLdsBaseB = 0;
    static constexpr index_t kLdsBaseA = Depth * kLdsBytesB;
    static constexpr index_t kLdsBytes = kLdsBaseA + kNumStagesA * kLdsBytesA;
    static_assert(Depth >= 3 && Depth <= 5 && kLdsBytes <= 49152);
};

template <typename P, int Depth>
struct V7S2A3BGeometryOf<M32PanelProblem<P, Depth>>
{
    using type = M32PanelGeometry<Depth>;
};

template <typename P, int Stages, int Depth>
struct M32PanelSchedule : Bf16NNScheduleV7SmallMK32S2A3B<M32PanelProblem<P, Depth>, false, Stages>
{
    using Base = Bf16NNScheduleV7SmallMK32S2A3B<M32PanelProblem<P, Depth>, false, Stages>;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    using typename Base::G;
    static_assert(Stages == 16 || Stages == 24 ||
                  ((Stages == 48 || Stages == 64) && (Depth == 3 || Depth == 4)));

    // Each pair of waves fills one 32 x 32 A panel. All waves issue the
    // same number of requests, so the vmcnt thresholds are wave independent.
    template <int First>
    CK_TILE_DEVICE static void load_pair(const Addr& s)
    {
        static_assert(First % 2 == 0 && First + 1 < Stages);
        Base::issue_load_a(s, First, (First % 4) * G::kLdsBytesA);
    }

    template <int Stage>
    CK_TILE_DEVICE static void read(const Addr& s, AOpBank& a, BOpBank& b)
    {
        constexpr unsigned off_b = (Stage % Depth) * G::kLdsBytesB;
        constexpr unsigned off_a = (Stage % 4) * G::kLdsBytesA;
        v7k32::read_b<G, off_b>(s.b_rb, b[Stage % 2]);
        Base::template read_a<off_a>(s, a[Stage % 2]);
    }

    template <int I, int Left = Stages - I>
    CK_TILE_DEVICE static void step(Addr& s, AccTile& acc, AOpBank& a, BOpBank& b, int start = 0)
    {
        // A[I+3,I+4] reuses the slots of [I-1,I]. The preceding barrier
        // covers the last read of I. B[I+Depth] reuses slot I independently.
        constexpr bool refill = I % 2 == 1 && Left > 3;
        if constexpr(refill)
            Base::issue_load_a(s, start + I + 3, ((I + 3) % 4) * G::kLdsBytesA);
        if constexpr(Left > Depth)
            Base::issue_load_b(s, start + I + Depth, (I % Depth) * G::kLdsBytesB);
        if constexpr(Left > 1)
            read<I + 1>(s, a, b);
        Base::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(Left > 2)
        {
            // Next read is I+2. Leave only younger B panels and the optional
            // new pair outstanding. On drain the tail can contain fewer panels.
            constexpr int tail   = Left - 3;
            constexpr int b_tail = tail < Depth - 2 ? tail : Depth - 2;
            // At depth five, A[I+2] follows B[I+3] on even iterations.
            constexpr int after_a = Left + 1 - Depth;
            constexpr int safe    = after_a < 0 ? 0 : (after_a > 2 ? 2 : after_a);
            constexpr int remain  = I >= 2 && I % 2 == 0 && safe < b_tail ? safe : b_tail;
            v7u::wait_all_buffer_data_arrived<false>(2 * remain + (refill ? 1 : 0));
            v7u::wait_all_warp_arrived();
        }
    }

    template <int N>
    CK_TILE_DEVICE static void run_dense(const V7UniformTileParams& p, AccTile& acc)
    {
        const unsigned lane = threadIdx.x % 64;
        const unsigned wid  = threadIdx.x / 64;
        Addr s;
        s.n_stages = Stages;
        static_assert(N % 128 == 0);
        constexpr unsigned pitchB = N * 2u;
        const unsigned strideB    = v7u::fast_srd_stride(pitchB);
        s.b_stride_bytes          = pitchB;
        s.m0_b_base               = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned row        = wid * 4 + lane / 16;
        const unsigned b_k        = (row & 3u) + 8u * (row / 4);
        const unsigned col =
            static_cast<unsigned>(p.n_start) + 8 * ((lane & 15u) ^ (4u * (row & 1u)));
        const unsigned b_offset = b_k * (pitchB - strideB) + col * 2u;
        s.b_pair                = b_k | (static_cast<uint64_t>(b_offset) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, strideB, Stages * 32u * pitchB, false);
        Base::issue_load_b(s, 0, 0);
        __builtin_amdgcn_sched_barrier(0);

        constexpr unsigned pitch = Stages * 64u;
        const unsigned stride    = v7u::fast_srd_stride(pitch);
        const unsigned a_row     = (wid % 2) * 16 + lane / 4;
        const unsigned a_kh      = (lane % 4) ^ ((a_row / 2) % 4);
        const unsigned offset    = a_row * (pitch - stride) + a_kh * 16 + (wid / 2) * 64;
        s.a_pair                 = a_row | (static_cast<uint64_t>(offset) << 32);
        s.a_rsrc                 = v7u::make_buffer_rsrc(p.a_ptr, stride, 32u * pitch, true);
        s.m0_a_base              = __builtin_amdgcn_readfirstlane(G::kLdsBaseA + wid * 1024);
        load_pair<0>(s);
        Base::issue_load_b(s, 1, G::kLdsBytesB);
        load_pair<2>(s);
        static_for<2, Depth, 1>{}([&](auto i) { Base::issue_load_b(s, i, i * G::kLdsBytesB); });

        const unsigned r = lane % 16;
        s.a_rd[0]        = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u;
        s.a_rd[1]        = s.a_rd[0] + 1024u;
        s.b_rb[0] = (lane / 4) * 256u + 16u * ((4u * wid + lane % 4) ^ (4u * ((lane / 4) & 1u)));
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(2 * (Depth - 1) + 1);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(2 * (Depth - 2) + 1);
        v7u::wait_all_warp_arrived();
        if constexpr(Stages <= 24)
            static_for<0, Stages, 1>{}([&](auto i) { step<decltype(i)::value>(s, acc, a, b); });
        else
        {
            // One complete A/B ring period restores both slots and register
            // parity. Keep at least four steps for the drain. Left=5 means
            // all steady-state refills are live for both supported depths.
            constexpr int cycle = Depth == 3 ? 12 : 4;
            constexpr int main  = (Stages - 4) / cycle * cycle;
#pragma clang loop unroll(disable)
            for(int k = 0; k < main; k += cycle)
            {
                static_for<0, cycle, 1>{}(
                    [&](auto i) { step<decltype(i)::value, 5>(s, acc, a, b, k); });
            }
            static_for<0, Stages - main, 1>{}([&](auto i) {
                constexpr int j = decltype(i)::value;
                step<j, Stages - main - j>(s, acc, a, b, main);
            });
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        static_assert(Stages <= 24);
        run_dense<2048>(p, acc);
    }
};

template <typename AccTile, int Depth>
struct Fp16M32PanelStore
    : GroupedGemmV7SmallMStoreEpilogue<half_t, AccTile, M32PanelGeometry<Depth>>
{
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const AccTile& acc, void*)
    {
        const int lane   = threadIdx.x % 64;
        const int column = p.n_start + (threadIdx.x / 64) * 32 + lane % 16;
        auto* dst        = static_cast<half_t*>(p.d_ptr);
        static_for<0, 2, 1>{}([&](auto m) {
            static_for<0, 4, 1>{}([&](auto j) {
                const int row = p.m_start + lane / 16 + 4 * j + 16 * m;
                static_for<0, 2, 1>{}([&](auto n) {
                    dst[static_cast<int64_t>(row) * p.d_stride + column + 16 * n] =
                        v7u_epi_detail::fp32_to<half_t>(acc.v[2 * m + n][decltype(j)::value]);
                });
            });
        });
    }
};

template <typename T, typename G, typename Acc, int Depth>
using M32Store = std::conditional_t<std::is_same_v<T, half_t>,
                                    Fp16M32PanelStore<Acc, Depth>,
                                    GroupedGemmV7TransposedBf16Epilogue<G, Acc>>;

template <typename P, int Stages, int Depth>
struct M32CheckedSchedule;

// Use paired A transactions, register banks, transposed MMAC order and
// store. The first four waves share one 128-column panel, the fifth owns its
// own 32 columns. Both B halves hold 5 * 1024 bytes in the same LDS slot.
template <typename T, int N, int Depth>
struct M32Columns
{
    static constexpr int Stages = 48;
    static_assert((N == 3072 || N == 4096) && Depth == 4);
    using R = tensor_layout::gemm::RowMajor;
    using C = GemmConfigV7SmallExperiment<1>;
    using Problem =
        typename ck_tile_v7_launch_detail::V7ProblemOf<C, R, R, R, T, T, float, T>::Problem;
    using Checked = M32CheckedSchedule<Problem, Stages, Depth>;
    using Acc     = typename Checked::AccTile;
    using A       = typename Checked::AOpBank;
    using B       = typename Checked::BOpBank;
    struct G : M32PanelGeometry<4>
    {
        static constexpr int kBlockN = 160, kWaves = 5, kThreads = 320;
        static constexpr int kNumStagesB = Depth;
        static constexpr int kLdsBytesB  = kBlockN * 32 * 2;
        static constexpr int kLdsBaseA   = kNumStagesB * kLdsBytesB;
        static constexpr int kLdsBytes   = kLdsBaseA + 4 * kLdsBytesA;
    };
    struct State : Checked::Addr
    {
        unsigned wave;
    };
    static constexpr int kBlockSize = G::kThreads, kMinOccupancy = 1;
    static constexpr int kLdsBytes = G::kLdsBytes;
    static_assert(kLdsBytes == 49152);

    template <int I>
    CK_TILE_DEVICE static void issue_b(const State& s, int stage)
    {
        const unsigned m0 =
            __builtin_amdgcn_readfirstlane(s.m0_b_base + (I % Depth) * G::kLdsBytesB);
        const unsigned off = __builtin_amdgcn_readfirstlane(stage * 32u * N * 2u);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, off, m0);
        v7u::buffer_load_dwordx4_idxen_lds(
            s.b_rsrc, s.b_pair, off + 4u * N * 2u, m0 + G::kLdsBytesB / 2);
    }

    template <int NextB, bool NextA>
    CK_TILE_DEVICE static void publish(const State& s)
    {
        // The fifth wave never loads A. It has one fewer outstanding request
        // than the loaders when a younger pair of A panels is in flight.
        if(NextA && s.wave < 4)
            v7u::wait_all_buffer_data_arrived<false>(2 * NextB + 1);
        else
            v7u::wait_all_buffer_data_arrived<false>(2 * NextB);
        v7u::wait_all_warp_arrived();
    }

    template <int I>
    CK_TILE_DEVICE static void read(const State& s, A& a, B& b)
    {
        v7k32::read_b<G, (I % Depth) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        Checked::template read_a<(I % 4) * G::kLdsBytesA>(s, a[I % 2]);
    }

    template <int I, int Left>
    CK_TILE_DEVICE static void step(const State& s, int start, Acc& acc, A& a, B& b)
    {
        constexpr bool refill = I % 2 == 1 && Left > 3;
        if constexpr(refill)
            if(s.wave < 4)
                Checked::issue_load_a(s, start + I + 3, ((I + 3) % 4) * G::kLdsBytesA);
        if constexpr(Left > Depth)
            issue_b<I>(s, start + I + Depth);
        if constexpr(Left > 1)
            read<I + 1>(s, a, b);
        Checked::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(Left > 2)
        {
            constexpr int tail = Left - 3 < Depth - 2 ? Left - 3 : Depth - 2;
            publish<tail, refill>(s);
        }
    }

    CK_TILE_DEVICE static void dense(const V7UniformTileParams& p, unsigned wid, Acc& acc)
    {
        State s;
        s.wave                     = wid;
        const unsigned lane        = threadIdx.x % 64;
        const unsigned rk          = lane / 4;
        const bool stripe          = wid == 4;
        constexpr unsigned pitch_b = N * 2u;
        const unsigned stride_b    = v7u::fast_srd_stride(pitch_b);
        const unsigned line        = stripe ? rk : 4 * wid + lane / 16;
        const unsigned k           = (line & 3u) + 8u * (line / 4);
        const unsigned swizzle     = (lane % 4) ^ (2u * (rk & 1u));
        const unsigned col =
            p.n_start + (stripe ? 128u + 8u * swizzle : 8u * ((lane & 15u) ^ (4u * (line & 1u))));
        // A partial cluster can leave wave 4 without an output stripe. Keep
        // its load valid and let it participate in every workgroup barrier.
        const unsigned src    = col < N ? col : 0u;
        const unsigned offset = k * (pitch_b - stride_b) + src * 2u;
        s.b_pair              = k | (static_cast<uint64_t>(offset) << 32);
        s.b_rsrc    = v7u::make_buffer_rsrc(p.b_ptr, stride_b, Stages * 32u * pitch_b, false);
        s.m0_b_base = wid * 1024u;
        issue_b<0>(s, 0);
        __builtin_amdgcn_sched_barrier(0);

        constexpr unsigned pitch = Stages * 64u;
        const unsigned stride    = v7u::fast_srd_stride(pitch);
        const unsigned ar        = (wid % 2) * 16 + rk;
        const unsigned kh        = (lane % 4) ^ ((ar / 2) % 4);
        const unsigned ao        = ar * (pitch - stride) + 16 * kh + (wid / 2) * 64;
        s.a_pair                 = ar | (static_cast<uint64_t>(ao) << 32);
        s.a_rsrc                 = v7u::make_buffer_rsrc(p.a_ptr, stride, 32u * pitch, true);
        s.m0_a_base              = G::kLdsBaseA + wid * 1024u;
        if(!stripe)
            Checked::issue_load_a(s, 0, 0);
        issue_b<1>(s, 1);
        if(!stripe)
            Checked::issue_load_a(s, 2, 2 * G::kLdsBytesA);
        static_for<2, Depth, 1>{}([&](auto i) { issue_b<decltype(i)::value>(s, i); });

        const unsigned r = lane % 16;
        s.a_rd[0]        = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u;
        s.a_rd[1]        = s.a_rd[0] + 1024u;
        s.b_rb[0]        = stripe ? 4096u + rk * 64u + 16u * swizzle
                                  : rk * 256u + 16u * ((wid * 4u + lane % 4) ^ (4u * (rk & 1u)));
        A a;
        B b;
        publish<Depth - 1, true>(s);
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        publish<Depth - 2, true>(s);
        // One complete period of both LDS rings preserves register parity.
        constexpr int cycle = Depth;
        constexpr int main  = Stages - cycle;
#pragma clang loop unroll(disable)
        for(int start = 0; start < main; start += cycle)
            static_for<0, cycle, 1>{}(
                [&](auto i) { step<decltype(i)::value, Depth + 1>(s, start, acc, a, b); });
        static_for<0, Stages - main, 1>{}([&](auto i) {
            step<decltype(i)::value, Stages - main - decltype(i)::value>(s, main, acc, a, b);
        });
    }

    template <typename D>
    CK_TILE_DEVICE static void run_tile(const D& d, int tile, int)
    {
        V7UniformTileParams p{d.as_ptr[0],
                              d.bs_ptr[0],
                              d.e_ptr,
                              d.M,
                              d.N,
                              d.K,
                              d.stride_As[0],
                              d.stride_Bs[0],
                              d.stride_E,
                              0,
                              0};
        const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        // Four workgroups cover 640 columns. The main panels start at
        // 0, 128, 256, 384 and wave 4 fills 512, 544, 576, 608.
        // Both the scalar path and the store add wave * 32 to this origin.
        p.n_start       = tile / 4 * 640 + (wave == 4 ? 384 + tile % 4 * 32 : tile % 4 * 128);
        const bool live = p.n_start + wave * 32u < N;
        Acc acc{};
        if(p.a_stride == Stages * 32 && p.b_stride == N &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) ==
               0)
            dense(p, wave, acc);
        else if(live)
            Checked::scalar(p, acc);
        if(live)
            M32Store<T, G, Acc, 4>::store_tile(p, acc, nullptr);
    }
};

template <typename T, int N, int Depth>
int launch_m32_columns(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    constexpr int tpg = (N + 159) / 160;
    return launch_bf16_nn_decode_grid<M32Columns<T, N, Depth>, tpg>(
        args, p.group_count, stream, static_cast<uint64_t>(p.group_count) * tpg, tpg);
}

template <typename P, int Stages, int Depth>
struct M32CheckedSchedule : M32PanelSchedule<P, Stages, Depth>
{
    using Base = M32PanelSchedule<P, Stages, Depth>;
    using typename Base::AccTile;

    template <int N>
    CK_TILE_DEVICE static void checked(const V7UniformTileParams& p, AccTile& acc)
    {
        if(p.a_stride == p.k && p.b_stride == N &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) ==
               0)
        {
            Base::template run_dense<N>(p, acc);
            return;
        }
        scalar(p, acc);
    }

    CK_TILE_DEVICE static void scalar(const V7UniformTileParams& p, AccTile& acc)
    {
        // Each descriptor can have its own pitches or half-aligned subviews.
        // Keep the transposed MMAC order so that the same store handles both paths.
        const int lane = threadIdx.x % 64;
        const int row  = p.m_start + lane % 16;
        const int col  = p.n_start + (threadIdx.x / 64) * 32 + lane % 16;
        const auto* a  = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b  = static_cast<const uint16_t*>(p.b_ptr);
        acc            = {};
        for(int base = 0; base < p.k; base += 16)
        {
            const int k = base + 4 * (lane / 16);
            v7u::vec4_bf16 av[2], bv[2];
            static_for<0, 2, 1>{}([&](auto t) {
                __builtin_memcpy(
                    &av[t], a + static_cast<int64_t>(row + 16 * t) * p.a_stride + k, sizeof(av[t]));
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[t][decltype(j)::value] =
                        b[static_cast<int64_t>(k + j) * p.b_stride + col + 16 * t];
                });
            });
            static_for<0, 2, 1>{}([&](auto m) {
                static_for<0, 2, 1>{}([&](auto n) {
                    acc.v[2 * m + n] =
                        v7u::mmac_w16<typename Base::ADataType>(bv[n], av[m], acc.v[2 * m + n]);
                });
            });
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        static_assert(Stages <= 24);
        checked<2048>(p, acc);
    }
};

template <typename P, int N, int Stages, int Depth>
struct M32LongSchedule : M32CheckedSchedule<P, Stages, Depth>
{
    using Base = M32CheckedSchedule<P, Stages, Depth>;
    CK_TILE_DEVICE static void
    run_tile(const V7UniformTileParams& p, typename Base::AccTile& acc, void*)
    {
        Base::template checked<N>(p, acc);
    }
};
} // namespace ck_tile

namespace {
namespace m32 {
struct Config : GemmConfigV7SmallExperiment<1>
{
    static constexpr ck_tile::index_t M_Tile = 32, M_Warp = 1, N_Warp = 4;
};

template <typename T, int Stages, int Depth>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, std::uint32_t cu, hipStream_t stream)
{
    using Row     = ck_tile::tensor_layout::gemm::RowMajor;
    using Problem = typename ck_tile_v7_launch_detail::
        V7ProblemOf<Config, Row, Row, Row, T, T, float, T>::Problem;
    using Pipeline =
        ck_tile::Bf16NNMatrixPipeline<ck_tile::M32CheckedSchedule<Problem, Stages, Depth>>;
    using Store = ck_tile::M32Store<T, typename Pipeline::G, typename Pipeline::AccTile, Depth>;
    return ck_tile_v7_launch_detail::launch_kernel_common<Config,
                                                          Pipeline,
                                                          Store,
                                                          Pipeline::BlockSize,
                                                          0,
                                                          false,
                                                          0,
                                                          Row,
                                                          Row,
                                                          Row,
                                                          T,
                                                          T,
                                                          float,
                                                          T>(
        args,
        p.group_count,
        v7_small_m_launch::block_id_range(p, cu, Config::N_Tile),
        v7_small_m_launch::tiles_per_group(p, Config::N_Tile),
        stream);
}

template <typename T, int N, int K>
int launch_long(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row     = ck_tile::tensor_layout::gemm::RowMajor;
    using Problem = typename ck_tile_v7_launch_detail::
        V7ProblemOf<Config, Row, Row, Row, T, T, float, T>::Problem;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M32LongSchedule<Problem, N, K / 32, 4>>;
    using Store    = ck_tile::M32Store<T, typename Pipeline::G, typename Pipeline::AccTile, 4>;
    constexpr int tpg = N / 128;
    return ck_tile_v7_launch_detail::launch_kernel_common<Config,
                                                          Pipeline,
                                                          Store,
                                                          Pipeline::BlockSize,
                                                          tpg,
                                                          true,
                                                          0,
                                                          Row,
                                                          Row,
                                                          Row,
                                                          T,
                                                          T,
                                                          float,
                                                          T>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
template <typename T>
int dispatch_m32_panels(const ck_tile::GroupedGemmProblem& p,
                        void* args,
                        std::uint32_t cu,
                        hipStream_t stream)
{
    if(p.k.extent == 1536)
    {
        // Two aligned 128+32 panels per CU at most on the 80-CU target.
        if(static_cast<int64_t>(p.group_count) * p.n.extent == 24576)
        {
            if(p.n.extent == 3072)
                return ck_tile::launch_m32_columns<T, 3072, 4>(p, args, stream);
            if(p.n.extent == 4096)
                return ck_tile::launch_m32_columns<T, 4096, 4>(p, args, stream);
        }
        if(p.n.extent == 3072)
            return launch_long<T, 3072, 1536>(p, args, stream);
        if(p.n.extent == 4096)
            return launch_long<T, 4096, 1536>(p, args, stream);
        return -1;
    }
    if(p.k.extent == 2048)
    {
        if(p.n.extent == 1024)
            return launch_long<T, 1024, 2048>(p, args, stream);
        if(p.n.extent == 6144)
            return launch_long<T, 6144, 2048>(p, args, stream);
        return -1;
    }
    if(p.group_count == 32)
        return launch<T, 24, 4>(p, args, cu, stream);
    return p.k.extent == 512 ? launch<T, 16, 3>(p, args, cu, stream)
                             : launch<T, 24, 3>(p, args, cu, stream);
}
} // namespace m32
} // namespace

namespace ck_tile {
// Four waves compute either a 2x2 grid or four disjoint column stripes.
// Both paths use the same two A panels, three B panels and K32 MMAC order.
template <typename P, int Layout>
struct M64PanelProblem : P
{
};

template <int Layout>
struct M64PanelGeometry : V7SmallMK32S2A3BGeometry
{
    static constexpr index_t kWaveTileM     = Layout == 1 ? 32 : 64;
    static constexpr index_t kWaveTileN     = Layout == 1 ? 64 : 32;
    static constexpr index_t kMTilesPerWave = kWaveTileM / 16;
    static constexpr index_t kNTilesPerWave = kWaveTileN / 16;
    static constexpr index_t kLdsBaseB = 0, kLdsBaseA = 3 * kLdsBytesB;
    static_assert(kLdsBaseA + 2 * kLdsBytesA == 32768);
    static_assert(kMTilesPerWave * kNTilesPerWave == kMmacPerStage);
};

template <typename P, int Layout>
struct V7S2A3BGeometryOf<M64PanelProblem<P, Layout>>
{
    using type = M64PanelGeometry<Layout>;
};

template <typename P, int N, int Stages, int Layout>
struct M64PanelSchedule : Bf16NNScheduleV7SmallMK32S2A3B<M64PanelProblem<P, Layout>, false, Stages>
{
    using Base = Bf16NNScheduleV7SmallMK32S2A3B<M64PanelProblem<P, Layout>, false, Stages>;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    using typename Base::G;
    struct State : Addr
    {
        uint32_t rd[G::kMTilesPerWave];
    };

    struct EarlyState : State
    {
        v7u::vec8_bf16 pending[2];
        unsigned write_a;
    };

    template <int Bank>
    CK_TILE_DEVICE static void fetch_a(EarlyState& s, int panel)
    {
        const unsigned off = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(panel) * 64u);
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 idxen offen"
                     : "=&v"(s.pending[Bank])
                     : "v"(s.a_pair), "s"(s.a_rsrc), "s"(off)
                     : "memory");
    }

    template <int I>
    CK_TILE_DEVICE static void read(const State& s, AOpBank& a, BOpBank& b)
    {
        v7k32::read_b<G, (I % 3) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        v7m128k32::read_a<G, (I % 2) * G::kLdsBytesA>(s.rd, a[I % 2]);
    }

    // The previous barrier releases both slots for I. We have
    // A[I+2] in flight in registers, so it can issue A[I+3] alongside B[I+3].
    template <int I, int Left>
    CK_TILE_DEVICE static void step(EarlyState& s, int start, AccTile& acc, AOpBank& a, BOpBank& b)
    {
        if constexpr(Left >= 4)
            fetch_a<(I + 3) % 2>(s, start + I + 3);
        if constexpr(Left >= 4)
            Base::issue_load_b(s, start + I + 3, (I % 3) * G::kLdsBytesB);
        if constexpr(Left >= 2)
            read<I + 1>(s, a, b);
        Base::mmac_tile(acc, a, b, I % 2);
        if constexpr(Left >= 3)
        {
            // A[I+2] is older than both B[I+2] requests and all three
            // requests of I+3. During drain only the former two remain.
            v7u::wait_all_buffer_data_arrived<false>(Left >= 4 ? 5 : 2);
            asm volatile("ds_write_b128 %0, %1 offset:%2" ::"v"(s.write_a),
                         "v"(s.pending[I % 2]),
                         "n"((I % 2) * G::kLdsBytesA)
                         : "memory");
        }
        if constexpr(Left >= 2)
            v7u::wait_lds_data_arrived<false>(0);
        if constexpr(Left >= 3)
        {
            v7u::wait_all_buffer_data_arrived<false>(Left >= 4 ? 3 : 0);
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_panels(const V7UniformTileParams& p, AccTile& acc)
    {
        static_assert(Stages >= 9 && N % 128 == 0);
        constexpr unsigned cols = G::kBlockN / G::kWaveTileN;
        const unsigned lane     = threadIdx.x % 64;
        const unsigned wid      = threadIdx.x / 64;
        EarlyState s;
        s.b_stride_bytes   = p.b_stride * 2;
        s.m0_b_base        = __builtin_amdgcn_readfirstlane(wid * 1024u);
        const unsigned row = wid * 4 + lane / 16;
        const unsigned b_k = (row & 3u) + 8u * (row / 4);
        const unsigned col =
            static_cast<unsigned>(p.n_start) + 8 * ((lane & 15u) ^ (4u * (row & 1u)));
        const unsigned pitch_b  = s.b_stride_bytes;
        const unsigned stride_b = v7u::fast_srd_stride(pitch_b);
        const unsigned b_off    = b_k * (pitch_b - stride_b) + col * 2u;
        s.b_pair                = b_k | (static_cast<uint64_t>(b_off) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, stride_b, Stages * 32u * pitch_b, false);
        Base::issue_load_b(s, 0, 0);
        __builtin_amdgcn_sched_barrier(0);

        const unsigned pitch  = p.a_stride * 2u;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned a_row  = wid * 16 + lane / 4;
        const unsigned a_kh   = (lane % 4) ^ ((a_row / 2) % 4);
        const unsigned offset = a_row * (pitch - stride) + a_kh * 16;
        s.a_pair              = a_row | (static_cast<uint64_t>(offset) << 32);
        s.a_rsrc              = v7u::make_buffer_rsrc(p.a_ptr, stride, 64u * pitch, true);
        s.m0_a_base           = __builtin_amdgcn_readfirstlane(G::kLdsBaseA + wid * 1024);
        Base::issue_load_a(s, 0, 0);
        Base::issue_load_b(s, 1, G::kLdsBytesB);
        Base::issue_load_a(s, 1, G::kLdsBytesA);
        fetch_a<0>(s, 2);
        s.write_a = G::kLdsBaseA + threadIdx.x * 16u;
        Base::issue_load_b(s, 2, 2 * G::kLdsBytesB);

        const unsigned r = lane % 16;
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            s.rd[m] = G::kLdsBaseA + (wid / cols * G::kWaveTileM + r) * 64u +
                      ((lane / 16) ^ ((r / 2) % 4)) * 16u + m * 1024u;
        });
        static_for<0, G::kNTilesPerWave / 2, 1>{}([&](auto n) {
            const unsigned octet = wid % cols * (G::kWaveTileN / 8) + 4 * n + lane % 4;
            s.b_rb[n]            = (lane / 4) * 256u + 16u * (octet ^ (4u * ((lane / 4) & 1u)));
        });
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(6);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(3);
        v7u::wait_all_warp_arrived();
        constexpr int main = (Stages - 3) / 6 * 6;
#pragma clang loop unroll(disable)
        for(int k = 0; k < main; k += 6)
            static_for<0, 6, 1>{}([&](auto i) { step<decltype(i)::value, 4>(s, k, acc, a, b); });
        static_for<0, Stages - main, 1>{}([&](auto i) {
            step<decltype(i)::value, Stages - main - decltype(i)::value>(s, main, acc, a, b);
        });
    }
};

// Each wave computes 64x32. The first four waves share A with all waves.
// Four K32 panels overlap B and A loads with the preceding MMACs.
template <typename T, int Stages>
struct M64AlignedTile
{
    // Four initial K32 loads and a steady loop in groups of four.
    static_assert(Stages >= 8 && Stages % 4 == 0);
    static constexpr int Waves = 5;
    struct G : M64PanelGeometry<2>
    {
        static constexpr int kWaves = Waves, kBlockN = 32 * Waves;
        static constexpr int kLdsBytesB = 2048 * Waves;
        static constexpr int kLdsBaseA  = 4 * kLdsBytesB;
        static constexpr int kLdsBytes  = kLdsBaseA + 4 * kLdsBytesA;
    };
    using C = GemmConfigV7SmallExperiment<1>;
    using R = tensor_layout::gemm::RowMajor;
    using Problem =
        typename ck_tile_v7_launch_detail::V7ProblemOf<C, R, R, R, T, T, float, T>::Problem;
    using Base = M64PanelSchedule<Problem, 128, Stages, 2>;
    using A    = typename Base::AOpBank;
    using B    = typename Base::BOpBank;
    using Acc  = typename Base::AccTile;
    struct State : Base::State
    {
        unsigned wave, delta;
    };
    static constexpr int kBlockSize    = 64 * Waves;
    static constexpr int kMinOccupancy = 1;
    static constexpr int kLdsBytes     = G::kLdsBytes;
    static_assert(kLdsBytes <= 65536);

    template <int I>
    CK_TILE_DEVICE static void issue(const State& s, int stage)
    {
        constexpr unsigned slot = (I % 4) * G::kLdsBytesB;
        const unsigned addr     = __builtin_amdgcn_readfirstlane(s.m0_b_base + slot);
        const unsigned off      = __builtin_amdgcn_readfirstlane(stage * 32u * s.b_stride_bytes);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, off, addr);
        v7u::buffer_load_dwordx4_idxen_lds(s.b_rsrc, s.b_pair, off + s.delta, addr + Waves * 1024u);
        if(s.wave < 4)
            Base::issue_load_a(s, stage, (I % 4) * G::kLdsBytesA);
    }

    template <int Panels>
    CK_TILE_DEVICE static void publish(const State& s)
    {
        // A full panel is two B transactions everywhere, plus one A on waves 0..3.
        if(Panels == 0 || s.wave < 4)
            v7u::wait_all_buffer_data_arrived<false>(3 * Panels);
        else
            v7u::wait_all_buffer_data_arrived<false>(2 * Panels);
        v7u::wait_all_warp_arrived();
    }

    template <int I>
    CK_TILE_DEVICE static void read(const State& s, A& a, B& b)
    {
        v7k32::read_b<G, (I % 4) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        v7m128k32::read_a<G, (I % 4) * G::kLdsBytesA>(s.rd, a[I % 2]);
    }

    template <int I, bool Drain>
    CK_TILE_DEVICE static void step(const State& s, int stage, Acc& acc, A& a, B& b)
    {
        if constexpr(!Drain || I < 3)
            read<I + 1>(s, a, b);
        if constexpr(!Drain)
            issue<I>(s, stage + I + 4);
        Base::mmac_tile(acc, a, b, I % 2);
        if constexpr(!Drain || I < 3)
            v7u::wait_lds_data_arrived<false>(0);
        if constexpr(!Drain)
            publish<2>(s);
        else if constexpr(I < 2)
            publish<1 - I>(s);
    }

    CK_TILE_DEVICE static void fast(const V7UniformTileParams& p, unsigned wave, Acc& acc)
    {
        State s;
        const unsigned lane   = threadIdx.x % 64;
        s.wave                = wave;
        s.b_stride_bytes      = 2 * p.b_stride;
        const unsigned pitch  = s.b_stride_bytes;
        const unsigned stride = v7u::fast_srd_stride(pitch);
        const unsigned rk     = lane / 4;
        const bool stripe     = wave >= 4;
        // Waves 0..3 load the 128-column panel together. The last wave
        // reads its own 32-column stripe and shares the same A operands.
        const unsigned swizzle = (lane % 4) ^ ((rk & 1u) * 2u);
        const unsigned row     = 4 * wave + lane / 16;
        // The two A operands per lane are K[8*q:8*q+4] and K[8*q+4:8*q+8].
        // Preserve the same interleave when a wave loads its own B stripe.
        const unsigned line = stripe ? rk : row;
        const unsigned k    = (line & 3u) + 8u * (line / 4);
        const unsigned col  = p.n_start + (stripe ? wave * 32u + 8u * swizzle
                                                  : 8u * ((lane & 15u) ^ (4u * (row & 1u))));
        // Redirect inactive columns to a valid vector. Only live stripes issue stores.
        const unsigned src    = col < static_cast<unsigned>(p.n) ? col : 0u;
        const unsigned offset = k * (pitch - stride) + src * 2u;
        s.b_pair              = k | (static_cast<uint64_t>(offset) << 32);
        s.b_rsrc              = v7u::make_buffer_rsrc(p.b_ptr, stride, Stages * 32u * pitch, false);
        s.delta               = __builtin_amdgcn_readfirstlane(4u * pitch);
        s.m0_b_base           = wave * 1024u;
        s.b_rb[0]             = stripe ? wave * 1024u + rk * 64u + 16u * swizzle
                                       : rk * 256u + 16u * ((wave * 4u + lane % 4) ^ (4u * (rk & 1u)));
        const unsigned a_pitch  = Stages * 64u;
        const unsigned a_stride = v7u::fast_srd_stride(a_pitch);
        const unsigned ar       = wave * 16 + lane / 4;
        const unsigned kh       = (lane % 4) ^ ((ar / 2) % 4);
        const unsigned ao       = ar * (a_pitch - a_stride) + 16 * kh;
        s.a_pair                = ar | (static_cast<uint64_t>(ao) << 32);
        s.a_rsrc                = v7u::make_buffer_rsrc(p.a_ptr, a_stride, 64u * a_pitch, true);
        s.m0_a_base             = G::kLdsBaseA + wave * 1024u;
        static_for<0, 4, 1>{}([&](auto i) { issue<decltype(i)::value>(s, i); });
        const unsigned r = lane % 16;
        static_for<0, 4, 1>{}([&](auto m) {
            s.rd[m] = G::kLdsBaseA + r * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u + m * 1024u;
        });
        A a;
        B b;
        publish<3>(s);
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        // Do not reuse slot zero until every wave has read the shared operands.
        // Later slots use the barrier at the end of the preceding step.
        publish<2>(s);
#pragma clang loop unroll(disable)
        for(int stage = 0; stage < Stages - 4; stage += 4)
            static_for<0, 4, 1>{}(
                [&](auto i) { step<decltype(i)::value, false>(s, stage, acc, a, b); });
        static_for<0, 4, 1>{}(
            [&](auto i) { step<decltype(i)::value, true>(s, Stages - 4, acc, a, b); });
        // Retire all shared operands before wave-local stores reuse LDS.
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }

    CK_TILE_DEVICE static void scalar(const V7UniformTileParams& p, int start, Acc& acc)
    {
        const int lane = threadIdx.x % 64;
        const auto* a  = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b  = static_cast<const uint16_t*>(p.b_ptr);
#pragma clang loop unroll(disable)
        for(int t = 0; t < Stages * 32; t += 16)
        {
            const int k = t + 4 * (lane / 16);
            v7u::vec4_bf16 av[4], bv[2];
            static_for<0, 4, 1>{}([&](auto m) {
                __builtin_memcpy(&av[m],
                                 a + static_cast<int64_t>(lane % 16 + 16 * m) * p.a_stride + k,
                                 sizeof(av[m]));
            });
            static_for<0, 2, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[n][decltype(j)::value] =
                        b[static_cast<int64_t>(k + j) * p.b_stride + start + lane % 16 + 16 * n];
                });
            });
            static_for<0, 8, 1>{}(
                [&](auto j) { acc.v[j] = v7u::mmac_w16<T>(av[j / 2], bv[j % 2], acc.v[j]); });
        }
    }

    template <typename D>
    CK_TILE_DEVICE static void run_tile(const D& d, int tile, int)
    {
        V7UniformTileParams p{d.as_ptr[0],
                              d.bs_ptr[0],
                              d.e_ptr,
                              d.M,
                              d.N,
                              d.K,
                              d.stride_As[0],
                              d.stride_Bs[0],
                              d.stride_E,
                              0,
                              0};
        const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        // The original loader and store both add 32*wave to this origin.
        // The first four waves see one shared 128-column panel. The fifth
        // selects its own disjoint 32-column panel in the same group.
        // Each set of four blocks covers 640 columns. The shared panels start
        // at offsets 0, 128, 256, 384. Stripes start at 512, 544, 576, 608.
        // For a partial set, N % 128 == 0 guarantees full main panels. All
        // waves reach the fast-path barriers before inactive stripes exit.
        const int cluster = tile / 4 * 640;
        const int pos     = tile % 4;
        p.n_start         = cluster + (wave == 4 ? 384 + pos * 32 : pos * 128);
        const int first   = p.n_start + static_cast<int>(wave * 32);
        Acc acc{};
        if(p.a_stride == Stages * 32 && p.b_stride == p.n &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) ==
               0)
            fast(p, wave, acc);
        else if(first < p.n)
            scalar(p, first, acc);
        if(first >= p.n)
            return;
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0 &&
           p.d_stride <= 0x7fffffff / 64)
        {
            if constexpr(std::is_same_v<T, half_t>)
                GroupedGemmV7DecodePackedFp16Epilogue<G, Acc, true, false>::store_tile(
                    p, acc, nullptr);
            else
                GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>::store_tile(p, acc, nullptr);
            return;
        }
        const int lane = threadIdx.x % 64;
        auto* out      = static_cast<T*>(p.d_ptr);
        static_for<0, 8, 1>{}([&](auto t) {
            static_for<0, 4, 1>{}([&](auto j) {
                out[static_cast<int64_t>(lane % 16 + (t / 2) * 16) * p.d_stride + first +
                    lane / 16 + (t % 2) * 16 + j * 4] =
                    v7u_epi_detail::fp32_to<T>(acc.v[t][decltype(j)::value]);
            });
        });
    }
};

// K and N are fixed by the public instance guard. The per-group descriptors
// still permit arbitrary pitches and offsets, including two-byte aligned subviews.
template <typename P, int N, int Stages, int Layout>
struct M64CheckedSchedule : M64PanelSchedule<P, N, Stages, Layout>
{
    using Base = M64PanelSchedule<P, N, Stages, Layout>;
    using typename Base::AccTile;
    using typename Base::G;
    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        if(p.a_stride == Stages * 32 && p.b_stride == N &&
           ((reinterpret_cast<uintptr_t>(p.a_ptr) | reinterpret_cast<uintptr_t>(p.b_ptr)) & 15) ==
               0)
        {
            Base::run_panels(p, acc);
            return;
        }
        constexpr int cols = G::kBlockN / G::kWaveTileN;
        const int lane     = threadIdx.x % 64;
        const int wid      = threadIdx.x / 64;
        const int row      = wid / cols * G::kWaveTileM + lane % 16;
        const int col      = p.n_start + wid % cols * G::kWaveTileN + lane % 16;
        const auto* a      = static_cast<const uint16_t*>(p.a_ptr);
        const auto* b      = static_cast<const uint16_t*>(p.b_ptr);
        acc                = {};
#pragma clang loop unroll(disable)
        for(int t = 0; t < Stages * 32; t += 16)
        {
            const int k = t + 4 * (lane / 16);
            v7u::vec4_bf16 av[G::kMTilesPerWave], bv[G::kNTilesPerWave];
            static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
                __builtin_memcpy(
                    &av[m], a + static_cast<int64_t>(row + 16 * m) * p.a_stride + k, sizeof(av[m]));
            });
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    bv[n][decltype(j)::value] =
                        b[static_cast<int64_t>(k + j) * p.b_stride + col + 16 * n];
                });
            });
            static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
                static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                    constexpr int pos = decltype(m)::value * G::kNTilesPerWave + decltype(n)::value;
                    acc.v[pos] = v7u::mmac_w16<typename Base::ADataType>(av[m], bv[n], acc.v[pos]);
                });
            });
        }
    }
};

template <typename T, typename G, typename Acc>
using M64PackedStore = std::conditional_t<std::is_same_v<T, half_t>,
                                          GroupedGemmV7DecodePackedFp16Epilogue<G, Acc, true>,
                                          GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>>;

template <typename T, typename G, typename Acc>
struct M64CheckedStore : M64PackedStore<T, G, Acc>
{
    using Base = M64PackedStore<T, G, Acc>;
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Acc& acc, void* smem)
    {
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
        {
            // The FP16 packed epilogue includes its own LDS barrier.
            if constexpr(std::is_same_v<T, bf16_t>)
            {
                // Reuse LDS only after every wave has retired its input reads.
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            Base::store_tile(p, acc, smem);
            return;
        }
        constexpr int cols = G::kBlockN / G::kWaveTileN;
        const int lane     = threadIdx.x % 64;
        const int wid      = threadIdx.x / 64;
        const int row      = wid / cols * G::kWaveTileM + lane % 16;
        const int col      = p.n_start + wid % cols * G::kWaveTileN + lane / 16;
        auto* out          = static_cast<T*>(p.d_ptr);
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    out[static_cast<int64_t>(row + 16 * m) * p.d_stride + col + n * 16 + j * 4] =
                        v7u_epi_detail::fp32_to<T>(
                            acc.v[m * G::kNTilesPerWave + n][decltype(j)::value]);
                });
            });
        });
    }
};
} // namespace ck_tile

namespace {
namespace m64 {
template <typename T, int K>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using C   = GemmConfigV7SmallExperiment<1>;
    using Problem =
        typename ck_tile_v7_launch_detail::V7ProblemOf<C, Row, Row, Row, T, T, float, T>::Problem;
    using Schedule = ck_tile::M64CheckedSchedule<Problem, 4096, K / 32, 1>;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<Schedule>;
    using Store    = ck_tile::M64CheckedStore<T, typename Pipeline::G, typename Pipeline::AccTile>;
    constexpr int tpg = 4096 / 128;
    return ck_tile_v7_launch_detail::launch_kernel_common<C,
                                                          Pipeline,
                                                          Store,
                                                          Pipeline::BlockSize,
                                                          tpg,
                                                          true,
                                                          0,
                                                          Row,
                                                          Row,
                                                          Row,
                                                          T,
                                                          T,
                                                          float,
                                                          T>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
template <typename T>
int dispatch_m64_early_a(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.k.extent)
    {
    case 1024: return launch<T, 1024>(p, args, stream);
    case 1536: return launch<T, 1536>(p, args, stream);
    case 2048: return launch<T, 2048>(p, args, stream);
    default: return -1;
    }
}

template <typename T, int K>
int launch_columns(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const int tpg = (p.n.extent + 159) / 160;
    return ck_tile::launch_bf16_nn_decode_grid<ck_tile::M64AlignedTile<T, K / 32>>(
        args, p.group_count, stream, static_cast<uint64_t>(p.group_count) * tpg, tpg);
}
template <typename T>
int dispatch_m64_columns(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    switch(p.k.extent)
    {
    case 1536: return launch_columns<T, 1536>(p, args, stream);
    case 3072: return launch_columns<T, 3072>(p, args, stream);
    case 4096: return launch_columns<T, 4096>(p, args, stream);
    default: return -1;
    }
}
} // namespace m64
} // namespace

namespace ck_tile {
// Keep the four A and B panels in separate LDS rings. All eight waves read B
// first, including during startup. Each wave accumulates 32 rows by 64 columns.
template <typename P, int Stages>
struct M128K32Blocks : Bf16NNScheduleV7M128K32S2<P, false, Stages, 8, false, 4>
{
    using Base = Bf16NNScheduleV7M128K32S2<P, false, Stages, 8, false, 4>;
    using typename Base::AccTile;
    using typename Base::Addr;
    using typename Base::AOpBank;
    using typename Base::BOpBank;
    using typename Base::G;
    static constexpr unsigned bBase = 4 * G::kLdsBytesA;
    static_assert(G::kLdsBytes == 65536 && G::kWaves == 8 && G::kMTilesPerWave == 2);
    static_assert(Stages >= 8 && Stages % 4 == 0);

    template <int I>
    CK_TILE_DEVICE static void load_a(const Addr& s, int panel)
    {
        const unsigned off = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(panel) * 64u);
        v7u::buffer_load_dwordx4_idxen_lds(
            s.a_rsrc, s.a_pair[0], off, s.m0_a_base + (I % 4) * G::kLdsBytesA);
    }

    template <int I>
    CK_TILE_DEVICE static void load_b(const Addr& s, int panel)
    {
        const unsigned off =
            __builtin_amdgcn_readfirstlane(static_cast<unsigned>(panel) * 32u * s.b_stride_bytes);
        v7u::buffer_load_dwordx4_idxen_lds(
            s.b_rsrc, s.b_pair, off, s.m0_b_base + (I % 4) * G::kLdsBytesB);
    }

    template <int I>
    CK_TILE_DEVICE static void read(const Addr& s, AOpBank& a, BOpBank& b)
    {
        v7k32::read_b<G, (I % 4) * G::kLdsBytesB>(s.b_rb, b[I % 2]);
        v7m128k32::read_a<G, (I % 4) * G::kLdsBytesA>(s.a_rd, a[I % 2]);
    }

    template <int I, bool Drain>
    CK_TILE_DEVICE static void step(const Addr& s, int start, AccTile& acc, AOpBank& a, BOpBank& b)
    {
        // The previous barrier retired the read of panel I. Reuse its slot for I+4.
        if constexpr(!Drain)
        {
            load_b<I>(s, start + I + 4);
            load_a<I>(s, start + I + 4);
        }
        if constexpr(!Drain || I < 3)
            read<I + 1>(s, a, b);
        Base::mmac_tile(acc, a, b, I % 2);
        v7u::wait_lds_data_arrived<false>(0);
        if constexpr(!Drain || I < 2)
        {
            // Publish I+2. Two newer A/B pairs can stay in flight during steady state.
            v7u::wait_all_buffer_data_arrived<false>(Drain ? (I == 0 ? 2 : 0) : 4);
            v7u::wait_all_warp_arrived();
        }
    }

    CK_TILE_DEVICE static void run_tile(const V7UniformTileParams& p, AccTile& acc, void*)
    {
        const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64;
        Addr s;
        s.m0_b_base            = __builtin_amdgcn_readfirstlane(bBase + wave * 1024u);
        const unsigned pitchB  = p.b_stride * 2u;
        s.b_stride_bytes       = pitchB;
        const unsigned row     = threadIdx.x / 16;
        const unsigned bK      = row % 4 + 8 * ((row % 16) / 4) + 4 * (row / 16);
        const unsigned bCol    = p.n_start + 8u * ((lane % 16) ^ (4u * (row % 2)));
        const unsigned strideB = v7u::fast_srd_stride(pitchB);
        s.b_pair = bK | (static_cast<uint64_t>(bK * (pitchB - strideB) + 2u * bCol) << 32);
        s.b_rsrc = v7u::make_buffer_rsrc(p.b_ptr, strideB, Stages * 32u * pitchB, false);
        load_b<0>(s, 0);
        __builtin_amdgcn_sched_barrier(0);

        const unsigned pitchA = p.a_stride * 2u, strideA = v7u::fast_srd_stride(pitchA);
        s.m0_a_base        = __builtin_amdgcn_readfirstlane(wave * 1024u);
        s.a_rsrc           = v7u::make_buffer_rsrc(p.a_ptr, strideA, 128u * pitchA, true);
        const unsigned ar  = wave * 16 + lane / 4;
        const unsigned off = ar * (pitchA - strideA) + ((lane % 4) ^ ((ar / 2) % 4)) * 16u;
        s.a_pair[0]        = ar | (static_cast<uint64_t>(off) << 32);
        load_a<0>(s, 0);
        static_for<1, 4, 1>{}([&](auto i) {
            load_b<decltype(i)::value>(s, i);
            load_a<decltype(i)::value>(s, i);
        });
        static_for<0, 2, 1>{}([&](auto i) {
            const unsigned r = lane % 16;
            s.a_rd[i] = (wave / 2 * 32 + r) * 64u + ((lane / 16) ^ ((r / 2) % 4)) * 16u + i * 1024u;
            const unsigned octet = (wave % 2) * 8 + 4 * i + lane % 4;
            s.b_rb[i] = bBase + (lane / 4) * 256u + 16u * (octet ^ (4u * ((lane / 4) % 2)));
        });
        AOpBank a;
        BOpBank b;
        acc = {};
        v7u::wait_all_buffer_data_arrived<false>(6);
        v7u::wait_all_warp_arrived();
        read<0>(s, a, b);
        v7u::wait_lds_data_arrived<false>(0);
        v7u::wait_all_buffer_data_arrived<false>(4);
        v7u::wait_all_warp_arrived();
#pragma clang loop unroll(disable)
        for(int k = 0; k < Stages - 4; k += 4)
            static_for<0, 4, 1>{}(
                [&](auto i) { step<decltype(i)::value, false>(s, k, acc, a, b); });
        static_for<0, 4, 1>{}(
            [&](auto i) { step<decltype(i)::value, true>(s, Stages - 4, acc, a, b); });
    }
};

// All waves share the input rings. Finish the final LDS reads before reusing
// their storage for the BF16 vector stores. Descriptors may have padded or
// offset outputs, so only assume 16-byte alignment for the dense store path.
template <typename G, typename Acc>
struct M128K32Store : GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>
{
    using Packed = GroupedGemmV7DecodePackedBf16Epilogue<G, Acc>;
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p, const Acc& acc, void* smem)
    {
        if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
        {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            if(bf16_wave_has_nan<G::kMTilesPerWave * G::kNTilesPerWave>(acc))
                Packed::store_tile(p, acc, smem);
            else
                Packed::template store_tile<false, false>(p, acc, smem);
            return;
        }

        const int lane = threadIdx.x % G::kWaveSize;
        const int wave = threadIdx.x / G::kWaveSize;
        const int row  = p.m_start + wave / 2 * G::kWaveTileM + lane % 16;
        const int col  = p.n_start + wave % 2 * G::kWaveTileN + lane / 16;
        auto* dst      = static_cast<bf16_t*>(p.d_ptr);
        static_for<0, G::kMTilesPerWave, 1>{}([&](auto m) {
            static_for<0, G::kNTilesPerWave, 1>{}([&](auto n) {
                static_for<0, 4, 1>{}([&](auto j) {
                    dst[static_cast<long_index_t>(row + 16 * m) * p.d_stride + col + 16 * n +
                        4 * j] =
                        v7u_epi_detail::fp32_to<bf16_t>(
                            acc.v[m * G::kNTilesPerWave + n][decltype(j)::value]);
                });
            });
        });
    }
};
} // namespace ck_tile

namespace {
namespace m128 {
template <typename T, int N, int K>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using C   = GemmConfigV7SmallExperiment<2, K / 32, 0, 0, 8, false, 4>;
    using P =
        typename ck_tile_v7_launch_detail::V7ProblemOf<C, Row, Row, Row, T, T, float, T>::Problem;
    using Pipeline = ck_tile::Bf16NNMatrixPipeline<ck_tile::M128K32Blocks<P, K / 32>>;
    using G        = typename Pipeline::G;
    using Acc      = typename Pipeline::AccTile;
    using Store =
        std::conditional_t<std::is_same_v<T, ck_tile::half_t>,
                           ck_tile::GroupedGemmV7DecodePackedFp16Epilogue<G, Acc, true, true>,
                           ck_tile::M128K32Store<G, Acc>>;
    constexpr int tpg = N / 128;
    return ck_tile_v7_launch_detail::launch_kernel_common<C,
                                                          Pipeline,
                                                          Store,
                                                          Pipeline::BlockSize,
                                                          tpg,
                                                          true,
                                                          0,
                                                          Row,
                                                          Row,
                                                          Row,
                                                          T,
                                                          T,
                                                          float,
                                                          T>(
        args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}
template <typename T>
int dispatch_m128_k32_blocks(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    if(p.n.extent == 2048 && p.k.extent == 512)
        return launch<T, 2048, 512>(p, args, stream);
    if(p.n.extent == 2048 && p.k.extent == 768)
        return launch<T, 2048, 768>(p, args, stream);
    if(p.n.extent == 3072 && p.k.extent == 1536)
        return launch<T, 3072, 1536>(p, args, stream);
    if(p.n.extent == 4096 && p.k.extent == 1536)
        return launch<T, 4096, 1536>(p, args, stream);
    return -1;
}
} // namespace m128
} // namespace

int launch_w16a16_nn_m32_panels(const ck_tile::GroupedGemmProblem& p,
                                void* args,
                                std::uint32_t cu,
                                hipStream_t stream)
{
    if(p.data_type == ck_tile::GroupedGemmDataType::fp16)
        return m32::dispatch_m32_panels<ck_tile::half_t>(p, args, cu, stream);
    return m32::dispatch_m32_panels<ck_tile::bf16_t>(p, args, cu, stream);
}

int launch_w16a16_nn_m64_early_a(const ck_tile::GroupedGemmProblem& p,
                                 void* args,
                                 hipStream_t stream)
{
    if(p.data_type == ck_tile::GroupedGemmDataType::fp16)
        return m64::dispatch_m64_early_a<ck_tile::half_t>(p, args, stream);
    return m64::dispatch_m64_early_a<ck_tile::bf16_t>(p, args, stream);
}

int launch_w16a16_nn_m64_columns(const ck_tile::GroupedGemmProblem& p,
                                 void* args,
                                 hipStream_t stream)
{
    if(p.data_type == ck_tile::GroupedGemmDataType::fp16)
        return m64::dispatch_m64_columns<ck_tile::half_t>(p, args, stream);
    return m64::dispatch_m64_columns<ck_tile::bf16_t>(p, args, stream);
}

int launch_w16a16_nn_m128_k32_blocks(const ck_tile::GroupedGemmProblem& p,
                                     void* args,
                                     hipStream_t stream)
{
    if(p.data_type == ck_tile::GroupedGemmDataType::fp16)
        return m128::dispatch_m128_k32_blocks<ck_tile::half_t>(p, args, stream);
    return m128::dispatch_m128_k32_blocks<ck_tile::bf16_t>(p, args, stream);
}
