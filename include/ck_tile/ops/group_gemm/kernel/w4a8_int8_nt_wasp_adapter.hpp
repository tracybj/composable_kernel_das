// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/epilogue/w4a8_int8_nt_epilogue.hpp"
#include "ck_tile/ops/group_gemm/kernel/w8a8_int8_nt_wasp_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"

namespace ck_tile {

template <int Rows,
          int Batch,
          int Waves,
          bool MaskRows_        = false,
          int KTeams            = 1,
          bool WidePackedB      = false,
          bool BatchKHalfReads  = false,
          bool MaskPackedNTail  = false,
          bool PipelineKTail    = false,
          int PackedAReadBatch  = 0,
          bool WideB512         = false,
          int ProdWavesOverride = 0,
          bool DeepPackedTail   = false>
struct W4WaspProblem : GroupedInt8NtWaspCoreProblem<Rows,
                                                      false,
                                                      Waves,
                                                      4,
                                                      Batch,
                                                      true,
                                                      true,
                                                      0,
                                                      false,
                                                      int8_nt_b_address::ByteOffset,
                                                      Waves,
                                                      true>
{
    static constexpr bool MaskRows  = MaskRows_;
    static constexpr bool PackBf16  = false;
    static constexpr bool MaskNTail = MaskPackedNTail;
    using Base                      = GroupedInt8NtWaspCoreProblem<Rows,
                                                                    false,
                                                                    Waves,
                                                                    4,
                                                                    Batch,
                                                                    true,
                                                                    true,
                                                                    0,
                                                                    false,
                                                                    int8_nt_b_address::ByteOffset,
                                                                    Waves,
                                                                    true>;
    static constexpr index_t ProducerWaves =
        ProdWavesOverride > 0 ? ProdWavesOverride : Base::ProducerWaves;
    static constexpr int Threads = KTeams * 64 * (ProducerWaves + Waves);
    using Pipeline               = GroupedInt8NtWaspPipeline<typename Base::PipelineProblem,
                                                             GemmPipelineAgBgCrCompV4DefaultPolicy,
                                                             Waves,
                                                             Batch,
                                                             true,
                                                             true,
                                                             0,
                                                             false,
                                                             int8_nt_b_address::ByteOffset,
                                                             true,
                                                             false,
                                                             false,
                                                             false,
                                                             true,
                                                             KTeams,
                                                             WidePackedB,
                                                             BatchKHalfReads,
                                                             MaskPackedNTail,
                                                             PipelineKTail,
                                                             PackedAReadBatch,
                                                             WideB512,
                                                             ProdWavesOverride,
                                                             DeepPackedTail>;
};

template <class Problem>
struct W4WaspPackedOutput : Problem
{
    static constexpr bool PackBf16 = true;
};

template <class Problem>
struct W4WaspReverseOddG : Problem
{
    static constexpr bool ReverseOddGroup = true;
};

template <int Rows, int Waves, int KTeams, int ReadBatch>
using W4WaspBatchedA = W4WaspPackedOutput<
    W4WaspProblem<Rows, Rows == 16 ? 1 : 2, Waves, false, KTeams, true, false, false, false, ReadBatch>>;

template <int Rows,
          int Waves,
          int KTeams,
          int ReadBatch,
          bool MaskNTail = false,
          bool PipeKTail = false>
using W4WaspBatchedAFlex = W4WaspPackedOutput<W4WaspProblem<Rows,
                                                           Rows == 16 ? 1 : 2,
                                                           Waves,
                                                           false,
                                                           KTeams,
                                                           true,
                                                           false,
                                                           MaskNTail,
                                                           PipeKTail,
                                                           ReadBatch>>;

template <int Rows, int Batch, int Waves>
using W4WaspPackedKTail =
    W4WaspPackedOutput<W4WaspProblem<Rows, Batch, Waves, false, 1, true, false, true, true>>;

using W4WaspShortPrefill = W4WaspPackedOutput<W4WaspProblem<128, 2, 8, false, 1, true>>;

template <int Rows, int Prod, int Waves, bool ReverseOdd = false>
using W4WaspWideB512Rows = std::conditional_t<
    ReverseOdd,
    W4WaspReverseOddG<
        W4WaspPackedOutput<W4WaspProblem<Rows, Prod, Waves, false, 1, true, false, false, false, 0, true>>>,
    W4WaspPackedOutput<
        W4WaspProblem<Rows, Prod, Waves, false, 1, true, false, false, false, 0, true>>>;

template <int Waves, bool ReverseOdd = false>
using W4WaspWideB512 = W4WaspWideB512Rows<128, 2, Waves, ReverseOdd>;

template <class Problem, int K>
struct W4WaspFixedK : Problem
{
    struct Pipeline : Problem::Pipeline
    {
        using Base = typename Problem::Pipeline;
        static_assert(K % Base::kStageK == 0);

        CK_TILE_DEVICE void run_raw_into(const int8_t* a,
                                         index_t a_pitch,
                                         index_t valid_m,
                                         const int8_t* b,
                                         index_t b_pitch,
                                         index_t n,
                                         index_t n_origin,
                                         index_t,
                                         typename Base::AccTile& acc,
                                         void* lds) const
        {
            Base::run_raw_into(
                a, a_pitch, valid_m, b, b_pitch, n, n_origin, K / Base::kStageK, acc, lds);
        }
    };
};

template <class Problem>
struct W4WaspFixedKValue : std::integral_constant<int, 0>
{
};

template <class Problem, int K>
struct W4WaspFixedKValue<W4WaspFixedK<Problem, K>> : std::integral_constant<int, K>
{
};

template <class C, class P, bool VectorEpilogue>
struct W4WaspEpilogue
{
    CK_TILE_DEVICE void operator()(const UniversalGemmKernelArgs<>& arg,
                                   int mb,
                                   int nb,
                                   const typename P::Pipeline::AccTile& acc,
                                   W4a8ScaleArgs scales) const
    {
        const int lane = get_lane_id();
        const int wave = get_warp_id();
        if(wave < P::ProducerWaves)
            return;
        const int n            = nb + (wave - P::ProducerWaves) * 32 + (lane / 16) * 4;
        const bool full_stripe = !P::MaskNTail || n + 16 < arg.N;
        float sb[2][4]{};
        const bool load_scale_vectors = VectorEpilogue && scales.b && scales.b_stride == 1 &&
                                        (reinterpret_cast<uintptr_t>(scales.b) & 15u) == 0;
        if(load_scale_vectors)
        {
            __builtin_memcpy(sb[0], __builtin_assume_aligned(scales.b + n, 16), sizeof(sb[0]));
            if(full_stripe)
                __builtin_memcpy(
                    sb[1], __builtin_assume_aligned(scales.b + n + 16, 16), sizeof(sb[1]));
        }
        else
        {
            #pragma unroll
            for(int j = 0; j < 2; ++j)
                #pragma unroll
                for(int col = 0; col < 4; ++col)
                    sb[j][col] = scales.b && (j == 0 || full_stripe)
                                     ? scales.b[int64_t(n + j * 16 + col) * scales.b_stride]
                                     : 1.0f;
        }
        #pragma unroll
        for(int i = 0; i < P::BM / 16; ++i)
        {
            const int row        = mb + (lane & 15) + i * 16;
            const bool valid_row = !P::MaskRows || row < arg.M;
            const float sa =
                valid_row && scales.a ? scales.a[int64_t(row) * scales.a_stride] : 1.0f;
            auto* row_ptr = static_cast<C*>(arg.e_ptr) + int64_t(valid_row ? row : 0) * arg.stride_E + n;
            #pragma unroll
            for(int j = 0; j < 2; ++j)
            {
                if(j == 1 && !full_stripe)
                    continue;
                const auto v = acc.v[i * 2 + j];
                int r0 = v[0], r1 = v[1], r2 = v[2], r3 = v[3];
                transpose_mmac_4x4(lane, lane / 16, r0, r1, r2, r3);
                if(!valid_row)
                    continue;
                auto* dst = __builtin_assume_aligned(row_ptr + j * 16, 8);
                if constexpr(VectorEpilogue)
                    w4a8_store_mmac_packed<C, P::PackBf16>(dst, r0, r1, r2, r3, sa, sb[j]);
                else
                {
                    const C out[] = {w4a8_dequantize<C>(r0, sa, sb[j][0]),
                                     w4a8_dequantize<C>(r1, sa, sb[j][1]),
                                     w4a8_dequantize<C>(r2, sa, sb[j][2]),
                                     w4a8_dequantize<C>(r3, sa, sb[j][3])};
                    __builtin_memcpy(dst, &out, sizeof(out));
                }
            }
        }
    }
};

template <typename P>
CK_TILE_DEVICE void w4a8_accumulate_wasp_tail(const UniversalGemmKernelArgs<>& arg,
                                              int mb,
                                              int nb,
                                              typename P::Pipeline::AccTile& acc)
{
    constexpr int SharedK = 128;
    const int lane        = get_lane_id();
    const int wave        = get_warp_id() - P::ProducerWaves;
    const int fragment_k  = lane / W4a8Mmac::kAMLane * W4a8Mmac::kABKPerLane;
    const int col         = nb + wave * 32 + lane % W4a8Mmac::kBNLane;
    const auto* a         = static_cast<const int8_t*>(arg.as_ptr[0]);
    const auto* b         = static_cast<const uint8_t*>(arg.bs_ptr[0]);
    const auto* first_b   = b + int64_t{col} * arg.stride_Bs[0] + fragment_k / 2;
    const bool full_stripe = !P::MaskNTail || col + W4a8Mmac::kN < arg.N;
    for(int k = arg.K / SharedK * SharedK; k < arg.K; k += W4a8Mmac::kK)
    {
        const bool valid_k  = k + fragment_k < arg.K;
        uint32_t packed[2]{};
        if(valid_k)
        {
            __builtin_memcpy(&packed[0], __builtin_assume_aligned(first_b + k / 2, 4), 4);
            if(full_stripe)
            {
                const auto* second_b = first_b + int64_t{W4a8Mmac::kN} * arg.stride_Bs[0];
                __builtin_memcpy(&packed[1], __builtin_assume_aligned(second_b + k / 2, 4), 4);
            }
        }
        const auto b0 = w4a8_unpack_nibble_pair(packed[0]);
        const auto b1 = w4a8_unpack_nibble_pair(packed[1]);
        #pragma unroll
        for(int i = 0; i < P::Pipeline::AccTile::kMIters; ++i)
        {
            const int row = mb + i * W4a8Mmac::kM + lane % W4a8Mmac::kAMLane;
            W4a8Mmac::AVecType av{};
            if(valid_k && (!P::MaskRows || row < arg.M))
            {
                const auto* src = a + int64_t{row} * arg.stride_As[0] + k + fragment_k;
                __builtin_memcpy(&av, __builtin_assume_aligned(src, 8), sizeof(av));
            }
            W4a8Mmac{}(acc.v[i * 2], av, b0);
            W4a8Mmac{}(acc.v[i * 2 + 1], av, b1);
        }
    }
}

template <typename C, typename P, bool VectorEpilogue, bool AllowPackedTail>
__global__ __launch_bounds__(P::Threads) void grouped_w4a8_nt_wasp_kernel(
    const W4a8KernelArgs* args, const W4a8ScaleArgs* scales, int n, int k)
{
    const auto& arg = args[blockIdx.z].group_karg;
    if(arg.N != n || arg.K != k)
        return;
    const auto& scale = scales[blockIdx.z];
    using Kernel      = GroupedInt8NtWaspKernel<P, std::is_same_v<C, bf16_t>>;
    Kernel::template run_tile<false, P::MaskRows, AllowPackedTail>(
        args,
        [&scale](const auto&, const auto& a, int mb, int nb, int8_t*) {
            constexpr int FallbackM = W4a8Mmac::kM;
            constexpr int FallbackN = 2 * W4a8Mmac::kN;
            constexpr int NumWaves  = P::Threads / W4a8WaveSize;
            const int tiles_m       = (min(P::BM, a.M - mb) - 1) / FallbackM + 1;
            const int tiles_n       = (min(P::BN, a.N - nb) - 1) / FallbackN + 1;
            const int lane          = get_lane_id();
            for(int t = get_warp_id(); t < tiles_m * tiles_n; t += NumWaves)
                w4a8_compute_tile<C, 1, 2, false, true>(
                    a, scale, mb + (t / tiles_n) * FallbackM, nb + (t % tiles_n) * FallbackN, lane);
        },
        [&scale](const auto& original, const auto&, int mb, int nb, auto& acc, int8_t*) {
            if constexpr(P::Pipeline::KTeamCount > 1)
                if(get_warp_id() >= P::Pipeline::kNumWavesTotal)
                    return;
            if constexpr(AllowPackedTail && !P::Pipeline::HasPipelineKTail)
                w4a8_accumulate_wasp_tail<P>(original, mb, nb, acc);
            W4WaspEpilogue<C, P, VectorEpilogue>{}(original, mb, nb, acc, scale);
        });
}

} // namespace ck_tile
