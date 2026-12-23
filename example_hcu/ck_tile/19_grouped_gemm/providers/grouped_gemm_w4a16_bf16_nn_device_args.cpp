// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/group_gemm/dispatch/w4a16_bf16_nn_selector.hpp"
#include "ck_tile/ops/group_gemm/kernel/w4a16_bf16_nn_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_wave_split_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w4a16_bf16_nn_prefill_pipeline.hpp"

namespace {
using Mode = ck_tile::W4A16NNPrefillMode;
template <class Kernel>
int launch_w4a16(const ck_tile_hcu_grouped_gemm_problem_v2& p,
                 const ck_tile_hcu_grouped_gemm_launch_v2& launch)
{
    using G = typename Kernel::G;
    const dim3 grid(static_cast<unsigned>((p.n.extent + G::kBlockN - 1) / G::kBlockN),
                    static_cast<unsigned>((p.m.extent + G::kBlockM - 1) / G::kBlockM),
                    static_cast<unsigned>(p.group_count));
    const auto kernel = ck_tile::make_kernel<G::kThreads, 2>(
        Kernel{},
        grid,
        dim3(G::kThreads),
        G::kLdsBytes,
        static_cast<const ck_tile::GemmTransKernelArg*>(launch.device_args),
        static_cast<const ck_tile_hcu_grouped_gemm_w4a16_scale_v2*>(launch.device_scales));
    ck_tile::launch_kernel(ck_tile::stream_config{static_cast<hipStream_t>(launch.stream)}, kernel);
    return hipPeekAtLastError() == hipSuccess
               ? CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1
               : CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
}

template <class T, int M, int N, Mode Schedule = Mode::Standard>
int launch_prefill(const ck_tile_hcu_grouped_gemm_problem_v2& p,
                   const ck_tile_hcu_grouped_gemm_launch_v2& launch)
{
    using Pipeline = ck_tile::W4A16NNPrefillPipeline<T, M, N, false, Schedule>;
    using G        = typename Pipeline::G;
    using Store    = std::conditional_t<G::kPairedColumns,
                                        ck_tile::W4A16NNDecodeEpilogue<T, G, true>,
                                        ck_tile::W4A16NNEpilogue<T, G, true>>;
    return launch_w4a16<ck_tile::W4A16NNKernel<T, Pipeline, Store>>(p, launch);
}

template <class T, int M, int N, Mode Schedule = Mode::Standard>
int launch_tail(const ck_tile_hcu_grouped_gemm_problem_v2& p,
                const ck_tile_hcu_grouped_gemm_launch_v2& launch)
{
    using Pipe  = ck_tile::W4A16NNPrefillPipeline<T, M, N, true, Schedule>;
    using Store = ck_tile::W4A16NNEpilogue<T, typename Pipe::G>;
    return launch_w4a16<ck_tile::W4A16NNKernel<T, Pipe, Store>>(p, launch);
}

template <class T, int Rows, int Split, bool Compact = false>
int launch_split(const ck_tile_hcu_grouped_gemm_problem_v2& p,
                 const ck_tile_hcu_grouped_gemm_launch_v2& launch)
{
    using Pipeline = ck_tile::W4A16NNWaveSplitPipeline<T, Rows, Split, Compact>;
    return launch_w4a16<ck_tile::W4A16NNKernel<T, Pipeline, typename Pipeline::Store>>(p, launch);
}

template <class T>
int run_w4a16(const ck_tile_hcu_grouped_gemm_problem_v2& p,
              const ck_tile_hcu_grouped_gemm_launch_v2& launch,
              unsigned block_m,
              unsigned block_n,
              unsigned block_k)
{
    if(block_m == 16 && block_n == 64)
        return launch_split<T, 1, 4>(p, launch);
    if(block_m == 16 && block_n == 128)
        return launch_split<T, 1, 2>(p, launch);
    if(block_m == 32 && block_n == 128)
    {
        if(p.k.extent <= 2048)
            return launch_split<T, 2, 2, true>(p, launch);
        return launch_split<T, 2, 2>(p, launch);
    }
    if(block_m == 64 && block_k == 16)
    {
        const bool full = p.n.extent % block_n == 0 && p.k.extent % 64 == 0;
        if(block_n == 128)
        {
            if(!full)
                return launch_tail<T, 64, 128>(p, launch);
            if(p.group_count * (p.n.extent / 128) == 256)
                return launch_prefill<T, 64, 128, Mode::Interleaved>(p, launch);
            return launch_prefill<T, 64, 128>(p, launch);
        }
        return full ? launch_prefill<T, 64, 256>(p, launch) : launch_tail<T, 64, 256>(p, launch);
    }
    if(block_m == 128 && block_n == 256)
    {
        const bool full = p.n.extent % 256 == 0 && p.k.extent % 64 == 0;
        if(ck_tile::w4a16_bf16_nn::use_eight_waves(p))
        {
            if(!full)
                return launch_tail<T, 128, 256, Mode::EightWave>(p, launch);
            return launch_prefill<T, 128, 256, Mode::EightWavePaired>(p, launch);
        }
        return full ? launch_prefill<T, 128, 256>(p, launch) : launch_tail<T, 128, 256>(p, launch);
    }
    if(block_m == 256)
        return launch_prefill<T, 256, 256>(p, launch);
    if(block_m == 128)
        return launch_prefill<T, 128, 128>(p, launch);
    using Small       = ck_tile::W4A16NNDecodePipeline<T, 1>;
    using Medium      = ck_tile::W4A16NNDecodePipeline<T, 2>;
    using SmallStore  = ck_tile::W4A16NNDecodeEpilogue<T, typename Small::G>;
    using MediumStore = ck_tile::W4A16NNDecodeEpilogue<T, typename Medium::G>;
    if(block_m == 16)
        return launch_w4a16<ck_tile::W4A16NNKernel<T, Small, SmallStore>>(p, launch);
    if(block_m == 32)
        return launch_w4a16<ck_tile::W4A16NNKernel<T, Medium, MediumStore>>(p, launch);
    return launch_w4a16<ck_tile::W4A16NNKernel<T>>(p, launch);
}
} // namespace

extern "C" int
ck_tile_hcu_grouped_gemm_w4a16_bf16_nn_run(const ck_tile_hcu_grouped_gemm_problem_v2* p,
                                           const ck_tile_hcu_grouped_gemm_launch_v2* launch,
                                           unsigned block_m,
                                           unsigned block_n,
                                           unsigned block_k)
{
    return run_w4a16<ck_tile::bf16_t>(*p, *launch, block_m, block_n, block_k);
}
