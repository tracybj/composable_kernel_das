// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Launcher for the 768-thread DepthU=64 256x256x64 warp-specialized BF16 NN kernel (7050/7051).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_wasp_nn.hpp"
#include "grouped_gemm_v7_swizzle_policy.hpp"

namespace v7_wasp_nn_launch {

using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename Problem, bool ASlc, int SetPrio>
struct GroupedGemmV7WaspNnKernel
{
    using Pipeline = ck_tile::GemmPipelineV7WaspNn<Problem, ASlc, SetPrio>;
    using Epilogue =
        ck_tile::GroupedGemmV7WaspNnStoreEpilogue<ck_tile::bf16_t, typename Pipeline::AccTile>;
    using TransKernelArg = ck_tile::GemmTransKernelArg;

    static constexpr ck_tile::index_t kMPerBlock = ck_tile::V7WaspNnGeometry::kTileM;
    static constexpr ck_tile::index_t kNPerBlock = ck_tile::V7WaspNnGeometry::kTileN;

    CK_TILE_HOST static constexpr auto BlockSize() -> dim3 { return dim3(Pipeline::BlockSize); }

    CK_TILE_HOST_DEVICE static constexpr auto GetSmemSize() -> ck_tile::index_t
    {
        return Pipeline::GetSmemSize();
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* gemm_descs_const,
                                   ck_tile::index_t group_count,
                                   ck_tile::index_t tiles_per_group,
                                   std::uint32_t packed_spec) const
    {
        const auto* const descs = reinterpret_cast<const TransKernelArg*>(
            ck_tile::cast_pointer_to_generic_address_space(gemm_descs_const));
        const ck_tile::index_t block_id = ck_tile::get_block_1d_id();

        ck_tile::index_t group_id   = 0;
        ck_tile::index_t tile_begin = 0;
        if(tiles_per_group > 0)
        {
            group_id   = block_id / tiles_per_group;
            tile_begin = group_id * tiles_per_group;
        }
        else if(group_count <= ck_tile::kGroupedGemmV7ScalarScanMaxGroups)
        {
            for(; group_id < group_count; ++group_id)
            {
                const auto& karg             = descs[group_id].group_karg;
                const ck_tile::index_t m_t   = ck_tile::integer_divide_ceil(karg.M, kMPerBlock);
                const ck_tile::index_t n_t   = ck_tile::integer_divide_ceil(karg.N, kNPerBlock);
                const ck_tile::index_t tiles = m_t * n_t;
                if(block_id < tile_begin + tiles)
                {
                    break;
                }
                tile_begin += tiles;
            }
        }
        else
        {
            // Fallback scalar scan if tiles_per_group == 0 for larger group counts.
            for(; group_id < group_count; ++group_id)
            {
                const auto& karg             = descs[group_id].group_karg;
                const ck_tile::index_t m_t   = ck_tile::integer_divide_ceil(karg.M, kMPerBlock);
                const ck_tile::index_t n_t   = ck_tile::integer_divide_ceil(karg.N, kNPerBlock);
                const ck_tile::index_t tiles = m_t * n_t;
                if(block_id < tile_begin + tiles)
                {
                    break;
                }
                tile_begin += tiles;
            }
        }

        if(group_id >= group_count)
        {
            return;
        }

        const auto& kargs = descs[group_id].group_karg;
        const ck_tile::index_t M0 =
            __builtin_amdgcn_readfirstlane(ck_tile::integer_divide_ceil(kargs.M, kMPerBlock));
        const ck_tile::index_t N0 =
            __builtin_amdgcn_readfirstlane(ck_tile::integer_divide_ceil(kargs.N, kNPerBlock));
        if(kargs.K == 0 || kargs.M <= 0 || (tiles_per_group > 0 && block_id - tile_begin >= M0 * N0))
        {
            return;
        }

        const ck_tile::index_t local_tile = __builtin_amdgcn_readfirstlane(block_id - tile_begin);
        const std::uint32_t spec_u32      = __builtin_amdgcn_readfirstlane(packed_spec);
        const v7_swizzle_launch::V7NnSwizzleSpec spec =
            spec_u32 != 0 ? v7_swizzle_launch::unpack_v7_nn_swizzle_spec(spec_u32)
                          : v7_swizzle_launch::V7NnSwizzleSpec{5, N0, 1};
        const auto mapped = v7_swizzle_launch::map_tile_2d_swizzle(
            local_tile, M0, N0, spec.m01, spec.n01, spec.absorb_rem);
        const ck_tile::index_t iM = __builtin_amdgcn_readfirstlane(mapped.m);
        const ck_tile::index_t iN = __builtin_amdgcn_readfirstlane(mapped.n);

        const auto m_start = __builtin_amdgcn_readfirstlane(iM * kMPerBlock);
        const auto n_start = __builtin_amdgcn_readfirstlane(iN * kNPerBlock);

        ck_tile::V7UniformTileParams tp{};
        tp.a_ptr    = kargs.as_ptr[0];
        tp.b_ptr    = kargs.bs_ptr[0];
        tp.d_ptr    = kargs.e_ptr;
        tp.a_stride = kargs.stride_As[0];
        tp.b_stride = kargs.stride_Bs[0];
        tp.d_stride = kargs.stride_E;
        tp.m        = kargs.M;
        tp.k        = kargs.K;
        tp.m_start  = m_start;
        tp.n_start  = n_start;

        __shared__ char smem[GetSmemSize()];
        typename Pipeline::AccTile acc;
        Pipeline::run_tile(tp, acc, smem);
        Epilogue::store_tile(tp, acc, smem);
    }
};

template <bool ASlc, int SetPrio = 1>
inline int launch(const void* kargs_dev,
                  int group_count,
                  std::uint64_t tile_slots,
                  ck_tile::index_t tiles_per_group,
                  std::uint32_t packed_spec,
                  hipStream_t stream)
{
    using Row    = ck_tile::tensor_layout::gemm::RowMajor;
    using Shape  = ck_tile::TileGemmShape<ck_tile::sequence<256, 256, 64>,
                                          ck_tile::sequence<8, 1, 1>,
                                          ck_tile::sequence<16, 16, 16>>;
    using Traits = ck_tile::TileGemmUniversalTraits<false,
                                                    false,
                                                    false,
                                                    false,
                                                    Row,
                                                    Row,
                                                    Row,
                                                    false,
                                                    false,
                                                    false,
                                                    1,
                                                    false,
                                                    false,
                                                    true,
                                                    true>;
    using Problem =
        ck_tile::UniversalGemmPipelineProblem<ck_tile::bf16_t,
                                              ck_tile::bf16_t,
                                              float,
                                              Shape,
                                              Traits,
                                              ck_tile::GemmPipelineScheduler::Intrawave,
                                              true,
                                              ck_tile::TailNumber::Full,
                                              ck_tile::null_type,
                                              ck_tile::null_type,
                                              false,
                                              2,
                                              2>;
    using Kernel = GroupedGemmV7WaspNnKernel<Problem, ASlc, SetPrio>;

    if(kargs_dev == nullptr || group_count <= 0 || tile_slots == 0 ||
       tile_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()) ||
       tiles_per_group < 0)
    {
        return -1;
    }

    const dim3 grid(static_cast<unsigned>(tile_slots));
    const dim3 block = Kernel::BlockSize();
    const auto kernel = ck_tile::make_kernel<768, 1>(
        Kernel{},
        grid,
        block,
        Kernel::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(kargs_dev),
        group_count,
        tiles_per_group,
        packed_spec);
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}

}   // namespace v7_wasp_nn_launch
