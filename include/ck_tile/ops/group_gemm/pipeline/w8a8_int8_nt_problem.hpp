// SPDX-License-Identifier: MIT
#pragma once
#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_attribute_mmac_impl.hpp"
#include <type_traits>
namespace ck_tile {
template <index_t BM_,
          index_t BN_,
          index_t BK_        = 64,
          index_t WM_        = 2,
          index_t WN_        = 2,
          bool MFirst_       = false,
          bool Aligned_      = false,
          bool Peeled_       = false,
          bool BatchedEpi_   = false,
          index_t MinBlocks_ = 1,
          bool CopyArg_      = false,
          index_t MGroup_    = 0,
          typename InDataType_ = int8_t,
          bool DirectLds_    = false,
          bool VPrefLds_     = false,
          bool SlcB_         = false>
struct GroupedInt8NtTileProblem
{
    using ADataType = InDataType_;
    using BDataType = InDataType_;
    using AccDataType =
        std::conditional_t<std::is_same_v<InDataType_, int8_t>, int32_t, float>;
    using Mmac = std::conditional_t<
        std::is_same_v<InDataType_, int8_t>,
        WarpGemmAttributeMmacImplI8I8I32M16N16K32,
        std::conditional_t<std::is_same_v<InDataType_, fp8_t>,
                           WarpGemmAttributeMmacImpl_f32_16x16x32_fp8_fp8,
                           WarpGemmAttributeMmacImpl_f32_16x16x32_bf8_bf8>>;
    using AccCopyVector = ext_vector_t<AccDataType, 4>;
    using CopyVector                          = ext_vector_t<int32_t, 4>;
    static constexpr index_t WaveSize         = 64;
    static constexpr index_t MmacRows         = Mmac::kM;
    static constexpr index_t MmacCols         = Mmac::kN;
    static constexpr index_t MmacK            = Mmac::kK;
    static constexpr index_t MmacInputBytes   = sizeof(typename Mmac::AVecType);
    static constexpr index_t InputVectorBytes = sizeof(CopyVector);
    static constexpr index_t AccElements      = vector_traits<typename Mmac::CVecType>::vector_size;
    static constexpr index_t BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_;
    static constexpr bool MFirst     = MFirst_;
    static constexpr bool Aligned    = Aligned_;
    static constexpr bool Peeled     = Peeled_;
    static constexpr bool BatchedEpi = BatchedEpi_, CopyArg = CopyArg_;
    static constexpr index_t MinBlocks = MinBlocks_, MGroup = MGroup_;
    static constexpr bool DirectLds    = DirectLds_;
    static constexpr bool VPrefLds     = VPrefLds_;
    static constexpr bool SlcB         = SlcB_;
    static_assert(!(DirectLds && VPrefLds), "DirectLds and VPrefLds are mutually exclusive");
    static_assert(BK == 64 || BK == 128 || BK == 256 || BK == 512,
                  "Supported packed K tiles: 64/128/256/512");
    static constexpr index_t Threads = WM * WN * WaveSize, MR = BM / (WM * MmacRows),
                             NR = BN / (WN * MmacCols);
    static_assert(BM % (WM * MmacRows) == 0 && BN % (WN * MmacCols) == 0 && BK % MmacK == 0);
    static_assert(!(DirectLds || VPrefLds) ||
                  (Threads % WaveSize == 0 && (BM * BK) % (Threads * InputVectorBytes) == 0 &&
                   (BN * BK) % (Threads * InputVectorBytes) == 0 &&
                   (BK % (2 * MmacK)) == 0));
};
} // namespace ck_tile
