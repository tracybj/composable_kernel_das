// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_problem.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_pipeline.hpp"

namespace ck_tile {

namespace int8_nt_b_address {
enum Mode
{
    IndexedRecord = 0, // idxen/offen with a record index and an in-record byte offset.
    ByteOffset    = 1, // offen with the complete byte offset in a VGPR.
};
} // namespace int8_nt_b_address

// -----------------------------------------------------------------------------
// 1. Core Parameterized WASP Problem (supports BM=32/64/128/256, BN=32*ConsumerWaves)
// -----------------------------------------------------------------------------
// Group_ clusters M tiles in CTA traversal. Split_ is the number of consumer
// waves and must equal ConsumerWaves_. Batch_ is the number of A fragments
// read together. RecordCap_ selects physical record stride (0) or cap 1024.
template <int Rows_,
          bool Transpose_     = false,
          int Split_          = 8,
          int Group_          = 4,
          int Batch_          = 4,
          bool Prefetch_      = true,
          bool OneBarrier_    = true,
          int RecordCap_      = 0,
          bool EarlyB_        = false,
          int BAddress_       = int8_nt_b_address::IndexedRecord,
          int ConsumerWaves_  = 8,
          bool MaskInactiveN_ = false,
          typename InDataType_ = int8_t,
          bool SlcOriginalB_   = false>
struct GroupedInt8NtWaspCoreProblem : GroupedInt8NtTileProblem<Rows_,
                                                               32 * ConsumerWaves_,
                                                               128,
                                                               1,
                                                               ConsumerWaves_,
                                                               true,
                                                               true,
                                                               true,
                                                               false,
                                                               1,
                                                               true,
                                                               Group_,
                                                               InDataType_>
{
    static constexpr bool Transpose = Transpose_;
    static constexpr index_t ProducerWaves  = (Rows_ <= 64 ? 1 : Rows_ / 64),
                             ComputeThreads = 64 * ConsumerWaves_,
                             Threads        = 64 * (ProducerWaves + ConsumerWaves_);
    using Shape           = TileGemmShape<sequence<Rows_, 32 * ConsumerWaves_, 128>,
                                          sequence<1, ConsumerWaves_, 1>,
                                          sequence<16, 16, 32>>;
    using Row             = tensor_layout::gemm::RowMajor;
    using Col             = tensor_layout::gemm::ColumnMajor;
    using Traits          = PersistentTileGemmUniversalTraits<true,
                                                              false,
                                                              false,
                                                              false,
                                                              Row,
                                                              Col,
                                                              Row,
                                                              false,
                                                              false,
                                                              false,
                                                              true,
                                                              false,
                                                              false>;
    using AccDataType =
        std::conditional_t<std::is_same_v<InDataType_, int8_t>, int32_t, float>;
    using PipelineProblem = UniversalGemmPipelineProblem<InDataType_,
                                                         InDataType_,
                                                         AccDataType,
                                                         Shape,
                                                         Traits,
                                                         GemmPipelineScheduler::Intrawave,
                                                         true,
                                                         TailNumber::Full,
                                                         null_type,
                                                         null_type,
                                                         false,
                                                         2,
                                                         2>;
    using Pipeline        = GroupedInt8NtWaspPipeline<PipelineProblem,
                                                      GemmPipelineAgBgCrCompV4DefaultPolicy,
                                                      Split_,
                                                      Batch_,
                                                      Prefetch_,
                                                      OneBarrier_,
                                                      RecordCap_,
                                                      EarlyB_,
                                                      BAddress_,
                                                      MaskInactiveN_,
                                                      false,
                                                      false,
                                                      false,
                                                      SlcOriginalB_ && Transpose_,
                                                      SlcOriginalB_ && !Transpose_>;
    static_assert(Pipeline::BlockSize == Threads && Pipeline::kWaspLdsBytes == 2 * Rows_ * 128);
};

// -----------------------------------------------------------------------------
// 2. Standard & Subtile WASP Problem Aliases
// -----------------------------------------------------------------------------

// Legacy / Standard M256 Raw WASP Problem
template <bool Transpose_  = false,
          int Split_       = 8,
          int Group_       = 4,
          int Batch_       = 4,
          bool Prefetch_   = true,
          bool OneBarrier_ = true,
          int RecordCap_   = 0>
using GroupedInt8NtWaspProblem = GroupedInt8NtWaspCoreProblem<256,
                                                              Transpose_,
                                                              Split_,
                                                              Group_,
                                                              Batch_,
                                                              Prefetch_,
                                                              OneBarrier_,
                                                              RecordCap_>;

// Standard M256 Tile WASP Problem (Cached & Raw)
template <bool Transpose_  = false,
          int Split_       = 8,
          int Group_       = 4,
          int Batch_       = 4,
          bool Prefetch_   = true,
          bool OneBarrier_ = true,
          int RecordCap_   = 0,
          bool EarlyB_     = false,
          int BAddress_    = int8_nt_b_address::IndexedRecord,
          typename InDataType_ = int8_t>
using GroupedInt8NtWaspCachedProblem = GroupedInt8NtWaspCoreProblem<256,
                                                                    Transpose_,
                                                                    Split_,
                                                                    Group_,
                                                                    Batch_,
                                                                    Prefetch_,
                                                                    OneBarrier_,
                                                                    RecordCap_,
                                                                    EarlyB_,
                                                                    BAddress_,
                                                                    8,
                                                                    false,
                                                                    InDataType_>;

// M128 Split-M Subtile WASP Problem
template <bool Transpose_    = false,
          int Split_         = 8,
          int Group_         = 4,
          int Batch_         = 4,
          bool Prefetch_     = true,
          bool OneBarrier_   = true,
          int RecordCap_     = 0,
          bool EarlyB_       = false,
          int BAddress_      = int8_nt_b_address::IndexedRecord,
          int ConsumerWaves_ = 8,
          typename InDataType_ = int8_t,
          bool SlcOriginalB_   = false>
using GroupedInt8NtWaspSplitMProblem = GroupedInt8NtWaspCoreProblem<128,
                                                                    Transpose_,
                                                                    Split_,
                                                                    Group_,
                                                                    Batch_,
                                                                    Prefetch_,
                                                                    OneBarrier_,
                                                                    RecordCap_,
                                                                    EarlyB_,
                                                                    BAddress_,
                                                                    ConsumerWaves_,
                                                                    false,
                                                                    InDataType_,
                                                                    SlcOriginalB_>;

// M64 Small-M Subtile WASP Problem
template <bool Transpose_    = false,
          int Split_         = 8,
          int Group_         = 4,
          int Batch_         = 4,
          bool Prefetch_     = true,
          bool OneBarrier_   = true,
          int RecordCap_     = 0,
          bool EarlyB_       = false,
          int BAddress_      = int8_nt_b_address::IndexedRecord,
          int ConsumerWaves_ = 8,
          typename InDataType_ = int8_t>
using GroupedInt8NtWaspSmallMProblem = GroupedInt8NtWaspCoreProblem<64,
                                                                    Transpose_,
                                                                    Split_,
                                                                    Group_,
                                                                    Batch_,
                                                                    Prefetch_,
                                                                    OneBarrier_,
                                                                    RecordCap_,
                                                                    EarlyB_,
                                                                    BAddress_,
                                                                    ConsumerWaves_,
                                                                    false,
                                                                    InDataType_>;

// M32 Small-M Subtile WASP Problem
template <bool Transpose_    = false,
          int Split_         = 8,
          int Group_         = 4,
          int Batch_         = 2,
          bool Prefetch_     = true,
          bool OneBarrier_   = true,
          int RecordCap_     = 0,
          bool EarlyB_       = false,
          int BAddress_      = int8_nt_b_address::IndexedRecord,
          int ConsumerWaves_ = 8,
          typename InDataType_ = int8_t>
using GroupedInt8NtWaspM32Problem = GroupedInt8NtWaspCoreProblem<32,
                                                                 Transpose_,
                                                                 Split_,
                                                                 Group_,
                                                                 Batch_,
                                                                 Prefetch_,
                                                                 OneBarrier_,
                                                                 RecordCap_,
                                                                 EarlyB_,
                                                                 BAddress_,
                                                                 ConsumerWaves_,
                                                                 false,
                                                                 InDataType_>;

// Wide-N Tile WASP Problem
template <bool Transpose_    = false,
          int Split_         = 8,
          int Group_         = 4,
          int Batch_         = 4,
          bool Prefetch_     = true,
          bool OneBarrier_   = true,
          int RecordCap_     = 0,
          bool EarlyB_       = false,
          int BAddress_      = int8_nt_b_address::IndexedRecord,
          int ConsumerWaves_ = 8,
          typename InDataType_ = int8_t>
using GroupedInt8NtWaspPublicWideNProblem = GroupedInt8NtWaspCoreProblem<256,
                                                                         Transpose_,
                                                                         Split_,
                                                                         Group_,
                                                                         Batch_,
                                                                         Prefetch_,
                                                                         OneBarrier_,
                                                                         RecordCap_,
                                                                         EarlyB_,
                                                                         BAddress_,
                                                                         ConsumerWaves_,
                                                                         false,
                                                                         InDataType_>;

// Raw NT B, original NT direction (zero pre-packing, ByteOffset addressing + Cache Swizzle)
template <int MGroup_, typename InDataType_ = int8_t>
using GroupedInt8NtWaspRawMaskedWideProblem = GroupedInt8NtWaspCoreProblem<256,
                                                                           false,
                                                                           12,
                                                                           MGroup_,
                                                                           2,
                                                                           true,
                                                                           true,
                                                                           0,
                                                                           false,
                                                                           int8_nt_b_address::ByteOffset,
                                                                           12,
                                                                           true,
                                                                           InDataType_>;

template <int MGroup_,
          bool PairEpi_      = false,
          bool OverlapA1_    = false,
          bool LdsEpi_       = false,
          bool DisableSnake_ = false,
          typename InDataType_ = int8_t>
struct GroupedInt8NtWaspRawMaskedPrefetchProblem
    : GroupedInt8NtWaspRawMaskedWideProblem<MGroup_, InDataType_>
{
    static constexpr bool PairEpi      = PairEpi_;
    static constexpr bool LdsEpi       = LdsEpi_;
    static constexpr bool DisableSnake = DisableSnake_;
    using Base                    = GroupedInt8NtWaspRawMaskedWideProblem<MGroup_, InDataType_>;
    using Pipeline                = GroupedInt8NtWaspPipeline<typename Base::PipelineProblem,
                                               GemmPipelineAgBgCrCompV4DefaultPolicy,
                                               12,
                                               2,
                                               true,
                                               true,
                                               0,
                                               false,
                                               int8_nt_b_address::ByteOffset,
                                               true,
                                               false,
                                               true,
                                               OverlapA1_>;
    static_assert(Pipeline::BlockSize == Base::Threads && Pipeline::kWaspLdsBytes == 65536);
};

template <int MGroup_, bool OverlapA1_ = false, bool Snake_ = false, typename InDataType_ = int8_t>
struct GroupedInt8NtWaspTransWideProblem
    : GroupedInt8NtWaspCoreProblem<256,
                                   true,
                                   12,
                                   MGroup_,
                                   2,
                                   true,
                                   true,
                                   0,
                                   false,
                                   int8_nt_b_address::ByteOffset,
                                   12,
                                   true,
                                   InDataType_>
{
    static constexpr bool TransposedSnake = Snake_;
    using Base = GroupedInt8NtWaspCoreProblem<256,
                                               true,
                                               12,
                                               MGroup_,
                                               2,
                                               true,
                                               true,
                                               0,
                                               false,
                                               int8_nt_b_address::ByteOffset,
                                               12,
                                               true,
                                               InDataType_>;
    using Pipeline = GroupedInt8NtWaspPipeline<typename Base::PipelineProblem,
                                               GemmPipelineAgBgCrCompV4DefaultPolicy,
                                               12,
                                               2,
                                               true,
                                               true,
                                               0,
                                               false,
                                               int8_nt_b_address::ByteOffset,
                                               true,
                                               false,
                                               true,
                                               OverlapA1_>;
    static_assert(Pipeline::BlockSize == Base::Threads && Pipeline::kWaspLdsBytes == 65536);
};


} // namespace ck_tile
