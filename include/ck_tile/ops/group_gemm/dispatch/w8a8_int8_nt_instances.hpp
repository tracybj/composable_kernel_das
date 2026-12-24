// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/ops/group_gemm/pipeline/w8a8_int8_nt_wasp_problem.hpp"

namespace ck_tile {

template <typename InDataType_ = int8_t>
struct W8a8NtInstances
{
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
              bool DirectLds_    = false,
              bool VPrefLds_     = false,
              bool SlcB_         = false>
    using TileProblem = GroupedInt8NtTileProblem<BM_,
                                                 BN_,
                                                 BK_,
                                                 WM_,
                                                 WN_,
                                                 MFirst_,
                                                 Aligned_,
                                                 Peeled_,
                                                 BatchedEpi_,
                                                 MinBlocks_,
                                                 CopyArg_,
                                                 MGroup_,
                                                 InDataType_,
                                                 DirectLds_,
                                                 VPrefLds_,
                                                 SlcB_>;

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
              bool SlcOriginalB_  = false>
    using WaspCoreProblem = GroupedInt8NtWaspCoreProblem<Rows_,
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
                                                         MaskInactiveN_,
                                                         InDataType_,
                                                         SlcOriginalB_>;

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
              bool DirectLds_    = false,
              bool VPrefLds_     = false,
              bool SlcB_         = false>
    using GroupedInt8NtTileProblem = TileProblem<BM_,
                                                 BN_,
                                                 BK_,
                                                 WM_,
                                                 WN_,
                                                 MFirst_,
                                                 Aligned_,
                                                 Peeled_,
                                                 BatchedEpi_,
                                                 MinBlocks_,
                                                 CopyArg_,
                                                 MGroup_,
                                                 DirectLds_,
                                                 VPrefLds_,
                                                 SlcB_>;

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
              bool SlcOriginalB_  = false>
    using GroupedInt8NtWaspCoreProblem = WaspCoreProblem<Rows_,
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
                                                         MaskInactiveN_,
                                                         SlcOriginalB_>;


    // Grouped E4M3. Producer waves share an A panel and each consumer owns
    // 32 columns. Prefetch the first high-K fragment during the low half.
    template <int Rows, int Waves, bool Transpose_ = false, int Cluster = 1,
              bool SlcA = false, bool SlcB = false, bool Release = (Rows == 256)>
    struct Fp8Wasp : ck_tile::GroupedInt8NtWaspCoreProblem<
                         Rows, Transpose_, Waves, Cluster, 2, true, true, 0, false,
                         int8_nt_b_address::ByteOffset, Waves, true, InDataType_>
    {
        using Base = ck_tile::GroupedInt8NtWaspCoreProblem<
            Rows, Transpose_, Waves, Cluster, 2, true, true, 0, false,
            int8_nt_b_address::ByteOffset, Waves, true, InDataType_>;
        static constexpr bool TransposedSnake = Transpose_;
        static constexpr bool DisableSnake    = !Transpose_ && Rows != 256;
        using Pipeline = GroupedInt8NtWaspPipeline<typename Base::PipelineProblem,
                                                   GemmPipelineAgBgCrCompV4DefaultPolicy,
                                                   Waves, 2, true, true, 0, false,
                                                   int8_nt_b_address::ByteOffset, true,
                                                   false, true, true, SlcA, SlcB,
                                                   Release, Transpose_>;
    };

    using RawAlignedM16N32K512 =
        TileProblem<16, 32, 512, 1, 2, false, true, true, true, 2, true, 0, false, false, true>;
    using RawM32N64K256W4 =
        TileProblem<32, 64, 256, 2, 2, false, true, true, true, 2, true, 0, false, false, true>;
    using RawTransposeM256N256 = GroupedInt8NtWaspCachedProblem<
        true, 8, 4, 4, true, true, 0, false, int8_nt_b_address::ByteOffset, InDataType_>;
    using RawTransposeM256N256Record1024 = GroupedInt8NtWaspCachedProblem<
        true, 8, 4, 4, true, true, 1024, false, int8_nt_b_address::ByteOffset, InDataType_>;
    using RawM256N256 = GroupedInt8NtWaspCachedProblem<
        false, 8, 4, 4, true, true, 0, false, int8_nt_b_address::ByteOffset, InDataType_>;
    using RawM128N256 = GroupedInt8NtWaspSplitMProblem<
        false, 8, 4, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 8, InDataType_>;
    using RawM128N256Decode = GroupedInt8NtWaspSplitMProblem<
        false, 8, 4, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 8, InDataType_, true>;
    using RawM128N128 = GroupedInt8NtWaspSplitMProblem<
        false, 4, 1, 4, true, true, 0, false, int8_nt_b_address::ByteOffset, 4, InDataType_>;
    using RawM64N256 = GroupedInt8NtWaspSmallMProblem<
        false, 8, 1, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 8, InDataType_>;
    using RawM64N64 = GroupedInt8NtWaspSmallMProblem<
        false, 2, 1, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 2, InDataType_>;
    using RawM32N256 = GroupedInt8NtWaspM32Problem<
        false, 8, 1, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 8, InDataType_>;
    using RawM32N64 = GroupedInt8NtWaspM32Problem<
        false, 2, 1, 1, true, true, 0, false, int8_nt_b_address::ByteOffset, 2, InDataType_>;
    using RawM256N384 = GroupedInt8NtWaspPublicWideNProblem<
        false, 12, 4, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 12, InDataType_>;

    template <bool BFloat>
    using RawPairedM256N384Problem = std::conditional_t<
        BFloat,
        GroupedInt8NtWaspRawMaskedPrefetchProblem<2, false, false, false, false, InDataType_>,
        RawM256N384>;

    using ScaledRawM256N384MaskedM4 =
        GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false, false, false, InDataType_>;
    using ScaledRawM256N384MaskedM4Lds =
        GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false, true, false, InDataType_>;
    using ScaledRawM256N384MaskedM8 =
        GroupedInt8NtWaspRawMaskedPrefetchProblem<8, true, true, false, false, InDataType_>;
    using ScaledRawM256N384MaskedM16 =
        GroupedInt8NtWaspRawMaskedPrefetchProblem<8, false, false, true, false, InDataType_>;
    using ScaledRawM256N384MaskedM4NoSnake =
        GroupedInt8NtWaspRawMaskedPrefetchProblem<4, false, false, true, true, InDataType_>;
    using RawTransM384N256 =
        GroupedInt8NtWaspTransWideProblem<8, true, false, InDataType_>;
    using RawTransM384N256Snake =
        GroupedInt8NtWaspTransWideProblem<8, true, true, InDataType_>;

    using DefaultFallbackTileProblem =
        TileProblem<16, 64, 128, 1, 2, false, false, true, true, 2, true>;
    using DirectSmallMTileProblem =
        TileProblem<16, 32, 512, 1, 2, false, false, true, true, 2, true>;
    using DirectLdsM16N64K256 =
        TileProblem<16, 64, 256, 1, 4, false, false, false, false, 3, true, 0, true, false, true>;
    using VPrefLdsM64N192K256 =
        TileProblem<64, 192, 256, 2, 4, false, false, false, false, 1, true, 0, false, true, true>;
    using RawTransM32N128 = GroupedInt8NtWaspCoreProblem<
        128, true, 1, 1, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 1, true, true>;
    using RawTransM64N128 = GroupedInt8NtWaspCoreProblem<
        128, true, 2, 1, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 2, true, true>;
    using RawTransM128N128 = GroupedInt8NtWaspCoreProblem<
        128, true, 4, 4, 2, true, true, 0, false, int8_nt_b_address::ByteOffset, 4, true, true>;

    using VPrefLdsM64N128K256 =
        TileProblem<64, 128, 256, 2, 4, false, false, false, false, 1, true, 0, false, true, true>;
    using VPrefLdsM64N64K256 =
        TileProblem<64, 64, 256, 2, 2, false, false, false, false, 2, true, 0, false, true, true>;
    using VPrefLdsM16N64K128 =
        TileProblem<16, 64, 128, 1, 2, false, false, false, false, 4, true, 0, false, true, true>;
    using VPrefLdsM16N32K256 =
        TileProblem<16, 32, 256, 1, 2, false, false, false, false, 4, true, 0, false, true, true>;
    using VPrefLdsM32N64K128 =
        TileProblem<32, 64, 128, 2, 2, false, false, false, false, 3, true, 0, false, true, true>;
    using RawM16N32K256W2 =
        TileProblem<16, 32, 256, 1, 2, false, true, true, true, 4, true, 0, false, false, true>;
    using RawM32N64K128W4 =
        TileProblem<32, 64, 128, 2, 2, false, true, true, true, 3, true, 0, false, false, true>;
};

namespace int8_nt_instances {
using DefaultInt8                    = W8a8NtInstances<int8_t>;
using RawAlignedM16N32K512           = DefaultInt8::RawAlignedM16N32K512;
using RawM32N64K256W4                = DefaultInt8::RawM32N64K256W4;
using RawTransposeM256N256           = DefaultInt8::RawTransposeM256N256;
using RawTransposeM256N256Record1024 = DefaultInt8::RawTransposeM256N256Record1024;
using RawM256N256                    = DefaultInt8::RawM256N256;
using RawM128N256                    = DefaultInt8::RawM128N256;
using RawM128N256Decode              = DefaultInt8::RawM128N256Decode;
using RawM128N128                    = DefaultInt8::RawM128N128;
using RawM64N256                     = DefaultInt8::RawM64N256;
using RawM64N64                      = DefaultInt8::RawM64N64;
using RawM32N256                     = DefaultInt8::RawM32N256;
using RawM32N64                      = DefaultInt8::RawM32N64;
using RawM256N384                    = DefaultInt8::RawM256N384;
template <bool BFloat>
using RawPairedM256N384Problem       = DefaultInt8::RawPairedM256N384Problem<BFloat>;
using ScaledRawM256N384MaskedM4      = DefaultInt8::ScaledRawM256N384MaskedM4;
using ScaledRawM256N384MaskedM4Lds   = DefaultInt8::ScaledRawM256N384MaskedM4Lds;
using ScaledRawM256N384MaskedM8      = DefaultInt8::ScaledRawM256N384MaskedM8;
using ScaledRawM256N384MaskedM16     = DefaultInt8::ScaledRawM256N384MaskedM16;
using ScaledRawM256N384MaskedM4NoSnake = DefaultInt8::ScaledRawM256N384MaskedM4NoSnake;
using RawTransM384N256               = DefaultInt8::RawTransM384N256;
using RawTransM384N256Snake          = DefaultInt8::RawTransM384N256Snake;
using DefaultFallbackTileProblem     = DefaultInt8::DefaultFallbackTileProblem;
using DirectSmallMTileProblem        = DefaultInt8::DirectSmallMTileProblem;
using DirectLdsM16N64K256           = DefaultInt8::DirectLdsM16N64K256;
using VPrefLdsM64N192K256          = DefaultInt8::VPrefLdsM64N192K256;
using RawTransM32N128                = DefaultInt8::RawTransM32N128;
using RawTransM64N128                = DefaultInt8::RawTransM64N128;
using RawTransM128N128               = DefaultInt8::RawTransM128N128;
} // namespace int8_nt_instances

} // namespace ck_tile
