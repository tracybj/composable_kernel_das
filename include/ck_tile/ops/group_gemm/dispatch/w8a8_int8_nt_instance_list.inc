// SPDX-License-Identifier: MIT
// Instance name, stable provider key, launch kind, kernel parameters.
// Keep the entry order and key values for existing public IDs and tuning tables.
#ifndef CK_NT_TYPE
#define CK_NT_TYPE(name) name
#define CK_NT_TYPE_DEFINED_LOCALLY 1
#endif
#ifndef CK_NT_TMPL
#define CK_NT_TMPL(...) __VA_ARGS__
#define CK_NT_TMPL_DEFINED_LOCALLY 1
#endif
CK_INT8_NT_INSTANCE(LinearTransposedRaw, 0x10003, WASP, CK_NT_TYPE(RawTransposeM256N256))
CK_INT8_NT_INSTANCE(LinearTransposedRecord1024, 0x10004, WASP, CK_NT_TYPE(RawTransposeM256N256Record1024))
CK_INT8_NT_INSTANCE(NativeM256N256, 0x10005, WASP, CK_NT_TYPE(RawM256N256))
CK_INT8_NT_INSTANCE(NativeM128N256, 0x10006, WASP, CK_NT_TYPE(RawM128N256))
CK_INT8_NT_INSTANCE(NativeM128N128, 0x10007, WASP, CK_NT_TYPE(RawM128N128))
CK_INT8_NT_INSTANCE(NativeM64N256, 0x10008, WASP, CK_NT_TYPE(RawM64N256))
CK_INT8_NT_INSTANCE(NativeM64N64, 0x10009, WASP, CK_NT_TYPE(RawM64N64))
CK_INT8_NT_INSTANCE(NativeM32N256, 0x1000a, WASP, CK_NT_TYPE(RawM32N256))
CK_INT8_NT_INSTANCE(NativeM32N64, 0x1000b, WASP, CK_NT_TYPE(RawM32N64))
CK_INT8_NT_INSTANCE(NativeM256N384, 0x1000c, WASP, CK_NT_TYPE(RawM256N384))
CK_INT8_NT_INSTANCE(RawAlignedM16N32K512, 0x1001f, COOPERATIVE, CK_NT_TYPE(RawAlignedM16N32K512))
CK_INT8_NT_INSTANCE(RawM32N64K256W4, 0x10020, COOPERATIVE, CK_NT_TYPE(RawM32N64K256W4))
CK_INT8_NT_INSTANCE(KParallelDecode_m1, 0x10019, K_PARALLEL, 1)
CK_INT8_NT_INSTANCE(KParallelDecode_m2, 0x30019, K_PARALLEL, 2)
CK_INT8_NT_INSTANCE(RawSmallM16N32K512, 0x10018, COOPERATIVE, CK_NT_TYPE(DirectSmallMTileProblem))
CK_INT8_NT_INSTANCE(NativeM256N384MaskedM4, 0x10016, WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM4))
CK_INT8_NT_INSTANCE(NativeM256N384MaskedM8, 0x10017, WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM8))
CK_INT8_NT_INSTANCE(PairedM256N256, 0x1001a, PAIRED_WASP, CK_NT_TYPE(RawM256N256))
CK_INT8_NT_INSTANCE(PairedM256N384, 0x1001b, PAIRED_WASP, CK_NT_TMPL(RawPairedM256N384Problem<BF>))
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM4, 0x1001c, PAIRED_WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM4))
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM4Lds, 0x10023, PAIRED_WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM4Lds))
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM8, 0x1001d, PAIRED_WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM8))
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM16, 0x10022, PAIRED_WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM16))
CK_INT8_NT_INSTANCE(PairedM128N256, 0x1001e, PAIRED_WASP, CK_NT_TYPE(RawM128N256))
CK_INT8_NT_INSTANCE(TransM384N256, 0x10024, WASP, CK_NT_TYPE(RawTransM384N256))
CK_INT8_NT_INSTANCE(TransM384N256Snake, 0x10025, WASP, CK_NT_TYPE(RawTransM384N256Snake))
CK_INT8_NT_INSTANCE(PairedM256N384MaskedM4NoSnake, 0x10026, PAIRED_WASP, CK_NT_TYPE(ScaledRawM256N384MaskedM4NoSnake))
CK_INT8_NT_INSTANCE(DirectLdsM16N64K256, 0x10027, COOPERATIVE, CK_NT_TYPE(DirectLdsM16N64K256))
CK_INT8_NT_INSTANCE(TransM32N128, 0x10028, WASP, CK_NT_TYPE(RawTransM32N128))
CK_INT8_NT_INSTANCE(TransM64N128, 0x10029, WASP, CK_NT_TYPE(RawTransM64N128))
CK_INT8_NT_INSTANCE(TransM128N128, 0x1002a, WASP, CK_NT_TYPE(RawTransM128N128))
CK_INT8_NT_INSTANCE(VPrefLdsM64N192K256, 0x1002b, COOPERATIVE, CK_NT_TYPE(VPrefLdsM64N192K256))
CK_INT8_NT_INSTANCE(PairedM128N256Decode, 0x1002c, PAIRED_WASP, CK_NT_TYPE(RawM128N256Decode))
CK_INT8_NT_INSTANCE(VPrefLdsM64N128K256, 0x1002d, COOPERATIVE, CK_NT_TYPE(VPrefLdsM64N128K256))
CK_INT8_NT_INSTANCE(VPrefLdsM64N64K256, 0x1002e, COOPERATIVE, CK_NT_TYPE(VPrefLdsM64N64K256))
CK_INT8_NT_INSTANCE(VPrefLdsM16N64K128, 0x1002f, COOPERATIVE, CK_NT_TYPE(VPrefLdsM16N64K128))
CK_INT8_NT_INSTANCE(VPrefLdsM16N32K256, 0x10030, COOPERATIVE, CK_NT_TYPE(VPrefLdsM16N32K256))
CK_INT8_NT_INSTANCE(VPrefLdsM32N64K128, 0x10031, COOPERATIVE, CK_NT_TYPE(VPrefLdsM32N64K128))
CK_INT8_NT_INSTANCE(RawM16N32K256W2, 0x10032, COOPERATIVE, CK_NT_TYPE(RawM16N32K256W2))
CK_INT8_NT_INSTANCE(RawM32N64K128W4, 0x10033, COOPERATIVE, CK_NT_TYPE(RawM32N64K128W4))
CK_INT8_NT_INSTANCE(int8_nt_direct_m16, 6004, COOPERATIVE, CK_NT_TYPE(DefaultFallbackTileProblem))
CK_INT8_NT_INSTANCE(int8_nt_m32, 6005, COOPERATIVE, CK_NT_TMPL(GroupedInt8NtTileProblem<32, 128>))
CK_INT8_NT_INSTANCE(int8_nt_m64, 6006, COOPERATIVE, CK_NT_TMPL(GroupedInt8NtTileProblem<64, 128>))
CK_INT8_NT_INSTANCE(int8_nt_m128, 6007, COOPERATIVE, CK_NT_TMPL(GroupedInt8NtTileProblem<128, 128>))
CK_INT8_NT_INSTANCE(int8_nt_m128_aligned, 6035, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ false>))
CK_INT8_NT_INSTANCE(int8_nt_m256_n256_aligned, 6041, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 256,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 4,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m128_n256_aligned, 6042, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 4,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 2,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m256_n256_padded, 6043, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 256,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 4,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m128_padded, 6044, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m256_n256_ngroup, 6048, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 256,
                        /* BlockN = */ 256,
                        /* BlockK = */ 64,
                        /* WavesM = */ 4,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true,
                        /* MGroup = */ 1>))
CK_INT8_NT_INSTANCE(int8_nt_m128_mgroup8, 6049, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ false,
                        /* MGroup = */ 8>))
CK_INT8_NT_INSTANCE(int8_nt_m128_padded_mgroup8, 6050, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 128,
                        /* BlockN = */ 128,
                        /* BlockK = */ 64,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ true,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ false,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true,
                        /* MGroup = */ 8>))
CK_INT8_NT_INSTANCE(int8_nt_small_m_n64_k128, 6401, COOPERATIVE, CK_NT_TYPE(DefaultFallbackTileProblem))
CK_INT8_NT_INSTANCE(int8_nt_small_m_n64_k256, 6403, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 16,
                        /* BlockN = */ 64,
                        /* BlockK = */ 256,
                        /* WavesM = */ 1,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_small_m_n128_k256, 6404, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 16,
                        /* BlockN = */ 128,
                        /* BlockK = */ 256,
                        /* WavesM = */ 1,
                        /* WavesN = */ 4,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_small_g_n32_k512, 6505, COOPERATIVE, CK_NT_TYPE(DirectSmallMTileProblem))
CK_INT8_NT_INSTANCE(int8_nt_m32_n64_k128, 7501, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 32,
                        /* BlockN = */ 64,
                        /* BlockK = */ 128,
                        /* WavesM = */ 1,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m32_n64_k256, 7502, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 32,
                        /* BlockN = */ 64,
                        /* BlockK = */ 256,
                        /* WavesM = */ 1,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m32_n128_k256, 7504, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 32,
                        /* BlockN = */ 128,
                        /* BlockK = */ 256,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m64_n128_k128, 7603, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 64,
                        /* BlockN = */ 128,
                        /* BlockK = */ 128,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ false,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_m64_n128_k256, 7604, COOPERATIVE,
                    CK_NT_TMPL(GroupedInt8NtTileProblem<
                        /* BlockM = */ 64,
                        /* BlockN = */ 128,
                        /* BlockK = */ 256,
                        /* WavesM = */ 2,
                        /* WavesN = */ 2,
                        /* MFirst = */ false,
                        /* Aligned = */ true,
                        /* PeelKLoop = */ true,
                        /* BatchedEpilogue = */ true,
                        /* MinBlocks = */ 1,
                        /* CopyArgs = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_small_m_n32_k512_direct, 8734, COOPERATIVE, CK_NT_TYPE(DirectSmallMTileProblem))
CK_INT8_NT_INSTANCE(int8_nt_wasp_a4_transposed, 19001, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ true,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_wasp_a8_transposed, 19002, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ true,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 8,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_wasp_a4, 19003, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_wasp_record1024_a4, 19004, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 1024,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_wasp_record1024_a4_transposed, 19005, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 256,
                        /* Transpose = */ true,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 4,
                        /* AReadBatch = */ 4,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 1024,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_wasp_m128_a2, 19006, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 128,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 1,
                        /* AReadBatch = */ 2,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 0,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))
CK_INT8_NT_INSTANCE(int8_nt_wasp_m128_record1024_a2, 19007, WASP,
                    CK_NT_TMPL(GroupedInt8NtWaspCoreProblem<
                        /* BlockM = */ 128,
                        /* Transpose = */ false,
                        /* ConsumerSplit = */ 8,
                        /* MGroup = */ 1,
                        /* AReadBatch = */ 2,
                        /* APrefetch = */ true,
                        /* OneBarrier = */ true,
                        /* RecordCap = */ 1024,
                        /* EarlyB = */ false,
                        /* BAddress = */ int8_nt_b_address::IndexedRecord,
                        /* ConsumerWaves = */ 8,
                        /* MaskInactiveN = */ true>))

// gfx938, 64 CU, E4M3 inputs with BF16 output and row/column scales.
CK_INT8_NT_INSTANCE(Fp8DirectM16N64K256Slc, 0x10101, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<true>)
CK_INT8_NT_INSTANCE(Fp8VPrefM16N64K256Masked, 0x10102, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<false, true, 1>)
CK_INT8_NT_INSTANCE(Fp8VPref3M32N64K256Masked, 0x10103, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<true, true, 3, 32>)
CK_INT8_NT_INSTANCE(Fp8VPrefM16N64K256Slc, 0x10104, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<true, false, 1>)
CK_INT8_NT_INSTANCE(Fp8VPrefM32N96K256, 0x10105, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<false, false, 1, 32>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256, 0x10107, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, false>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N64K256Slc, 0x10108, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 64, 256, true, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256Slc, 0x10109, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N128K512Slc, 0x1010a, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 128, 512, false, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N128K512, 0x1010b, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 128, 512, false, false>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N128K512DeferA, 0x1010c, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 128, 512, true, false>)
CK_INT8_NT_INSTANCE(Fp8VPref2M16N64K256Slc, 0x1010d, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<true, false, 2>)
CK_INT8_NT_INSTANCE(Fp8VPref2M32N96K256, 0x1010e, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<false, false, 2, 32>)
CK_INT8_NT_INSTANCE(Fp8VPref4M16N64K256Masked, 0x1010f, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<false, true, 4>)
CK_INT8_NT_INSTANCE(Fp8VPref5M16N64K256Masked, 0x10110, E4M3_SMALL,
                    GroupedFp8NtSmallMKernel<false, true, 5>)
CK_INT8_NT_INSTANCE(Fp8MixedM128N256K256W8, 0x10124, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<128, 256, 256, true, true, 32, 4>)
CK_INT8_NT_INSTANCE(Fp8MixedM128N256K256W16, 0x10125, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<128, 256, 256, true, true, 16, 4>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256Batch2, 0x10126, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, true, 16, 2>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N64K256MaskedN, 0x10127, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 64, 256, true, false, 16, 2, 2, 6, false, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256MaskedN, 0x10128, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, false, 16, 4, 2, 6, false, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256MaskedK, 0x10131, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, false, 16, 4, 2, 5, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM128N256K256MaskedN, 0x10129, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<128, 256, 256, true, true, 32, 4, 2, 6, false, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM128N256K256MaskedK, 0x10132, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<128, 256, 256, true, true, 32, 4, 2, 5, true>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N64K256Triple, 0x1012a, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 64, 256, true, true, 16, 2, 3>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256Triple, 0x1012c, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, true, 16, 2, 3>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N256K256Triple, 0x1012d, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 256, 256, true, true, 16, 2, 3>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N64K256x6, 0x1012e, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 64, 256, true, true, 16, 2, 3, 6>)
CK_INT8_NT_INSTANCE(Fp8MixedM64N128K256x4, 0x1012f, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<64, 128, 256, true, true, 16, 4, 2, 4>)
CK_INT8_NT_INSTANCE(Fp8MixedM32N128K512x2, 0x10130, E4M3_SMALL,
                    GroupedFp8NtMixedKernel<32, 128, 512, true, true, 16, 1, 2, 2>)
CK_INT8_NT_INSTANCE(Fp8PairedM64N384Slc, 0x10113, E4M3_PAIRED_WASP,
                    CK_NT_TMPL(Fp8Wasp<64, 12, false, 1, false, true>))
CK_INT8_NT_INSTANCE(Fp8PairedM128N192Slc, 0x10114, E4M3_PAIRED_WASP,
                    CK_NT_TMPL(Fp8Wasp<128, 6, false, 1, false, true>))
CK_INT8_NT_INSTANCE(Fp8PairedM128N256, 0x10115, E4M3_PAIRED_WASP,
                    CK_NT_TMPL(Fp8Wasp<128, 8>))
CK_INT8_NT_INSTANCE(Fp8PairedM128N384, 0x10116, E4M3_PAIRED_WASP,
                    CK_NT_TMPL(Fp8Wasp<128, 12>))
CK_INT8_NT_INSTANCE(Fp8PairedM128N256Prefetch, 0x10117, E4M3_WASP,
                    CK_NT_TMPL(Fp8Wasp<128, 8, false, 1, false, false, true>))
CK_INT8_NT_INSTANCE(Fp8TransM384N256SnakeG4, 0x10120, E4M3_WASP,
                    CK_NT_TMPL(Fp8Wasp<256, 12, true, 4>))
CK_INT8_NT_INSTANCE(Fp8TransM384N256SnakeSlcA, 0x10121, E4M3_WASP,
                    CK_NT_TMPL(Fp8Wasp<256, 12, true, 8, true>))
CK_INT8_NT_INSTANCE(Fp8PairedM256N384G1, 0x10122, E4M3_WASP,
                    CK_NT_TMPL(Fp8Wasp<256, 12>))
CK_INT8_NT_INSTANCE(Fp8PairedM256N256Prefetch, 0x10123, E4M3_WASP,
                    CK_NT_TMPL(Fp8Wasp<256, 8>))

#ifdef CK_NT_TYPE_DEFINED_LOCALLY
#undef CK_NT_TYPE
#undef CK_NT_TYPE_DEFINED_LOCALLY
#endif
#ifdef CK_NT_TMPL_DEFINED_LOCALLY
#undef CK_NT_TMPL
#undef CK_NT_TMPL_DEFINED_LOCALLY
#endif
