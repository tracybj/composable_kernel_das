// SPDX-License-Identifier: MIT
// Stable W4A8 INT8 NT instance registry.
// Fields: (name, stable_key, family_tag, kernel_params...)
// Family tags match per-TU launchers:
//   WASP       -> CK_W4A8_NT_INSTANCE_WASP(name, Problem, VectorEpi, AllowPackedTail)
//   WIDEB      -> CK_W4A8_NT_INSTANCE_WIDEB(name, ...)
//   WAVE_KPART -> CK_W4A8_NT_INSTANCE_WAVE_KPART(name, ...)
//   DECODE     -> CK_W4A8_NT_INSTANCE_DECODE(name, helper_call)

// --- 1. Prefill & Wide WASP family ---
CK_W4A8_NT_INSTANCE(WaspM256N384,            0x20001, WASP, W4WaspWidePrefill, true, false)
CK_W4A8_NT_INSTANCE(WaspM256N384Fk2304,      0x20002, WASP, W4WaspFixedK<W4WaspWidePrefill, 2304>, true, false)
CK_W4A8_NT_INSTANCE(WaspM256N384Fk3072,      0x20003, WASP, W4WaspFixedK<W4WaspWidePrefill, 3072>, true, false)
CK_W4A8_NT_INSTANCE(WaspM256N256,            0x20004, WASP, W4WaspCompactPrefill, true, false)
CK_W4A8_NT_INSTANCE(WaspM256N256Narrow,      0x20005, WASP, W4WaspNarrowPrefill, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256Short,       0x20007, WASP, W4WaspShortPrefill, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256ShortFk512,  0x20008, WASP, W4WaspFixedK<W4WaspShortPrefill, 512>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256ShortFk768,  0x20009, WASP, W4WaspFixedK<W4WaspShortPrefill, 768>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256ShortFk1024, 0x2000a, WASP, W4WaspFixedK<W4WaspShortPrefill, 1024>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256ShortFk1536, 0x2000b, WASP, W4WaspFixedK<W4WaspShortPrefill, 1536>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256ShortFk2048, 0x2000c, WASP, W4WaspFixedK<W4WaspShortPrefill, 2048>, true, false)

// --- 2. WASP Decode family (WideB512, ProdWaves=4, BatchedA, SplitK, MaskedTail) ---
CK_W4A8_NT_INSTANCE(WaspM128N256P4,            0x20014, WASP, W4WaspM128P4_W8, true, false)
CK_W4A8_NT_INSTANCE(WaspM128BatchedAFlex5,     0x20020, WASP, W4WaspBatchedAFlex<128, 5, 1, 8, true>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N128Wide,          0x20021, WASP, W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 1, true>>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N128Plain,         0x20022, WASP, W4WaspProblem<64, 2, 4>, true, false)
CK_W4A8_NT_INSTANCE(WaspM128N256Plain,         0x20023, WASP, W4WaspProblem<128, 2, 8, false, 1, true>, true, false)

CK_W4A8_NT_INSTANCE(WaspM64P4W4Fk1536,         0x20033, WASP, W4WaspFixedK<W4WaspM64_B4_P4, 1536>, true, false)
CK_W4A8_NT_INSTANCE(WaspM64SplitK2W4,          0x2003a, WASP, W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 2, true>>, true, false)



// --- 3. WASP Masked N-tail / K-tail / Ragged safe family ---
CK_W4A8_NT_INSTANCE(WaspM128KTail,             0x20060, WASP, W4WaspPackedKTail<128, 1, 8>, true, true)
CK_W4A8_NT_INSTANCE(WaspM64KTail,              0x20061, WASP, W4WaspPackedKTail<64, 2, 4>, true, true)
CK_W4A8_NT_INSTANCE(WaspM32KTailW2,            0x20063, WASP, W4WaspPackedKTail<32, 2, 2>, true, true)
CK_W4A8_NT_INSTANCE(WaspM128MaskedNTail,       0x20064, WASP, W4WaspPackedOutput<W4WaspProblem<128, 2, 8, false, 1, true, false, true>>, true, true)
CK_W4A8_NT_INSTANCE(WaspM64MaskedNTail,        0x20065, WASP, W4WaspPackedOutput<W4WaspProblem<64, 2, 4, false, 1, true, false, true>>, true, true)
CK_W4A8_NT_INSTANCE(WaspM32MaskedNTail,        0x20066, WASP, W4WaspPackedOutput<W4WaspProblem<32, 2, 4, false, 1, true, false, true>>, true, true)
CK_W4A8_NT_INSTANCE(WaspM16MaskedNTail,        0x20067, WASP, W4WaspProblem<16, 1, 4, false, 1, true, false, true>, true, true)
CK_W4A8_NT_INSTANCE(WaspRaggedMaskedFallback,  0x20069, WASP, W4WaspPackedOutput<W4WaspProblem<64, 2, 4, true, 1, true, false, true>>, true, true)

// --- 4. WideB Xpose family ---
CK_W4A8_NT_INSTANCE(WideB_M128W8_BO5_EB2_Swz,  0x20100, WIDEB, 128, 8, 1, 2, 512, 128, false, false, false, 5, 19, 4, 2, true)
CK_W4A8_NT_INSTANCE(WideB_M128W4_BO5_EB2_Swz,  0x20101, WIDEB, 128, 4, 1, 2, 512, 128, false, false, false, 5, 18, 2, 2, true)
CK_W4A8_NT_INSTANCE(WideB_M128W8_Sub256_DirectB,  0x20105, WIDEB, 128, 8, 1, 2, 512, 256, false, false, false, 5, 82, 4, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M128W4_BK256_DirectB,   0x20107, WIDEB, 128, 4, 1, 2, 256, 128, false, false, false, 5, 82, 2, 1, true)
CK_W4A8_NT_INSTANCE(WideB_M128_NTail,             0x20108, WIDEB, 128, 4, 1, 2, 512, 128, false, false, true,  5, 18, 2, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M64W4_BO5,           0x20110, WIDEB, 64, 4, 1, 2, 512, 128, false, false, false, 5, 19, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M64W4_BO1_EB2,       0x20112, WIDEB, 64, 4, 1, 2, 512, 128, false, false, false, 1, 19, 2, 2, false)
CK_W4A8_NT_INSTANCE(WideB_M64W4_Sub256_BO1,    0x20113, WIDEB, 64, 4, 1, 2, 512, 256, false, false, false, 1, 18, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M64W4_BK256_BO1,     0x20114, WIDEB, 64, 4, 1, 2, 256, 128, false, false, false, 1, 51, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M64_KTail,           0x20116, WIDEB, 64, 4, 1, 2, 256, 128, false, true,  false, 1, 3,  0, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M64_NTail,           0x20117, WIDEB, 64, 4, 1, 2, 512, 256, false, false, true,  5, 18, 2, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M64W8_BO1,              0x20119, WIDEB, 64, 8, 1, 2, 512, 128, false, false, false, 1, 19, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M64W4_BK256_BO5_Swz,    0x2011a, WIDEB, 64, 4, 1, 2, 256, 128, false, false, false, 5, 18, 2, 1, true)
CK_W4A8_NT_INSTANCE(WideB_M64W4_Sub256_BO5_Swz,   0x2011b, WIDEB, 64, 4, 1, 2, 512, 256, false, false, false, 5, 19, 2, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M64W8_Sub256_BO5_Swz,   0x2011c, WIDEB, 64, 8, 1, 2, 512, 256, false, false, false, 5, 19, 2, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M32W4_Sub256_BO5,    0x20120, WIDEB, 32, 4, 1, 2, 512, 256, false, false, false, 5, 19, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_BO1,           0x20121, WIDEB, 32, 4, 1, 2, 512, 128, false, false, false, 1, 275, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_Sub256_BO1,    0x20123, WIDEB, 32, 4, 1, 2, 512, 256, false, false, false, 1, 272, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_Sub256_BO1_X18,0x20124, WIDEB, 32, 4, 1, 2, 512, 256, false, false, false, 1, 274, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_N1_BO1,        0x20125, WIDEB, 32, 4, 1, 1, 512, 128, false, false, false, 1, 275, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_BO1_EB2,          0x2012c, WIDEB, 32, 4, 1, 2, 512, 128, false, false, false, 1, 19, 2, 2, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_NTail,         0x20127, WIDEB, 32, 4, 1, 2, 512, 256, false, false, true,  5, 18, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_N1_Sub256,        0x20129, WIDEB, 32, 4, 1, 1, 512, 256, false, false, false, 1, 16, 2, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_BatchXpose,       0x2012d, WIDEB, 32, 4, 1, 2, 512, 128, false, false, false, 1, 307, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_N1_Sub256_Swz,     0x2012f, WIDEB, 32, 4, 1, 1, 512, 256, false, false, false, 5, 19, 1, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M16W4_N1_BO1,        0x20132, WIDEB, 16, 4, 1, 1, 512, 128, false, false, false, 1, 275, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W4_Sub256_BO1,    0x20133, WIDEB, 16, 4, 1, 2, 512, 256, false, false, false, 1, 272, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_Sub256_BO1,  0x20134, WIDEB, 16, 2, 2, 2, 512, 256, false, false, false, 1, 16, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W4_Sub256_MaskM,  0x20135, WIDEB, 16, 4, 1, 2, 512, 256, true,  false, false, 1, 16, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_Sub256_MaskM,0x20136, WIDEB, 16, 2, 2, 2, 512, 256, true,  false, false, 1, 16, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W4_NTail,         0x20137, WIDEB, 16, 4, 1, 2, 512, 128, false, false, true,  1, 0,  0, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W4_KTail_MaskM,   0x20139, WIDEB, 16, 4, 1, 2, 512, 128, false, true,  false, 1, 307, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W2_N1_BK256_DirectB,  0x2013c, WIDEB, 16, 2, 1, 1, 256, 128, true, false, false, 5, 82, 1, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_N1_DirectB,      0x20140, WIDEB, 16, 2, 2, 1, 512, 128, true, false, false, 1, 82, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W2_BK256_DirectB_Slc,       0x20141, WIDEB, 16, 2, 1, 2, 256, 128, true, false, false, 1, 210, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_N1_DirectB_Slc,        0x20142, WIDEB, 16, 2, 2, 1, 512, 128, true, false, false, 1, 210, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_Sub256_Slc,            0x20143, WIDEB, 16, 2, 2, 2, 512, 256, true, false, false, 1, 144, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W4_N1_Sub256_DirectB_Slc,   0x20144, WIDEB, 16, 4, 1, 1, 512, 256, true, false, false, 1, 210, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_N1_DirectB_Slc,          0x20146, WIDEB, 32, 4, 1, 1, 512, 128, false, false, false, 1, 466, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M32W4_BK256_DirectB_Slc,       0x20147, WIDEB, 32, 4, 1, 2, 256, 128, false, false, false, 1, 466, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M64W8_N1_BK256_DirectB_Slc,    0x20148, WIDEB, 64, 8, 1, 1, 256, 128, false, false, false, 1, 210, 2, 0, false)
// Fixed short-K prefetch. The last argument is the exact number of BK stages.
CK_W4A8_NT_INSTANCE(WideB_M16W2_BK256_P2,     0x20149, WIDEB, 16, 2, 1, 1, 256, 128, false, false, false, 6,  82, 1, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M32W4_BK256_P2_Slc, 0x2014a, WIDEB, 32, 4, 1, 1, 256, 128, false, false, false, 6, 210, 1, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M32W4_BK256_P3,     0x2014b, WIDEB, 32, 4, 1, 1, 256, 128, false, false, false, 6,  82, 1, 0, true, 3)
CK_W4A8_NT_INSTANCE(WideB_M16W4_BK512_P2,     0x2014c, WIDEB, 16, 4, 1, 1, 512, 256, false, false, false, 6,  82, 1, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M16W4_BK512_P3,     0x2014d, WIDEB, 16, 4, 1, 1, 512, 256, false, false, false, 6, 274, 1, 0, true, 3)
CK_W4A8_NT_INSTANCE(WideB_M16W4_BK512_P3_Slc, 0x2014e, WIDEB, 16, 4, 1, 1, 512, 256, false, false, false, 6, 210, 1, 0, true, 3)
CK_W4A8_NT_INSTANCE(WideB_M16W4_BK512_P4_Slc, 0x2014f, WIDEB, 16, 4, 1, 1, 512, 256, false, false, false, 6, 210, 1, 0, true, 4)
// Fixed stages per K partition. All waves share the output reduction.
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_BK512_P2_Slc, 0x20150, WIDEB, 16, 2, 2, 1, 512, 256, true, false, false, 6, 210, 1, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M16W2K3_BK256_P3_Slc, 0x20151, WIDEB, 16, 2, 3, 1, 256, 128, true, false, false, 6, 210, 1, 0, true, 3)

// One LDS write phase per 512-wide A tile, double-buffered in registers.
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_FullA_P2_Slc, 0x20152, WIDEB, 16, 2, 2, 1, 512, 512, false, false, false, 6, 210, 1, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_FullA_P2,     0x20153, WIDEB, 16, 2, 2, 1, 512, 512, false, false, false, 6,  82, 1, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M16W2K2_FullA_P4_Slc, 0x20155, WIDEB, 16, 2, 2, 1, 512, 512, false, false, false, 6, 210, 1, 0, true, 4)
// Non-power-of-two wave counts use masked N tails and four A-loading waves.
CK_W4A8_NT_INSTANCE(WideB_M32W7_N2_Sub128,      0x20157, WIDEB, 32, 7, 1, 2, 512, 128, false, false, true, 1, 18, 2, 0, false)

// Seven waves cover 112 columns, with masked N tails and B-first MMAC.
CK_W4A8_NT_INSTANCE(WideB_M16W7_N1_Sub256,     0x20158, WIDEB, 16, 7, 1, 1, 512, 256, false, false, true, 1, 274, 1, 0, false)
CK_W4A8_NT_INSTANCE(WideB_M16W7_N1_Sub256_Slc, 0x20159, WIDEB, 16, 7, 1, 1, 512, 256, false, false, true, 1, 402, 1, 0, false)

// Short fixed loops reuse the single-A and ping-pong B pipelines.
CK_W4A8_NT_INSTANCE(WideB_M64W4_BK256_DirectB_F4, 0x2015a, WIDEB, 64, 4, 1, 2, 256, 128, false, false, false, 5, 338, 2, 0, true, 4)
CK_W4A8_NT_INSTANCE(WideB_M64W4_Sub256_F2,         0x2015b, WIDEB, 64, 4, 1, 2, 512, 256, false, false, false, 5, 275, 2, 0, true, 2)
CK_W4A8_NT_INSTANCE(WideB_M64W4_Sub256_F3,         0x2015c, WIDEB, 64, 4, 1, 2, 512, 256, false, false, false, 5, 274, 2, 0, true, 3)
CK_W4A8_NT_INSTANCE(WideB_M64W4_Sub256_LdsPrefetch,0x2015f, WIDEB, 64, 4, 1, 2, 512, 256, false, false, false, 5, 275, 3, 0, true)
CK_W4A8_NT_INSTANCE(WideB_M64W8_Sub256_LdsPrefetch,0x20160, WIDEB, 64, 8, 1, 2, 512, 256, false, false, false, 5, 275, 3, 0, true)

// --- 5. Wave K-Parts family ---
CK_W4A8_NT_INSTANCE(WaveKParts_M16N4_K4_BK128,        0x20202, WAVE_KPART, 16, 4, 4, 128, false, true,  false, true)
CK_W4A8_NT_INSTANCE(WaveKParts_M32N4_K2_BK256,        0x20203, WAVE_KPART, 32, 2, 4, 256, false, true,  false)
// Parallel reduction, followed by optional exact stages per wave for dense K.
CK_W4A8_NT_INSTANCE(WaveKParts_M16N2_K4_Tail, 0x20205, WAVE_KPART, 16, 4, 2, 256, true, true,  false, true)
CK_W4A8_NT_INSTANCE(WaveKParts_M16N2_K3_S2,   0x20206, WAVE_KPART, 16, 3, 2, 512, true, false, false, true, 2)
CK_W4A8_NT_INSTANCE(WaveKParts_M16N2_K4_S2,   0x20207, WAVE_KPART, 16, 4, 2, 512, true, false, false, true, 2)
CK_W4A8_NT_INSTANCE(WaveKParts_M16N2_K5_S2,   0x20208, WAVE_KPART, 16, 5, 2, 512, true, false, false, true, 2)
CK_W4A8_NT_INSTANCE(WaveKParts_M16N2_K4_S3,   0x20209, WAVE_KPART, 16, 4, 2, 512, true, false, false, true, 3)
CK_W4A8_NT_INSTANCE(WaveKParts_M16N2_K7_S2,   0x2020a, WAVE_KPART, 16, 7, 2, 512, true, false, false, true, 2)

// --- 6. Small-M Register, Compact, Dot, OneRow, KTile & Fallback family ---
CK_W4A8_NT_INSTANCE(CompactM2_N2_K256,         0x20300, DECODE, launch_compact_decode<BF, 2, 256, 2>)
CK_W4A8_NT_INSTANCE(CompactM2_N2_K512,         0x20301, DECODE, launch_compact_decode<BF, 2, 512, 2>)
CK_W4A8_NT_INSTANCE(CompactM4_N2_K256,         0x20302, DECODE, launch_compact_decode<BF, 2, 256, 4>)
CK_W4A8_NT_INSTANCE(CompactM4_N4_K512,         0x20303, DECODE, launch_compact_decode<BF, 4, 512, 4>)
CK_W4A8_NT_INSTANCE(CompactM8_N4_K256_P9,      0x2030e, DECODE, launch_register_decode<BF, W4a8Tile<1, 4, 1, 9, 9>, 256, true, true, false, false, 8>)
CK_W4A8_NT_INSTANCE(CompactM8_N2_K256,         0x20305, DECODE, launch_compact_decode<BF, 2, 256, 8>)
CK_W4A8_NT_INSTANCE(CompactM8_N4_K512,         0x20306, DECODE, launch_compact_decode<BF, 4, 512, 8>)
CK_W4A8_NT_INSTANCE(CompactM8_N2_K256_P12,     0x2030b, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 12, 12>, 256, true, true, false, false, 8>)
CK_W4A8_NT_INSTANCE(CompactM2_N2_K256_P9,      0x2030c, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 9, 9>, 256, true, true, false, false, 2>)
CK_W4A8_NT_INSTANCE(CompactM4_N2_K256_P9,      0x2030d, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 9, 9>, 256, true, true, false, false, 4>)
CK_W4A8_NT_INSTANCE(CompactM2_N2_K512_DirectB,   0x2030f, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 8, 8>, 512, true, false, false, false, 2>)

CK_W4A8_NT_INSTANCE(Reg_Narrow_K256,           0x20310, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 8, 8>, 256, true, true, false, false, 0>)
CK_W4A8_NT_INSTANCE(Reg_Tile4_K128,            0x20313, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 4>, 128, true, true, false, false, 0>)
CK_W4A8_NT_INSTANCE(Reg_Tile4_K256,            0x20314, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 4>, 256, true, true, false, false, 0>)
CK_W4A8_NT_INSTANCE(Reg_Tile4_K1024,           0x20316, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 4>, 1024, true, true, false, false, 0>)
CK_W4A8_NT_INSTANCE(Reg_Tile4_K128_Safe,       0x20318, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 4>, 128, true, false, true, false, 0>)
CK_W4A8_NT_INSTANCE(Reg_N64_K512,              0x20319, DECODE, launch_register_decode<BF, W4a8Tile<1, 4, 1, 4>, 512, true, true, false, false, 0>)

CK_W4A8_NT_INSTANCE(OneRow_K8W2,               0x20320, DECODE, launch_one_row<BF, 8, 2>)
CK_W4A8_NT_INSTANCE(OneRow_K16W4,              0x20321, DECODE, launch_one_row<BF, 16, 4>)
CK_W4A8_NT_INSTANCE(OneRow_K16W2,              0x20322, DECODE, launch_one_row<BF, 16, 2>)
CK_W4A8_NT_INSTANCE(OneRowStep16_K16W2U4,      0x20324, DECODE, launch_one_row_step16<BF, 16, 2, 4>)

CK_W4A8_NT_INSTANCE(Dot_M1_K16,                0x20330, DECODE, launch_dot<BF, 16, 1>)
CK_W4A8_NT_INSTANCE(Dot_M1_K32,                0x20331, DECODE, launch_dot<BF, 32, 1>)
CK_W4A8_NT_INSTANCE(Dot_M4_K8,                 0x20334, DECODE, launch_dot<BF, 8, 4>)

CK_W4A8_NT_INSTANCE(Tiled_1x2W4,               0x20343, DECODE, launch_tiled<BF, 1, 2, 4>)
CK_W4A8_NT_INSTANCE(Tiled_2x4W2,               0x20344, DECODE, launch_tiled<BF, 2, 4, 2>)
CK_W4A8_NT_INSTANCE(Fallback_Elem,             0x20345, DECODE, launch_fallback_elem<BF>)
CK_W4A8_NT_INSTANCE(CompactM2_N2_K256_NTail,   0x20346, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 8, 8>, 256, true, true, false, true, 2>)
CK_W4A8_NT_INSTANCE(CompactM4_N2_K256_NTail,   0x20347, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 8, 8>, 256, true, true, false, true, 4>)
CK_W4A8_NT_INSTANCE(CompactM8_N2_K256_NTail,   0x20348, DECODE, launch_register_decode<BF, W4a8Tile<1, 2, 1, 8, 8>, 256, true, true, false, true, 8>)
