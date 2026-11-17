// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "int8_nn_problem.hpp"
#include "int8_nn_block_policy.hpp"
#include "int8_nn_scale_policy.hpp"

namespace ck_tile {

// Double-buffered 16-bit LDS shuffle + 16B (8-element) global store epilogue
// for Ring4Deep INT8 NN matrix pipelines.
template <int RM, int RN, int WM, int WN, bool Pad, int LdsBytes, typename OutDataType>
struct Int8NNRing4Epilogue
{
    using V4 = ext_vector_t<int, 4>;

    template <class AccArray>
    CK_TILE_DEVICE static void run(const Int8NNDecodeArgs& d,
                                   unsigned char* storage,
                                   AccArray& acc,
                                   int mb,
                                   int nb,
                                   int wave,
                                   int lane)
    {
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        const int wave_s = __builtin_amdgcn_readfirstlane(wave);
        const int wm_s   = wave_s / WN;
        const int wn_s   = wave_s % WN;
        const int mb_s   = __builtin_amdgcn_readfirstlane(mb);
        const int nb_s   = __builtin_amdgcn_readfirstlane(nb);
        constexpr int LdsEpiPitch   = 40; // uint16_t elements (80 bytes/row, 16B aligned)
        constexpr int LdsEpiWaveU16 = 16 * LdsEpiPitch;
        static_assert(2 * WM * WN * LdsEpiWaveU16 * static_cast<int>(sizeof(uint16_t)) <= LdsBytes);
        auto* epi0 = reinterpret_cast<uint16_t*>(storage) + wave_s * (2 * LdsEpiWaveU16);
        auto* epi1 = epi0 + LdsEpiWaveU16;

        float sa_r[RM];
        const int m_acc = mb_s + wm_s * RM * 16 + (lane % 16);
#pragma unroll
        for (int r = 0; r < RM; ++r)
        {
            const int m = m_acc + r * 16;
            sa_r[r]     = (m < d.m) ? d.scale_a[m] : 0.0f;
        }

        const int epi_row = lane / 4;
        const int epi_col = (lane % 4) * 8;
        auto read_store_tile_16b = [&](int r, int c0, const uint16_t* src) {
            const int m = mb_s + wm_s * RM * 16 + r * 16 + epi_row;
            const int n = nb_s + wn_s * RN * 16 + c0 * 16 + epi_col;
            V4 v128;
            __builtin_memcpy(&v128, src + epi_row * LdsEpiPitch + epi_col, sizeof(v128));
            if (m < d.m)
            {
                auto* out_row = static_cast<OutDataType*>(d.c) + static_cast<long long>(m) * d.sc;
                if (!Pad || n + 7 < d.n)
                {
                    __builtin_memcpy(out_row + n, &v128, sizeof(v128));
                }
                else
                {
                    uint16_t vals[8];
                    __builtin_memcpy(vals, &v128, sizeof(vals));
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                    {
                        if (n + k < d.n)
                            out_row[n + k] = bit_cast<OutDataType>(vals[k]);
                    }
                }
            }
        };

        static_assert(RM % 2 == 0);
#pragma unroll
        for (int c0 = 0; c0 < RN; c0 += 2)
        {
            float sb[2][4];
#pragma unroll
            for (int c = 0; c < 2; ++c)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n = nb_s + wn_s * RN * 16 + (c0 + c) * 16 + (lane / 16) + j * 4;
                    sb[c][j]    = (n < d.n) ? d.scale_b[n] : 0.0f;
                }
            }
            auto write_tile_u16 = [&](int r, uint16_t* dst) {
                const float sa     = sa_r[r];
                const int row_base = (lane % 16) * LdsEpiPitch + (lane / 16);
#pragma unroll
                for (int c = 0; c < 2; ++c)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        dst[row_base + c * 16 + j * 4] =
                            scale_elem_to_u16<OutDataType>(acc[r][c0 + c][j], sa, sb[c][j]);
                    }
                }
            };
#pragma unroll
            for (int r = 0; r < RM; r += 2)
            {
                write_tile_u16(r, epi0);
                write_tile_u16(r + 1, epi1);
                asm volatile("s_waitcnt lgkmcnt(8)" ::: "memory");
                read_store_tile_16b(r, c0, epi0);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                read_store_tile_16b(r + 1, c0, epi1);
                if (r + 2 < RM || c0 + 2 < RN)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
};

// Epilogue for BK=64 DecodeMatrix64 pipeline (supports StoreColumns=1/4/0/default).
template <int RM, int RN, int WM, int WN, int StoreColumns, typename OutDataType>
struct Int8NNDecode64Epilogue
{
    using V4 = ext_vector_t<int, 4>;

    template <class AccArray>
    CK_TILE_DEVICE static void run(const Int8NNDecodeArgs& d,
                                   unsigned char* storage,
                                   AccArray& acc,
                                   int mb,
                                   int nb,
                                   int wave,
                                   int lane)
    {
        if constexpr (StoreColumns == 4 || StoreColumns == 0)
            asm volatile("s_barrier" ::: "memory");

        const int wave_s         = __builtin_amdgcn_readfirstlane(wave);
        const int wm_s           = wave_s / WN;
        const int wn_s           = wave_s % WN;
        const int mb_s           = __builtin_amdgcn_readfirstlane(mb);
        const int nb_s           = __builtin_amdgcn_readfirstlane(nb);
        const unsigned sc_bytes  = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(d.sc) * 2u);
        const int m_wave_base    = mb_s + wm_s * RM * 16;
        const long long rem_rows = static_cast<long long>(d.m) - m_wave_base;
        if (rem_rows <= 0)
            return;
        const unsigned long long rem_bytes =
            static_cast<unsigned long long>(rem_rows) * static_cast<unsigned>(sc_bytes);
        const unsigned cr_bytes =
            rem_bytes > 0xffffffffull ? 0xffffffffu : static_cast<unsigned>(rem_bytes);
        const auto cr = Int8NNBlockPolicy::resource(
            static_cast<OutDataType*>(d.c) + static_cast<long long>(m_wave_base) * d.sc, cr_bytes);
        const unsigned vaddr = static_cast<unsigned>(lane / 16) * sc_bytes +
                               static_cast<unsigned>(nb_s + wn_s * RN * 16 + (lane % 16)) * 2u;

        if constexpr (StoreColumns == 1)
        {
            float column_scale[RN];
            static_for<0, RN, 1>{}([&](auto c) {
                column_scale[c] = d.scale_b[nb_s + wn_s * RN * 16 + c * 16 + lane % 16];
            });

            static_for<0, RM * 4, 1>{}([&](auto row_fragment) {
                constexpr int r         = decltype(row_fragment)::value / 4;
                constexpr int j         = decltype(row_fragment)::value % 4;
                constexpr int RowOffset = r * 16 + j * 4;
                const int row           = RowOffset + lane / 16;
                if (row < rem_rows)
                {
                    const float row_scale = d.scale_a[m_wave_base + row];
                    const unsigned soff   = RowOffset * sc_bytes;
                    static_for<0, RN, 1>{}([&](auto c) {
                        const float value =
                            static_cast<float>(acc[r][c][j]) * (row_scale * column_scale[c]);
                        Int8NNBlockPolicy::buffer_store_short<decltype(c)::value * 32>(
                            bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(value)),
                            vaddr,
                            cr,
                            soff);
                    });
                }
            });
        }
        else if constexpr (StoreColumns == 4 || StoreColumns == 0)
        {
            auto* tile           = reinterpret_cast<uint16_t*>(storage) + wave * 256;
            const int output_row = lane / 4;
            const int output_col = (lane % 4) * 4;
            float column_scale[RN];
            static_for<0, RN, 1>{}([&](auto c) {
                column_scale[c] = d.scale_b[nb_s + wn_s * RN * 16 + c * 16 + lane % 16];
            });
            float row_scale[RM * 4];
            static_for<0, RM * 4, 1>{}([&](auto q) {
                constexpr int FragmentRow =
                    (decltype(q)::value / 4) * 16 + (decltype(q)::value % 4) * 4;
                const int row = FragmentRow + lane / 16;
                row_scale[q]  = row < rem_rows ? d.scale_a[m_wave_base + row] : 0.0f;
            });

            static_for<0, RM * RN, 1>{}([&](auto tile_index) {
                constexpr int r = decltype(tile_index)::value / RN;
                constexpr int c = decltype(tile_index)::value % RN;
                static_for<0, 4, 1>{}([&](auto j) {
                    const int row     = lane / 16 + j * 4;
                    const float value = static_cast<float>(acc[r][c][decltype(j)::value]) *
                                        (row_scale[r * 4 + j] * column_scale[c]);
                    tile[row * 16 + lane % 16] =
                        bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(value));
                });
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                uint64_t packed;
                __builtin_memcpy(&packed, tile + lane * 4, sizeof(packed));
                const int row = r * 16 + output_row;
                if (row < rem_rows)
                {
                    const int n           = nb_s + wn_s * RN * 16 + c * 16 + output_col;
                    const unsigned offset = static_cast<unsigned>(row) * sc_bytes +
                                            static_cast<unsigned>(n) * 2;
                    const V4 store_resource = cr;
                    asm volatile("buffer_store_dwordx2 %0, %1, %2, 0 offen"
                                 :
                                 : "v"(packed), "v"(offset), "s"(store_resource)
                                 : "memory");
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            });
        }
        else
        {
            float sb[RN];
            static_for<0, RN, 1>{}([&](auto c_idx) {
                constexpr int c = decltype(c_idx)::value;
                const int col   = nb_s + wn_s * RN * 16 + c * 16 + (lane % 16);
                sb[c]           = (col < d.n) ? d.scale_b[col] : 0.0f;
            });
            static_for<0, RM, 1>{}([&](auto r_idx) {
                constexpr int r = decltype(r_idx)::value;
                static_for<0, 4, 1>{}([&](auto j_idx) {
                    constexpr int j   = decltype(j_idx)::value;
                    const int cur_row = r * 16 + j * 4 + (lane / 16);
                    if (cur_row < rem_rows)
                    {
                        const float sa      = d.scale_a[m_wave_base + cur_row];
                        const unsigned soff = __builtin_amdgcn_readfirstlane(
                            static_cast<unsigned>(r * 16 + j * 4) * sc_bytes);
                        static_for<0, RN, 1>{}([&](auto c_idx) {
                            constexpr int c   = decltype(c_idx)::value;
                            const int col     = nb_s + wn_s * RN * 16 + c * 16 + (lane % 16);
                            uint16_t val      = 0;
                            if (col < d.n)
                            {
                                const float f = static_cast<float>(acc[r][c][j]) * (sa * sb[c]);
                                val           = bit_cast<uint16_t>(int8_nn_scale_out<OutDataType>(f));
                            }
                            const uint16_t other = __shfl_down(val, 1, 64);
                            if ((lane & 1) == 0 && col < d.n)
                            {
                                if (col + 1 < d.n)
                                {
                                    const uint32_t packed =
                                        (static_cast<uint32_t>(other) << 16) |
                                        static_cast<uint32_t>(val);
                                    Int8NNBlockPolicy::buffer_store_int32<static_cast<unsigned>(c * 32)>(
                                        static_cast<int>(packed), vaddr, cr, soff);
                                }
                                else
                                {
                                    Int8NNBlockPolicy::buffer_store_short<static_cast<unsigned>(c * 32)>(
                                        val, vaddr, cr, soff);
                                }
                            }
                        });
                    }
                });
            });
        }
    }
};

} // namespace ck_tile
