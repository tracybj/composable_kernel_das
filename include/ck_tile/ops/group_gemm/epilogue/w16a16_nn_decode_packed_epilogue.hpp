// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include "ck_tile/ops/group_gemm/epilogue/w16a16_nn_v7_epilogue.hpp"
#include "ck_tile/ops/group_gemm/pipeline/bf16_convert.hpp"

namespace ck_tile {

// Packed writeback for decode and the uniform BF16 NN pipeline.
template <typename G, typename AccTile>
struct GroupedGemmV7DecodePackedBf16Epilogue
{
    using ODataType = bf16_t;
    using DsDataType = tuple<>;
    using DsLayout = tuple<>;
    using StoreVector = v7u_epi_detail::u32x4;
    static constexpr index_t NumDTensor = 0;
    static constexpr auto MemoryOperation = memory_operation_enum::set;

    static constexpr unsigned kVectorBytes = 16;
    static constexpr unsigned kRowBytes = G::kWaveTileN * sizeof(bf16_t);

    // The uniform tile uses all 64 KiB for two 16-row slices per wave.
    // XOR the column instead of padding the rows to keep each slice at 4 KiB.
    static constexpr bool kUniform = std::is_same_v<G, V7UniformGeometry>;
    static_assert(!kUniform || v7u_epi_detail::kStoreOffset<G> == 0);
    static constexpr unsigned kRowPitch = kRowBytes + (kUniform ? 0 : kVectorBytes);
    static constexpr unsigned kSliceBytes = 16 * kRowPitch;
    static constexpr unsigned kUnitsPerRow = kRowBytes / kVectorBytes;
    static constexpr unsigned kRowsPerRead = G::kWaveSize / kUnitsPerRow;
    static constexpr unsigned kReadsPerLane = 16 / kRowsPerRead;
    static constexpr unsigned kWaveColumns = G::kBlockN / G::kWaveTileN;
    static constexpr unsigned kSlicesPerBatch = G::kMTilesPerWave % 2 == 0 ? 2 : 1;
    static_assert(16 % kRowsPerRead == 0 && G::kWaveSize % kUnitsPerRow == 0);
    static_assert(G::kMTilesPerWave % kSlicesPerBatch == 0);
    static_assert(kSlicesPerBatch * kSliceBytes * G::kWaves <=
                  static_cast<unsigned>(G::kLdsBytes));

    // XOR only the pair index. Bit zero must stay intact since ds_write2
    // writes the second vector exactly 16 bytes after the first.
    CK_TILE_HOST_DEVICE static constexpr unsigned vector_index(unsigned row, unsigned column)
    {
        if constexpr(kUniform)
        {
            static_assert(kUnitsPerRow == 16);
            return column ^ (row & 6u);
        }
        return column;
    }

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static uint32_t pack(float first, float second)
    {
        return f32x2_to_bf16x2_rne_safe(first, second);
    }

    // Cooperative and uniform tiles may have a partial last block.
    template <bool Guarded = false, bool CheckNan = true>
    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void*)
    {
        // Uniform direct-to-LDS loads must drain before any wave reuses the ring.
        if constexpr(kUniform)
            v7u::wait_all_buffer_data_arrived<true>(0);

        const unsigned wave = threadIdx.x / G::kWaveSize;
        const unsigned lane = threadIdx.x % G::kWaveSize;
        const unsigned slab = v7u_epi_detail::kStoreOffset<G> + wave * kSlicesPerBatch * kSliceBytes;
        const unsigned write_base = slab + (lane % 16) * kRowPitch + (lane / 16) * 4;
        const index_t wave_row = p.m_start + static_cast<index_t>(wave / kWaveColumns) * G::kWaveTileM;
        const index_t wave_col = p.n_start + static_cast<index_t>(wave % kWaveColumns) * G::kWaveTileN;
        auto* const out = static_cast<bf16_t*>(p.d_ptr);

#pragma unroll
        for(index_t m = 0; m < G::kMTilesPerWave; m += kSlicesPerBatch)
        {
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(index_t n = 0; n < G::kNTilesPerWave; ++n)
                {
                    const auto values = acc.v[(m + slice) * G::kNTilesPerWave + n];
                    const auto encode = [](float x, float y) {
                        if constexpr(CheckNan)
                            return pack(x, y);
                        else
                            return f32x2_to_bf16x2_rne_no_nan(x, y);
                    };
                    const uint32_t first  = encode(values[0], values[1]);
                    const uint32_t second = encode(values[2], values[3]);
                    const unsigned addr =
                        write_base + slice * kSliceBytes +
                        vector_index(lane % 16, static_cast<unsigned>(n) * 2) * kVectorBytes;
                    asm volatile("ds_write2_b32 %0, %1, %2 offset1:4"
                                 ::"v"(addr), "v"(first), "v"(second) : "memory");
                }
            }
            v7u::wait_lds_data_arrived<false>(0);

            StoreVector segments[kSlicesPerBatch][kReadsPerLane];
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(unsigned j = 0; j < kReadsPerLane; ++j)
                {
                    const unsigned row = lane / kUnitsPerRow + kRowsPerRead * j;
                    const unsigned column = lane % kUnitsPerRow;
                    segments[slice][j] = v7u_epi_detail::ds_read_b128(
                        slab + slice * kSliceBytes + row * kRowPitch +
                        vector_index(row, column) * kVectorBytes);
                }
            }
            // The register permutes must remain behind the wait for the inline LDS reads.
            v7u::wait_lds_data_arrived<false>(0);
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(unsigned j = 0; j < kReadsPerLane; ++j)
                {
                    const auto v = segments[slice][j];
                    const StoreVector contiguous{
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x05040100)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x05040100)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x07060302)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x07060302))};
                    const index_t row =
                        wave_row + (m + static_cast<index_t>(slice)) * 16 +
                        static_cast<index_t>(lane / kUnitsPerRow + kRowsPerRead * j);
                    const index_t column = wave_col + static_cast<index_t>(lane % kUnitsPerRow) * 8;
                    if constexpr(Guarded || kUniform)
                    {
                        if(row >= p.m)
                            continue;
                        auto* const dst = &out[static_cast<long_index_t>(row) * p.d_stride + column];
                        if constexpr(kUniform)
                            __builtin_memcpy(dst, &contiguous, sizeof(contiguous));
                        else if((reinterpret_cast<uintptr_t>(dst) & (kVectorBytes - 1)) == 0)
                            __builtin_memcpy(__builtin_assume_aligned(dst, kVectorBytes),
                                             &contiguous, sizeof(contiguous));
                        else
                            __builtin_memcpy(dst, &contiguous, sizeof(contiguous));
                    }
                    else
                    {
                        auto* const dst = &out[row * p.d_stride + column];
                        __builtin_memcpy(__builtin_assume_aligned(dst, kVectorBytes),
                                         &contiguous, sizeof(contiguous));
                    }
                }
            }
        }
    }
};

// With reversed MMAC operands, lane % 16 owns contiguous output columns.
template <typename G, typename AccTile>
struct GroupedGemmV7TransposedBf16Epilogue
{
    using ODataType = bf16_t;
    using DsDataType = tuple<>;
    using DsLayout = tuple<>;
    static constexpr index_t NumDTensor = 0;
    static constexpr auto MemoryOperation = memory_operation_enum::set;
    static constexpr int kWaveColumns = G::kBlockN / G::kWaveTileN;
    static_assert(G::kBlockN % G::kWaveTileN == 0 && G::kWaves % kWaveColumns == 0);
    static_assert(G::kWaveTileM * (G::kWaves / kWaveColumns) == G::kBlockM);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void*)
    {
        const index_t wave = threadIdx.x / G::kWaveSize;
        const index_t lane = threadIdx.x % G::kWaveSize;
        const index_t first_row = p.m_start + (wave / kWaveColumns) * G::kWaveTileM + lane / 16;
        const index_t column = p.n_start + (wave % kWaveColumns) * G::kWaveTileN + lane % 16;
        auto* const out = static_cast<bf16_t*>(p.d_ptr);

        static_for<0, G::kMmacPerStage * 4, 1>{}([&](auto vi) {
            constexpr int v = decltype(vi)::value;
            constexpr int n = v % G::kNTilesPerWave;
            constexpr int component = (v / G::kNTilesPerWave) % 4;
            constexpr int m = v / (4 * G::kNTilesPerWave);
            const index_t row = first_row + 16 * m + 4 * component;
            auto* dst = out + static_cast<long_index_t>(row) * p.d_stride + column;
            const auto bits = f32_to_bf16_rne_safe_hi(
                acc.v[m * G::kNTilesPerWave + n][component]);
            asm volatile("global_store_short_d16_hi %0, %1, off offset:%2"
                         :: "v"(dst), "v"(bits), "n"(16 * sizeof(bf16_t) * n) : "memory");
        });
    }
};

// Generalized packed FP16 RNE writeback supporting partial M tiles and optional ring barrier drain.
template <typename G, typename AccTile, bool FullTile = false, bool DrainRing = true>
struct GroupedGemmV7DecodePackedFp16Epilogue
{
    using ODataType = half_t;
    using DsDataType = tuple<>;
    using DsLayout = tuple<>;
    using StoreVector = v7u_epi_detail::u32x4;
    static constexpr index_t NumDTensor = 0;
    static constexpr auto MemoryOperation = memory_operation_enum::set;

    static constexpr unsigned kVectorBytes = 16;
    static constexpr unsigned kRowBytes = static_cast<unsigned>(G::kWaveTileN) * sizeof(half_t);
    static constexpr unsigned kRowPitch = kRowBytes + kVectorBytes;
    static constexpr unsigned kSliceBytes = 16 * kRowPitch;
    static constexpr unsigned kUnitsPerRow = kRowBytes / kVectorBytes;
    static constexpr unsigned kRowsPerRead = static_cast<unsigned>(G::kWaveSize) / kUnitsPerRow;
    static constexpr unsigned kReadsPerLane = 16 / kRowsPerRead;
    static constexpr unsigned kWaveColumns = static_cast<unsigned>(G::kBlockN / G::kWaveTileN);
    static constexpr unsigned kSlicesPerBatch =
        (G::kMTilesPerWave % 2 == 0 &&
         2u * kSliceBytes * static_cast<unsigned>(G::kWaves) <= static_cast<unsigned>(G::kLdsBytes))
            ? 2u
            : 1u;
    static_assert(16 % kRowsPerRead == 0 && G::kWaveSize % kUnitsPerRow == 0);
    static_assert(G::kMTilesPerWave % kSlicesPerBatch == 0);
    static_assert(kSlicesPerBatch * kSliceBytes * static_cast<unsigned>(G::kWaves) <=
                  static_cast<unsigned>(G::kLdsBytes));

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }

    CK_TILE_DEVICE static uint32_t pack(float first, float second)
    {
        const uint16_t lo = bit_cast<uint16_t>(__float2half(first));
        const uint16_t hi = bit_cast<uint16_t>(__float2half(second));
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }

    CK_TILE_DEVICE static void store_tile(const V7UniformTileParams& p,
                                          const AccTile& acc,
                                          void*)
    {
        if constexpr(DrainRing)
        {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }

        const unsigned wave = threadIdx.x / G::kWaveSize;
        const unsigned lane = threadIdx.x % G::kWaveSize;
        const index_t wave_row = p.m_start + static_cast<index_t>(wave / kWaveColumns) * G::kWaveTileM;
        if(!FullTile && wave_row >= p.m)
            return;

        const unsigned slab = v7u_epi_detail::kStoreOffset<G> + wave * kSlicesPerBatch * kSliceBytes;
        const unsigned write_base = slab + (lane % 16) * kRowPitch + (lane / 16) * 4;
        const index_t wave_col = p.n_start + static_cast<index_t>(wave % kWaveColumns) * G::kWaveTileN;
        auto* const out = static_cast<half_t*>(p.d_ptr);

#pragma unroll
        for(index_t m = 0; m < G::kMTilesPerWave; m += kSlicesPerBatch)
        {
            if(!FullTile && wave_row + m * 16 >= p.m)
                break;

#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(index_t n = 0; n < G::kNTilesPerWave; ++n)
                {
                    const auto values = acc.v[(m + slice) * G::kNTilesPerWave + n];
                    const uint32_t first = pack(values[0], values[1]);
                    const uint32_t second = pack(values[2], values[3]);
                    const unsigned addr =
                        write_base + slice * kSliceBytes + static_cast<unsigned>(n) * 32;
                    asm volatile("ds_write2_b32 %0, %1, %2 offset1:4"
                                 ::"v"(addr), "v"(first), "v"(second) : "memory");
                }
            }
            v7u::wait_lds_data_arrived<false>(0);

            StoreVector segments[kSlicesPerBatch][kReadsPerLane];
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(unsigned j = 0; j < kReadsPerLane; ++j)
                {
                    const unsigned row = lane / kUnitsPerRow + kRowsPerRead * j;
                    const unsigned column = lane % kUnitsPerRow;
                    segments[slice][j] = v7u_epi_detail::ds_read_b128(
                        slab + slice * kSliceBytes + row * kRowPitch + column * kVectorBytes);
                }
            }
            v7u::wait_lds_data_arrived<false>(0);
#pragma unroll
            for(unsigned slice = 0; slice < kSlicesPerBatch; ++slice)
            {
#pragma unroll
                for(unsigned j = 0; j < kReadsPerLane; ++j)
                {
                    const auto v = segments[slice][j];
                    const StoreVector contiguous{
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x05040100)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x05040100)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x07060302)),
                        static_cast<int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x07060302))};
                    const index_t row =
                        wave_row + (m + static_cast<index_t>(slice)) * 16 +
                        static_cast<index_t>(lane / kUnitsPerRow + kRowsPerRead * j);
                    const index_t column = wave_col + static_cast<index_t>(lane % kUnitsPerRow) * 8;
                    if(FullTile || row < p.m)
                    {
                        auto* const dst = &out[row * p.d_stride + column];
                        __builtin_memcpy(__builtin_assume_aligned(dst, kVectorBytes),
                                         &contiguous, sizeof(contiguous));
                    }
                }
            }
        }
    }
};

} // namespace ck_tile
