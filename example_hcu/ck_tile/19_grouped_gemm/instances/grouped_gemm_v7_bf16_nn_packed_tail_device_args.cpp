// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include "grouped_gemm_v7_uniform_launch.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_v7_prefill_tile.hpp"

namespace {

using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename Geometry, typename AccTileType>
struct PackedBf16Store
{
    using G           = Geometry;
    using AccTile     = AccTileType;
    using StoreVector = ck_tile::v7u_epi_detail::u32x4;

    static constexpr unsigned RowBytes   = static_cast<unsigned>(G::kWaveTileN) * sizeof(ck_tile::bf16_t);
    static constexpr unsigned RowPitch   = RowBytes + 16u;
    static constexpr unsigned SliceBytes = 16u * RowPitch;
    static_assert(G::kWaveTileN == 128 && G::kNTilesPerWave == 8);
    static_assert(G::kWaveTileM == 64 || G::kWaveTileM == 32);
    static_assert(SliceBytes * static_cast<unsigned>(G::kWaves) <= static_cast<unsigned>(G::kLdsBytes));

    CK_TILE_DEVICE static std::uint32_t rounded_bits(float value)
    {
        const std::uint32_t bits = ck_tile::bit_cast<std::uint32_t>(value);
        return bits + 0x7fffu + ((bits >> 16) & 1u);
    }

    CK_TILE_DEVICE static std::uint32_t pack(float first, float second)
    {
        return __builtin_amdgcn_perm(rounded_bits(second), rounded_bits(first), 0x07060302);
    }

    CK_TILE_DEVICE static void store_tile(const ck_tile::V7UniformTileParams& p,
                                          const AccTile& acc)
    {
        using ck_tile::index_t;
        const unsigned wave       = threadIdx.x >> 6;
        const unsigned lane       = threadIdx.x & 63u;
        const unsigned slab       = wave * SliceBytes;
        const unsigned write_base = slab + (lane & 15u) * RowPitch + (lane >> 4) * 4u;
        const index_t wave_row    = p.m_start + static_cast<index_t>(wave >> 1) * G::kWaveTileM;
        const index_t wave_col    = p.n_start + static_cast<index_t>(wave & 1u) * G::kWaveTileN;
        auto* const out           = static_cast<ck_tile::bf16_t*>(p.d_ptr);

        // The CTA-wide wait releases the input ring before any wave reuses it.
        ck_tile::v7u::wait_all_buffer_data_arrived<true>(0);
#pragma unroll
        for(index_t m = 0; m < G::kMTilesPerWave; ++m)
        {
#pragma unroll
            for(index_t n = 0; n < G::kNTilesPerWave; ++n)
            {
                const auto values     = acc.v[m * G::kNTilesPerWave + n];
                const std::uint32_t lo = pack(values[0], values[1]);
                const std::uint32_t hi = pack(values[2], values[3]);
                const unsigned addr    = write_base + static_cast<unsigned>(n) * 32u;
                asm volatile("ds_write2_b32 %0, %1, %2 offset1:4"
                             ::"v"(addr), "v"(lo), "v"(hi)
                             : "memory");
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            StoreVector segments[4];
#pragma unroll
            for(unsigned j = 0; j < 4u; ++j)
            {
                const unsigned r = (lane >> 4) + 4u * j;
                const unsigned u = lane & 15u;
                segments[j] =
                    ck_tile::v7u_epi_detail::ds_read_b128(slab + r * RowPitch + 16u * u);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
            for(unsigned j = 0; j < 4u; ++j)
            {
                const StoreVector v = segments[j];
                const StoreVector contiguous{
                    static_cast<std::int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x05040100)),
                    static_cast<std::int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x05040100)),
                    static_cast<std::int32_t>(__builtin_amdgcn_perm(v[1], v[0], 0x07060302)),
                    static_cast<std::int32_t>(__builtin_amdgcn_perm(v[3], v[2], 0x07060302))};
                const index_t row =
                    wave_row + m * 16 + static_cast<index_t>((lane >> 4) + 4u * j);
                const index_t col = wave_col + static_cast<index_t>(lane & 15u) * 8;
                if(row < p.m)
                {
                    auto* const dst = &out[row * p.d_stride + col];
                    __builtin_memcpy(
                        __builtin_assume_aligned(dst, 16), &contiguous, sizeof(contiguous));
                }
            }
        }
    }
};

struct GroupedGemmV7PackedTailKernel
{
    using Row   = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16  = ck_tile::bf16_t;
    using Config = GemmConfigV7NnBf16;

    using Shape256 = ck_tile::TileGemmShape<
        ck_tile::sequence<Config::M_Tile, Config::N_Tile, Config::K_Tile>,
        ck_tile::sequence<Config::M_Warp, Config::N_Warp, Config::K_Warp>,
        ck_tile::sequence<Config::M_Warp_Tile, Config::N_Warp_Tile, Config::K_Warp_Tile>>;

    using Traits = ck_tile::TileGemmUniversalTraits<Config::kPadM,
                                                    Config::kPadN,
                                                    Config::kPadK,
                                                    Config::DoubleSmemBuffer,
                                                    Row,
                                                    Row,
                                                    Row,
                                                    Config::TransposeC,
                                                    false,
                                                    false,
                                                    1,
                                                    false,
                                                    false,
                                                    Config::SupportsFastRowMajorB,
                                                    Config::SupportsFastColumnMajorA>;

    using Problem256 = ck_tile::UniversalGemmPipelineProblem<Bf16,
                                                             Bf16,
                                                             float,
                                                             Shape256,
                                                             Traits,
                                                             Config::Scheduler,
                                                             true,
                                                             ck_tile::TailNumber::Full,
                                                             ck_tile::null_type,
                                                             ck_tile::null_type,
                                                             false,
                                                             2,
                                                             2>;

    using Shape128 = ck_tile::TileGemmShape<
        ck_tile::sequence<128, 256, 64>,
        ck_tile::sequence<4, 2, 1>,
        ck_tile::sequence<16, 16, 16>>;

    using Problem128 = ck_tile::UniversalGemmPipelineProblem<Bf16,
                                                             Bf16,
                                                             float,
                                                             Shape128,
                                                             Traits,
                                                             Config::Scheduler,
                                                             true,
                                                             ck_tile::TailNumber::Full,
                                                             ck_tile::null_type,
                                                             ck_tile::null_type,
                                                             false,
                                                             2,
                                                             2>;

    using Pipeline256 = ck_tile::GemmPipelineV7Uniform<Problem256, ck_tile::V7UniformKind::NN>;
    using Pipeline128 = ck_tile::GemmPipelineV7PrefillTile<Problem128, 128, 256, false>;
    using Epilogue256 =
        ck_tile::GroupedGemmV7UniformStoreEpilogue<Bf16, typename Pipeline256::AccTile>;
    using Partitioner256 = ck_tile::GemmSpatiallyLocalTilePartitioner<Shape256, 1, 1>;
    using TransKernelArg =
        typename ck_tile::GroupedGemmKernel<Partitioner256, Pipeline256, Epilogue256>::TransKernelArg;

    CK_TILE_HOST static constexpr auto BlockSize() -> dim3 { return dim3(512); }

    CK_TILE_HOST_DEVICE static constexpr auto GetSmemSize() -> ck_tile::index_t
    {
        return 65536;
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* gemm_descs_const,
                                   ck_tile::index_t group_count,
                                   ck_tile::index_t tiles_256_per_group,
                                   ck_tile::index_t head_256_blocks,
                                   ck_tile::index_t total_256_blocks) const
    {
        const ck_tile::index_t block_id = __builtin_amdgcn_readfirstlane(ck_tile::get_block_1d_id());
        const bool is_head =
            __builtin_amdgcn_readfirstlane(block_id < head_256_blocks ? 1 : 0) != 0;
        const ck_tile::index_t orig_256 = __builtin_amdgcn_readfirstlane(
            is_head ? block_id : (head_256_blocks + ((block_id - head_256_blocks) >> 1)));
        const ck_tile::index_t half_m =
            __builtin_amdgcn_readfirstlane(is_head ? 0 : ((block_id - head_256_blocks) & 1));
        if(orig_256 >= total_256_blocks)
        {
            return;
        }

        const auto* const descs = reinterpret_cast<const TransKernelArg*>(
            ck_tile::cast_pointer_to_generic_address_space(gemm_descs_const));
        const ck_tile::index_t group_id =
            __builtin_amdgcn_readfirstlane(orig_256 / tiles_256_per_group);
        if(group_id >= group_count)
        {
            return;
        }
        const ck_tile::index_t local_256 =
            __builtin_amdgcn_readfirstlane(orig_256 - group_id * tiles_256_per_group);
        const auto& kargs         = descs[group_id].group_karg;
        const ck_tile::index_t n0 = __builtin_amdgcn_readfirstlane(kargs.N >> 8);
        if(kargs.K == 0 || n0 <= 0)
        {
            return;
        }
        const ck_tile::index_t i_m256 = __builtin_amdgcn_readfirstlane(local_256 / n0);
        const ck_tile::index_t i_n256 = __builtin_amdgcn_readfirstlane(local_256 - i_m256 * n0);

        ck_tile::V7UniformTileParams p{};
        p.a_ptr    = kargs.as_ptr[0];
        p.b_ptr    = kargs.bs_ptr[0];
        p.d_ptr    = kargs.e_ptr;
        p.m        = __builtin_amdgcn_readfirstlane(kargs.M);
        p.n        = __builtin_amdgcn_readfirstlane(kargs.N);
        p.k        = __builtin_amdgcn_readfirstlane(kargs.K);
        p.a_stride = __builtin_amdgcn_readfirstlane(kargs.stride_As[0]);
        p.b_stride = __builtin_amdgcn_readfirstlane(kargs.stride_Bs[0]);
        p.d_stride = __builtin_amdgcn_readfirstlane(kargs.stride_E);
        p.m_start  = __builtin_amdgcn_readfirstlane(i_m256 * 256 + half_m * 128);
        p.n_start  = __builtin_amdgcn_readfirstlane(i_n256 * 256);
        if(p.m_start >= p.m || p.n_start >= p.n)
        {
            return;
        }

        if(is_head)
        {
            typename Pipeline256::AccTile acc;
            Pipeline256{}.run_tile(p, acc, nullptr);
            PackedBf16Store<typename Pipeline256::G, typename Pipeline256::AccTile>::store_tile(p,
                                                                                              acc);
        }
        else
        {
            typename Pipeline128::AccTile acc;
            Pipeline128{}.run_tile(p, acc, nullptr);
            PackedBf16Store<typename Pipeline128::G, typename Pipeline128::AccTile>::store_tile(p,
                                                                                              acc);
        }
    }
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_v7_bf16_nn_packed_tail_device_args(
    void* args,
    int groups,
    std::uint32_t,
    hipStream_t stream,
    ck_tile::index_t tiles_256_per_group,
    ck_tile::index_t head_256_blocks,
    ck_tile::index_t total_256_blocks,
    std::uint64_t launch_slots)
{
    if(args == nullptr || groups <= 0 || groups > ck_tile::kGroupedGemmV7NnMaxGroups ||
       tiles_256_per_group <= 0 || head_256_blocks < 0 || total_256_blocks < head_256_blocks ||
       launch_slots == 0 ||
       launch_slots > static_cast<std::uint64_t>(std::numeric_limits<ck_tile::index_t>::max()))
    {
        return -1;
    }

    const dim3 grid(static_cast<unsigned>(launch_slots));
    const dim3 block(GroupedGemmV7PackedTailKernel::BlockSize());
    const auto kernel = ck_tile::make_kernel<512, 1>(
        GroupedGemmV7PackedTailKernel{},
        grid,
        block,
        GroupedGemmV7PackedTailKernel::GetSmemSize(),
        ck_tile::cast_pointer_to_constant_address_space(args),
        groups,
        tiles_256_per_group,
        head_256_blocks,
        total_256_blocks);
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}
