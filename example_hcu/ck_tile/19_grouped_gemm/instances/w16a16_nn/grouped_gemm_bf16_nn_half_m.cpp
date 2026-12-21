// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Half-M schedules from f1bab84a and 614dd2b5, isolated from the default selector.
#include "grouped_gemm_bf16_nn_half_m.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace {
// CK_TILE_CONSTANT_ADDRESS_SPACE expands to these CK Tile names.
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

struct HalfMPackedKernel
{
    using Row = ck_tile::tensor_layout::gemm::RowMajor;
    using Bf16 = ck_tile::bf16_t;
    using Problem = typename ck_tile_v7_launch_detail::V7ProblemOf<
        GemmConfigV7SmallExperiment<5>, Row, Row, Row, Bf16, Bf16, float, Bf16>::Problem;

    template<bool Compact, bool DirectStore>
    CK_TILE_DEVICE static void compute(ck_tile::V7UniformTileParams p)
    {
        using Pipeline = ck_tile::GemmPipelineV7M128K32<
            Problem, 128, false, Compact ? 4096 : 0, Compact ? 2048 : 0, 128, DirectStore>;
        static_assert(Pipeline::G::kBlockM == 128 && Pipeline::G::kBlockN == 128 &&
                      Pipeline::G::kStageK == 32 && Pipeline::G::kWaves == 4);
        typename Pipeline::AccTile acc;
        Pipeline{}.run_tile(p, acc, nullptr);
        // All four waves finish the input ring. The first two own the 64 valid output rows.
        ck_tile::v7u::wait_all_buffer_data_arrived<true>(0);
        if(threadIdx.x < 2 * Pipeline::G::kWaveSize)
        {
            using Geometry = typename Pipeline::G;
            using AccTile = typename Pipeline::AccTile;
            using Epilogue = std::conditional_t<DirectStore,
                ck_tile::GroupedGemmV7TransposedBf16Epilogue<Geometry, AccTile>,
                ck_tile::GroupedGemmV7DecodePackedBf16Epilogue<Geometry, AccTile>>;
            if constexpr(DirectStore)
                Epilogue::store_tile(p, acc, nullptr);
            else if((p.d_stride & 7) == 0 && (reinterpret_cast<uintptr_t>(p.d_ptr) & 15) == 0)
                Epilogue::store_tile(p, acc, nullptr);
            else
                Epilogue::template store_tile<true>(p, acc, nullptr);
        }
    }

    template<bool DirectStore>
    CK_TILE_DEVICE static void run(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args)
    {
        const int block = ck_tile::get_block_1d_id();
        const auto* descs = reinterpret_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(
            ck_tile::cast_pointer_to_generic_address_space(args));
        const auto& d = descs[block / 16].group_karg;
        ck_tile::V7UniformTileParams p{};
        p.a_ptr = d.as_ptr[0];
        p.b_ptr = d.bs_ptr[0];
        p.d_ptr = d.e_ptr;
        p.m = 64;
        p.n = 2048;
        p.k = 4096;
        p.a_stride = d.stride_As[0];
        p.b_stride = d.stride_Bs[0];
        p.d_stride = d.stride_E;
        p.n_start = (block % 16) * 128;
        if(p.a_stride == 4096 && p.b_stride == 2048)
            compute<true, DirectStore>(p);
        else
            compute<false, DirectStore>(p);
    }

    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        run<false>(args);
    }
};

struct HalfMDirectStoreKernel : HalfMPackedKernel
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args) const
    {
        run<true>(args);
    }
};

template<typename Kernel>
int launch_half_m(
    void* args, int groups, hipStream_t stream)
{
    const auto kernel = ck_tile::make_kernel<256, 1>(
        Kernel{}, dim3(groups * 16), dim3(256), 65536,
        ck_tile::cast_pointer_to_constant_address_space(args));
    ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    return 0;
}
} // namespace

int launch_bf16_half_m(const ck_tile::GroupedGemmProblem& p,
                        ck_tile::GroupedGemmInstanceId id, void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_half_m;
    if(!args || !supports(id, p))
        return -1;
    return id == Direct ? launch_half_m<HalfMDirectStoreKernel>(args, p.group_count, stream)
                        : launch_half_m<HalfMPackedKernel>(args, p.group_count, stream);
}
