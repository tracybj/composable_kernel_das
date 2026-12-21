// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"

namespace {
using GroupArg = ck_tile::UniversalGemmKernelArgs<1, 1, 0>;

template <int M, int K, int Columns, int Waves, bool CacheB>
struct CoopFixed
{
    static constexpr int RowFragments = (M + 15) / 16;
    using Geometry = ck_tile::decode_nn_cooperative::Geometry<RowFragments, 32, 4, Waves>;
    static constexpr int kBlockSize    = Waves * 64;
    static constexpr int kLdsBytes     = Geometry::LdsBytes;
    static constexpr int kMinOccupancy = Waves == 4 && kLdsBytes <= 32768 ? 2 : 1;

    CK_TILE_DEVICE static void compute(const ck_tile::decode_nn_mainline::Params& p)
    {
        ck_tile::decode_nn_cooperative::run<RowFragments,
                                            32,
                                            4,
                                            false,
                                            CacheB,
                                            Waves,
                                            M <= 4,
                                            K / 32,
                                            K,
                                            Columns,
                                            ck_tile::half_t>(p);
    }

    CK_TILE_DEVICE static void run_tile(const GroupArg& arg, int tile, int)
    {
        ck_tile::decode_nn_mainline::Params p{static_cast<const uint16_t*>(arg.as_ptr[0]),
                                              static_cast<const uint16_t*>(arg.bs_ptr[0]),
                                              static_cast<uint16_t*>(arg.e_ptr),
                                              M,
                                              arg.N,
                                              K,
                                              arg.stride_As[0],
                                              arg.stride_Bs[0],
                                              arg.stride_E,
                                              tile * 128};
        if(p.ldb == Columns && p.lda == K)
        {
            p.ldb = Columns;
            p.lda = K;
            compute(p);
        }
        else
            compute(p);
    }
};

template <int M, int K, int Columns, int Waves, bool CacheB>
int launch(const ck_tile::GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Kernel      = CoopFixed<M, K, Columns, Waves, CacheB>;
    const int columns = static_cast<int>(p.n.extent / 128);
    const auto tiles  = static_cast<std::uint64_t>(p.group_count) * columns;
    if(columns == Columns / 128)
        return ck_tile::launch_bf16_nn_decode_grid<Kernel, Columns / 128>(
            args, p.group_count, stream, tiles, columns);
    return ck_tile::launch_bf16_nn_decode_grid<Kernel>(args, p.group_count, stream, tiles, columns);
}

} // namespace

int launch_fp16_nn_coopfixed(const ck_tile::GroupedGemmProblem& p,
                             ck_tile::GroupedGemmInstanceId id,
                             void* args,
                             hipStream_t stream)
{
    using Id = ck_tile::GroupedGemmInstanceId;
    if(id == Id::fp16_nn_coop_fixed_w8)
    {
        if(p.m.extent == 32 && p.k.extent == 2048)
            return launch<32, 2048, 1024, 8, false>(p, args, stream);
    }
    if(id == Id::fp16_nn_coop_fixed_rows_slc)
    {
        if(p.m.extent == 1 && p.k.extent == 1536)
            return launch<1, 1536, 4096, 4, true>(p, args, stream);
        if(p.m.extent == 2 && p.k.extent == 1536)
            return launch<2, 1536, 4096, 4, true>(p, args, stream);
        if(p.m.extent == 4 && p.k.extent == 1536)
            return launch<4, 1536, 4096, 4, true>(p, args, stream);
        if(p.m.extent == 8 && p.k.extent == 1536)
            return launch<8, 1536, 4096, 4, true>(p, args, stream);
        if(p.m.extent == 16 && p.k.extent == 1536)
            return launch<16, 1536, 4096, 4, true>(p, args, stream);
    }
    if(id == Id::fp16_nn_coop_fixed_rows)
    {
        if(p.m.extent == 16 && p.k.extent == 2048)
            return launch<16, 2048, 1024, 4, false>(p, args, stream);
    }
    return -1;
}
