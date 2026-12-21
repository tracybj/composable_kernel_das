// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_packed_store.hpp"

namespace ck_tile::bf16_packed {
struct ByteOffsetB : GemmConfigV7Steady<0, 64>
{
    template <class P>
    using ExperimentPipeline = GemmPipelineV7SmallMK32Pgr4<P, 128, false, 64, 4, true, true, false>;
};

template <bool Packed, int M, int Stages, int Fixed, bool Bytes = false>
int steady(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    static_assert(M != 64 || (Stages > 0 && Stages % 4 == 0));
    using Config = std::conditional_t<Bytes, ByteOffsetB, GemmConfigV7Steady<(M <= 32), Stages>>;
    using Pipe = typename Config::template ExperimentPipeline<Problem<Config>>;
    using Store = Output<typename Pipe::G, typename Pipe::AccTile, M != 16, M != 64, Packed, false>;
    const auto tpg = static_cast<index_t>(p.n.extent / 128);
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipe, Store, 256, Fixed, true, 0, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}

template <bool Packed>
int run_steady(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto r = route(Steady, p);
    if(r == Route::M16K1024)
        return steady<Packed, 16, 32, 32>(p, args, stream);
    if(r == Route::M32K512)
        return steady<Packed, 32, 16, 16>(p, args, stream);
    if(r == Route::M32K1024)
        return steady<Packed, 32, 32, 32>(p, args, stream);
    if(r == Route::M32K1536)
        return steady<Packed, 32, 48, 32>(p, args, stream);
    if(r == Route::M32K2048)
        return steady<Packed, 32, 64,  0>(p, args, stream);
    if(r == Route::M64K512)
        return steady<Packed, 64, 16, 16>(p, args, stream);
    if(r == Route::M64K768)
        return steady<Packed, 64, 24, 16>(p, args, stream);
    if(r == Route::M64K1536N24)
        return steady<Packed, 64, 48, 24>(p, args, stream);
    if(r == Route::M64K1536N32)
        return steady<Packed, 64, 48, 32>(p, args, stream);
    if(r == Route::M64K2048N8)
        return steady<Packed, 64, 64, 8, true>(p, args, stream);
    if(r == Route::M64K2048N12)
        return steady<Packed, 64, 64, 12>(p, args, stream);
    if(r == Route::M64K3072)
        return steady<Packed, 64, 96, 24>(p, args, stream);
    return -1;
}
} // namespace ck_tile::bf16_packed

int launch_bf16_packed_steady(const ck_tile::GroupedGemmProblem& p, void* args,
                              hipStream_t stream, bool packed)
{
    using ck_tile::bf16_packed::run_steady;
    return packed ? run_steady<true>(p, args, stream) : run_steady<false>(p, args, stream);
}
