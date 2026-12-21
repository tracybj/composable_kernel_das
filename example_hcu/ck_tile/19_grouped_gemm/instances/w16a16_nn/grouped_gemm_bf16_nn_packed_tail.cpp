// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_packed_store.hpp"

namespace ck_tile::bf16_packed {
template <bool Packed, int Stages, int Fixed, bool Single, int NCols = 0>
int tail(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    using Config = GemmConfigV7Tail128;
    using Pipe = GemmPipelineV7Tail128<Problem<Config>, 128, Stages, false>;
    using Store = Output<typename Pipe::G, typename Pipe::AccTile, true, true, Packed, true>;
    const auto tpg = static_cast<index_t>((p.n.extent / 128) * (p.m.extent / 128));
    return ck_tile_v7_launch_detail::launch_kernel_common<
        Config, Pipe, Store, 256, Fixed, Single, NCols, Row, Row, Row, bf16_t, bf16_t, float, bf16_t>(
            args, p.group_count, static_cast<uint64_t>(p.group_count) * tpg, tpg, stream);
}

template <bool Packed>
int run_tail(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    const auto r = route(Tail, p);
    if(r == Route::Single2)
        return tail<Packed, 32, 2, true>(p, args, stream);
    if(r == Route::Single16)
        return tail<Packed, 32, 16, true>(p, args, stream);
    if(r == Route::SingleDynamic)
        return tail<Packed, 64, 0, true>(p, args, stream);
    if(r == Route::Double4)
        return tail<Packed, 32, 4, false, 2>(p, args, stream);
    if(r == Route::DoubleDynamic)
        return tail<Packed, 0, 0, false>(p, args, stream);
    return -1;
}
} // namespace ck_tile::bf16_packed

int launch_bf16_packed_tail(const ck_tile::GroupedGemmProblem& p, void* args,
                            hipStream_t stream, bool packed)
{
    using ck_tile::bf16_packed::run_tail;
    return packed ? run_tail<true>(p, args, stream) : run_tail<false>(p, args, stream);
}
