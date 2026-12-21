// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "grouped_gemm_bf16_nn_tiles.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_splitk.hpp"

namespace ck_tile::bf16_tiles {
namespace {
using GroupArg = UniversalGemmKernelArgs<1, 1, 0>;

template <int Depth, int Stages>
struct DirectWrite
{
    using G = decode_nn_cooperative::Geometry<1, 32, Depth, 4>;
    static constexpr int kBlockSize = 256;
    static constexpr int kLdsBytes = G::LdsBytes;
    static constexpr int kMinOccupancy = kLdsBytes <= 32768 ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupArg& d, int tile, int)
    {
        const decode_nn_mainline::Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                                            static_cast<const uint16_t*>(d.bs_ptr[0]),
                                            static_cast<uint16_t*>(d.e_ptr),
                                            d.M, d.N, d.K, d.stride_As[0], d.stride_Bs[0],
                                            d.stride_E, tile * 128};
        decode_nn_cooperative::run<1, 32, Depth, true, true, 4, true, Stages>(p);
    }
};

template <int Iters>
struct Split64
{
    static constexpr int kBlockSize = 256, kLdsBytes = 32768, kMinOccupancy = 2;

    CK_TILE_DEVICE static void run_tile(const GroupArg& d, int tile, int)
    {
        const decode_nn_splitk::Params p{static_cast<const uint16_t*>(d.as_ptr[0]),
                                          static_cast<const uint16_t*>(d.bs_ptr[0]),
                                          static_cast<uint16_t*>(d.e_ptr),
                                          d.M, d.N, d.K, d.stride_As[0], d.stride_Bs[0],
                                          d.stride_E, 0, tile * 64};
        decode_nn_splitk::run<2, 4, 1, false, true, 4, false, Iters, true, bf16_t, true>(p);
    }
};

template <bool Control>
int direct(const GroupedGemmProblem& p, void* args, hipStream_t stream)
{
    constexpr int depth = Control ? 4 : 3;
    const int groups = p.group_count;
    const int tpg = static_cast<int>(p.n.extent / 128);
    const auto tiles = static_cast<uint64_t>(groups) * tpg;
    switch(p.k.extent)
    {
    case 512:
        if(tpg == 16)
            return launch_bf16_nn_decode_grid<DirectWrite<depth, 16>, 16>(args, groups, stream, tiles, tpg);
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 16>>(args, groups, stream, tiles, tpg);
    case 1024:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 32>, 32>(args, groups, stream, tiles, tpg);
    case 1536:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 48>, 32>(args, groups, stream, tiles, tpg);
    case 2048:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 64>, 32>(args, groups, stream, tiles, tpg);
    case 4096:
        return launch_bf16_nn_decode_grid<DirectWrite<depth, 0>, 24>(args, groups, stream, tiles, tpg);
    case 6144:
        return launch_bf16_nn_decode_grid<DirectWrite<Control ? 4 : 6, 192>>(args, groups, stream, tiles, tpg);
    default: return -1;
    }
}
} // namespace
} // namespace ck_tile::bf16_tiles

int launch_bf16_tiles_direct(const ck_tile::GroupedGemmProblem& p, ck_tile::GroupedGemmInstanceId id,
                             void* args, hipStream_t stream)
{
    using namespace ck_tile::bf16_tiles;
    if(implementation(id) == Direct)
        return is_control(id) ? direct<true>(p, args, stream) : direct<false>(p, args, stream);
    const auto tiles = static_cast<uint64_t>(p.group_count) * 32;
    if(implementation(id) != Split)
        return -1;
    if(is_control(id))
        return ck_tile::launch_bf16_nn_decode_grid<Split64<0>, 32>(args, p.group_count, stream, tiles, 32);
    return ck_tile::launch_bf16_nn_decode_grid<Split64<8>, 32>(args, p.group_count, stream, tiles, 32);
}
