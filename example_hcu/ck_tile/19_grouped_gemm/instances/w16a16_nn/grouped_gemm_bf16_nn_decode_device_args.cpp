// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_pipeline.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_pipeline_common.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"
#include "ck_tile/ops/group_gemm/pipeline/w16a16_nn_decode_splitk.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w16a16_nn_v7_small_m_launch.hpp"

namespace ck_tile {
template <int Rows, int Depth, int Waves, bool OperandLookahead>
struct DecodeNnMainlineKernel
{
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args,
                                   int groups,
                                   int tiles_per_group) const
    {
        const int block = get_block_1d_id();
        const int group = block / tiles_per_group;
        if(group >= groups)
            return;
        const auto* descriptors = reinterpret_cast<const GemmTransKernelArgImpl<0>*>(
            cast_pointer_to_generic_address_space(args));
        const auto& a  = descriptors[group].group_karg;
        const int tile = block - group * tiles_per_group;
        decode_nn_mainline::Params p{reinterpret_cast<const uint16_t*>(a.as_ptr[0]),
                                     reinterpret_cast<const uint16_t*>(a.bs_ptr[0]),
                                     reinterpret_cast<uint16_t*>(a.e_ptr),
                                     a.M,
                                     a.N,
                                     a.K,
                                     a.stride_As[0],
                                     a.stride_Bs[0],
                                     a.stride_E,
                                     tile * Waves * 32};
        decode_nn_mainline::run<Rows, Depth, OperandLookahead>(p);
    }
};

template <int Rows, int Depth, int Waves, bool OperandLookahead>
CK_TILE_HOST int launch_decode_mainline(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group)
{
    const auto kernel =
        make_kernel<Waves * 64, 2>(DecodeNnMainlineKernel<Rows, Depth, Waves, OperandLookahead>{},
                                   dim3(static_cast<unsigned>(tiles)),
                                   dim3(Waves * 64),
                                   Depth * Waves * 1024,
                                   cast_pointer_to_constant_address_space(args),
                                   groups,
                                   tiles_per_group);
    launch_kernel(stream_config{stream}, kernel);
    return 0;
}

template <int Rows>
CK_TILE_HOST int dispatch_decode_mainline(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group, int variant)
{
    switch(variant)
    {
    case 0:
        return launch_decode_mainline<Rows, 4, 4, true>(
            args, groups, stream, tiles, tiles_per_group);
    case 1:
        return launch_decode_mainline<Rows, 8, 4, true>(
            args, groups, stream, tiles, tiles_per_group);
    case 2:
        return launch_decode_mainline<Rows, 4, 4, false>(
            args, groups, stream, tiles, tiles_per_group);
    case 3:
        return launch_decode_mainline<Rows, 2, 2, false>(
            args, groups, stream, tiles, tiles_per_group);
    case 4:
        return launch_decode_mainline<Rows, 2, 1, false>(
            args, groups, stream, tiles, tiles_per_group);
    default: return -1;
    }
}
} // namespace ck_tile

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_mainline_device_args(void* args,
                                                                            int groups,
                                                                            hipStream_t stream,
                                                                            uint64_t tiles,
                                                                            int tiles_per_group,
                                                                            int m,
                                                                            int n,
                                                                            int k,
                                                                            int variant)
{
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 || variant < 0 ||
       variant > 4)
        return -1;
    const int tile_n    = variant == 3 ? 64 : variant == 4 ? 32 : 128;
    const bool mainline = variant < 3;
    if(n < (mainline ? 1024 : 128) || n > 4096 || n % 128 != 0 ||
       (mainline && (k < 2048 || k > 8192 || k % 128 != 0)) ||
       (!mainline && (groups > 32 || k < 64 || k >= 2048 || k % 32 != 0)) ||
       tiles_per_group != n / tile_n || tiles != static_cast<uint64_t>(groups) * tiles_per_group)
        return -1;
    if(m <= 16)
        return ck_tile::dispatch_decode_mainline<1>(
            args, groups, stream, tiles, tiles_per_group, variant);
    if(m <= 32)
        return ck_tile::dispatch_decode_mainline<2>(
            args, groups, stream, tiles, tiles_per_group, variant);
    return ck_tile::dispatch_decode_mainline<4>(
        args, groups, stream, tiles, tiles_per_group, variant);
}

namespace ck_tile {
namespace {

using GroupKernelArg = UniversalGemmKernelArgs<1, 1, 0>;

template <int TileN>
CK_TILE_DEVICE decode_nn_mainline::Params make_decode_params(const GroupKernelArg& a, int tile)
{
    return decode_nn_mainline::Params{reinterpret_cast<const uint16_t*>(a.as_ptr[0]),
                                      reinterpret_cast<const uint16_t*>(a.bs_ptr[0]),
                                      reinterpret_cast<uint16_t*>(a.e_ptr),
                                      a.M,
                                      a.N,
                                      a.K,
                                      a.stride_As[0],
                                      a.stride_Bs[0],
                                      a.stride_E,
                                      tile * TileN};
}

template <int Rows,
          int BlockK,
          int Depth,
          bool SlcA         = true,
          bool SlcB         = false,
          int Waves         = 4,
          bool DirectStore  = false,
          int FixedLda      = 0,
          int FixedLdb      = 0,
          typename DataType = bf16_t>
struct DecodeCoopSchedule
{
    using G                         = decode_nn_cooperative::Geometry<Rows, BlockK, Depth, Waves>;
    static constexpr int kBlockSize = Waves * 64;
    static constexpr int kLdsBytes  = G::LdsBytes;
    static constexpr int kMinOccupancy = (Waves == 4 && kLdsBytes <= 32768) ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative::run<Rows,
                                   BlockK,
                                   Depth,
                                   SlcA,
                                   SlcB,
                                   Waves,
                                   DirectStore,
                                   0,
                                   FixedLda,
                                   FixedLdb,
                                   DataType>(make_decode_params<128>(d, tile));
    }
};

template <int Rows,
          int BlockK,
          int Depth,
          bool SlcA         = true,
          bool SlcB         = false,
          int Waves         = 4,
          bool DirectStore  = false,
          int FixedLda      = 0,
          int FixedLdb      = 0,
          typename DataType = bf16_t>
using DecodeCoopPipeline = Bf16NNCooperativePipeline<DecodeCoopSchedule<Rows,
                                                                        BlockK,
                                                                        Depth,
                                                                        SlcA,
                                                                        SlcB,
                                                                        Waves,
                                                                        DirectStore,
                                                                        FixedLda,
                                                                        FixedLdb,
                                                                        DataType>>;

template <int Rows, bool Phase = false>
struct DecodeCoopCompactPipeline
{
    using G                            = decode_nn_cooperative_compact::Geometry<Rows>;
    static constexpr int kBlockSize    = 256;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 2;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        if constexpr(Phase)
            decode_nn_resource_phase::run_compact<Rows>(make_decode_params<128>(d, tile));
        else
            decode_nn_cooperative_compact::run<Rows>(make_decode_params<128>(d, tile));
    }
};

template <int Rows>
struct DecodeCoopWidePhasePipeline
{
    using G                            = decode_nn_cooperative::Geometry<Rows, 32, 4, 8>;
    static constexpr int kBlockSize    = 512;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_resource_phase::run_wide<Rows>(make_decode_params<128>(d, tile));
    }
};

template <int Rows, int Waves = 4>
struct DecodeCoopK64Pipeline
{
    using G                            = decode_nn_cooperative_k64::Geometry<Rows, 64, 2, Waves>;
    static constexpr int kBlockSize    = Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = Waves == 4 ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative_k64::run<Rows, Waves>(make_decode_params<128>(d, tile));
    }
};

template <int Rows, int Depth, bool BReuse, int TileN = 256>
struct DecodeCoopN256Schedule
{
    using G = decode_nn_cooperative_n256::Geometry<Rows, 32, Depth, BReuse, TileN>;
    static constexpr int kBlockSize    = G::Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative_n256::run<Rows, Depth, BReuse, TileN>(
            make_decode_params<TileN>(d, tile));
    }
};

template <int Rows, int Depth, bool BReuse, int TileN = 256>
using DecodeCoopN256Pipeline =
    Bf16NNCooperativePipeline<DecodeCoopN256Schedule<Rows, Depth, BReuse, TileN>>;

template <int Rows>
struct DecodeLowLdsWave4N128Pipeline
{
    using G = decode_nn_cooperative_n256::Geometry<Rows, 32, 2, true, 128, true>;
    static constexpr int kBlockSize    = G::Waves * 64;
    static constexpr int kLdsBytes     = G::LdsBytes;
    static constexpr int kMinOccupancy = 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        decode_nn_cooperative_n256::run<Rows, 2, true, 128, true, false, true>(
            make_decode_params<128>(d, tile));
    }
};

template <int Rows>
CK_TILE_HOST int dispatch_decode_cooperative(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group, int variant)
{
    switch(variant)
    {
    case 0:
        return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 16, 4>>(
            args, groups, stream, tiles, tiles_per_group);
    case 1:
        return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 16, 8>>(
            args, groups, stream, tiles, tiles_per_group);
    case 2:
        return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 32, 4>>(
            args, groups, stream, tiles, tiles_per_group);
    case 3:
        return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 32, 5>>(
            args, groups, stream, tiles, tiles_per_group);
    case 4:
        return launch_bf16_nn_decode_grid<DecodeCoopCompactPipeline<Rows, false>>(
            args, groups, stream, tiles, tiles_per_group);
    case 5:
        if constexpr(Rows >= 2)
            return launch_bf16_nn_decode_grid<DecodeCoopPipeline<Rows, 32, 4, true, false, 8>>(
                args, groups, stream, tiles, tiles_per_group);
        return -1;
    case 6:
        return launch_bf16_nn_decode_grid<DecodeCoopCompactPipeline<Rows, true>>(
            args, groups, stream, tiles, tiles_per_group);
    case 7:
        if constexpr(Rows >= 2)
            return launch_bf16_nn_decode_grid<DecodeCoopWidePhasePipeline<Rows>>(
                args, groups, stream, tiles, tiles_per_group);
        return -1;
    case 8:
        return launch_bf16_nn_decode_grid<DecodeCoopK64Pipeline<Rows, 4>>(
            args, groups, stream, tiles, tiles_per_group);
    case 9:
        if constexpr(Rows >= 2)
            return launch_bf16_nn_decode_grid<DecodeCoopK64Pipeline<Rows, 8>>(
                args, groups, stream, tiles, tiles_per_group);
        return -1;
    case 10:
        return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 2, false, 256>>(
            args, groups, stream, tiles, tiles_per_group);
    case 11:
        return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 3, false, 256>>(
            args, groups, stream, tiles, tiles_per_group);
    case 12:
        return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 2, true, 256>>(
            args, groups, stream, tiles, tiles_per_group);
    case 13:
        return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 3, true, 256>>(
            args, groups, stream, tiles, tiles_per_group);
    case 14:
        return launch_bf16_nn_decode_grid<DecodeCoopN256Pipeline<Rows, 2, true, 128>>(
            args, groups, stream, tiles, tiles_per_group);
    case 15:
        return launch_bf16_nn_decode_grid<DecodeLowLdsWave4N128Pipeline<Rows>>(
            args, groups, stream, tiles, tiles_per_group);
    default: return -1;
    }
}

} // namespace
} // namespace ck_tile

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_cooperative_device_args(void* args,
                                                                               int groups,
                                                                               hipStream_t stream,
                                                                               uint64_t tiles,
                                                                               int tiles_per_group,
                                                                               int m,
                                                                               int n,
                                                                               int k,
                                                                               int variant)
{
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 || variant < 0 ||
       variant > 15 || ((variant == 5 || variant == 7) && m <= 16) || n < 1024 || n > 4096 ||
       n % (variant >= 10 && variant <= 13 ? 256 : 128) != 0 || k < 2048 || k > 8192 ||
       k % 128 != 0 || tiles_per_group != n / (variant >= 10 && variant <= 13 ? 256 : 128) ||
       tiles != static_cast<uint64_t>(groups) * tiles_per_group)
        return -1;
    if(m <= 16)
        return ck_tile::dispatch_decode_cooperative<1>(
            args, groups, stream, tiles, tiles_per_group, variant);
    if(m <= 32)
        return ck_tile::dispatch_decode_cooperative<2>(
            args, groups, stream, tiles, tiles_per_group, variant);
    return ck_tile::dispatch_decode_cooperative<4>(
        args, groups, stream, tiles, tiles_per_group, variant);
}

template <typename DataType,
          int FixedTilesPerGroup = 0,
          int FixedLda           = 0,
          int FixedLdb           = 0,
          int PipelineDepth      = 4>
static int launch_coop_k32_d4_slcb_impl(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tiles_per_group, int m)
{
    if(m <= 4)
        return ck_tile::launch_bf16_nn_decode_grid<ck_tile::DecodeCoopPipeline<1,
                                                                               32,
                                                                               PipelineDepth,
                                                                               false,
                                                                               true,
                                                                               4,
                                                                               true,
                                                                               FixedLda,
                                                                               FixedLdb,
                                                                               DataType>,
                                                   FixedTilesPerGroup>(
            args, groups, stream, tiles, tiles_per_group);
    if(m <= 16)
        return ck_tile::launch_bf16_nn_decode_grid<ck_tile::DecodeCoopPipeline<1,
                                                                               32,
                                                                               PipelineDepth,
                                                                               false,
                                                                               true,
                                                                               4,
                                                                               false,
                                                                               FixedLda,
                                                                               FixedLdb,
                                                                               DataType>,
                                                   FixedTilesPerGroup>(
            args, groups, stream, tiles, tiles_per_group);
    if(m <= 32)
        return ck_tile::launch_bf16_nn_decode_grid<ck_tile::DecodeCoopPipeline<2,
                                                                               32,
                                                                               PipelineDepth,
                                                                               false,
                                                                               true,
                                                                               4,
                                                                               false,
                                                                               FixedLda,
                                                                               FixedLdb,
                                                                               DataType>,
                                                   FixedTilesPerGroup>(
            args, groups, stream, tiles, tiles_per_group);
    return ck_tile::launch_bf16_nn_decode_grid<
        ck_tile::DecodeCoopPipeline<4,
                                    32,
                                    (PipelineDepth > 5 ? 5 : PipelineDepth),
                                    false,
                                    true,
                                    4,
                                    false,
                                    FixedLda,
                                    FixedLdb,
                                    DataType>,
        FixedTilesPerGroup>(args, groups, stream, tiles, tiles_per_group);
}

template <typename DataType>
static int launch_coop_k32_d4_slcb(void* args,
                                   int groups,
                                   hipStream_t stream,
                                   uint64_t tiles,
                                   int tiles_per_group,
                                   int m,
                                   int n,
                                   int k)
{
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 || n < 128 || n > 8192 ||
       n % 128 != 0 || k < 256 || k > 8192 || k % 32 != 0 || tiles_per_group != n / 128 ||
       tiles != static_cast<uint64_t>(groups) * tiles_per_group)
        return -1;
    if(k == 2048 && groups == 4 && tiles_per_group == 12 && m <= 8)
        return launch_coop_k32_d4_slcb_impl<DataType, 12, 2048, 1536, 6>(
            args, groups, stream, tiles, tiles_per_group, m);
    if(k == 2048 && tiles_per_group == 8)
        return launch_coop_k32_d4_slcb_impl<DataType, 8, 2048, 1024>(
            args, groups, stream, tiles, tiles_per_group, m);
    if(k == 768 && tiles_per_group == 16)
        return launch_coop_k32_d4_slcb_impl<DataType, 16, 768, 2048>(
            args, groups, stream, tiles, tiles_per_group, m);
    return launch_coop_k32_d4_slcb_impl<DataType>(args, groups, stream, tiles, tiles_per_group, m);
}

extern "C" int
ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_k32_d4_slcb_device_args(void* args,
                                                                     int groups,
                                                                     hipStream_t stream,
                                                                     uint64_t tiles,
                                                                     int tiles_per_group,
                                                                     int m,
                                                                     int n,
                                                                     int k)
{
    return launch_coop_k32_d4_slcb<ck_tile::bf16_t>(
        args, groups, stream, tiles, tiles_per_group, m, n, k);
}

extern "C" int ck_tile_hcu_grouped_gemm_fp16_nn_decode_coop_k32_device_args(void* args,
                                                                            int groups,
                                                                            hipStream_t stream,
                                                                            uint64_t tiles,
                                                                            int tiles_per_group,
                                                                            int m,
                                                                            int n,
                                                                            int k)
{
    return launch_coop_k32_d4_slcb<ck_tile::half_t>(
        args, groups, stream, tiles, tiles_per_group, m, n, k);
}

namespace ck_tile {
namespace {

template <int Rows,
          int Depth,
          int WN,
          bool SlcB       = false,
          bool VectorA    = false,
          int LSU         = 4 / WN,
          bool SlcC       = false,
          int FixedIters  = 0,
          bool FullTile   = false,
          int FixedNTiles = 0>
struct DecodeSplitKSchedule
{
    static constexpr int BM            = Rows * 16;
    static constexpr int BN            = WN * 64;
    static constexpr int kBlockSize    = LSU * WN * 64;
    static constexpr int kLdsBytes     = LSU * WN * Depth * 2048;
    static constexpr int kMinOccupancy = (kBlockSize == 256 && kLdsBytes <= 32768) ? 2 : 1;

    CK_TILE_DEVICE static void run_tile(const GroupKernelArg& d, int tile, int)
    {
        const int ntiles = FixedNTiles > 0 ? FixedNTiles : (d.N / BN);
        decode_nn_splitk::Params params{reinterpret_cast<const uint16_t*>(d.as_ptr[0]),
                                        reinterpret_cast<const uint16_t*>(d.bs_ptr[0]),
                                        reinterpret_cast<uint16_t*>(d.e_ptr),
                                        d.M,
                                        d.N,
                                        d.K,
                                        d.stride_As[0],
                                        d.stride_Bs[0],
                                        d.stride_E,
                                        (tile / ntiles) * BM,
                                        (tile % ntiles) * BN};
        decode_nn_splitk::run<Rows, Depth, WN, SlcB, VectorA, LSU, SlcC, FixedIters, FullTile>(
            params);
    }
};

template <int Rows,
          int Depth,
          int WN,
          bool SlcB       = false,
          bool VectorA    = false,
          int LSU         = 4 / WN,
          bool SlcC       = false,
          int FixedIters  = 0,
          bool FullTile   = false,
          int FixedNTiles = 0>
using DecodeSplitKPipeline = Bf16NNWavePrivatePipeline<DecodeSplitKSchedule<Rows,
                                                                            Depth,
                                                                            WN,
                                                                            SlcB,
                                                                            VectorA,
                                                                            LSU,
                                                                            SlcC,
                                                                            FixedIters,
                                                                            FullTile,
                                                                            FixedNTiles>>;

template <int Rows, int Depth, int WN, bool SlcB, bool VectorA, int LSU = 4 / WN, bool SlcC = false>
CK_TILE_HOST int launch_decode_splitk_cfg(void* args, int groups, hipStream_t stream, int m, int n)
{
    using Pipeline = DecodeSplitKPipeline<Rows, Depth, WN, SlcB, VectorA, LSU, SlcC>;
    if(n % Pipeline::BN != 0)
        return -1;
    const int mt  = (m + Pipeline::BM - 1) / Pipeline::BM;
    const int tpg = mt * (n / Pipeline::BN);
    return launch_bf16_nn_decode_grid<Pipeline>(
        args, groups, stream, static_cast<uint64_t>(groups) * tpg, tpg);
}

template <int Rows, int WN, bool SlcB, bool VectorA>
CK_TILE_HOST int launch_decode_splitk(void* args, int groups, hipStream_t stream, int m, int n)
{
    return launch_decode_splitk_cfg<Rows, 4, WN, SlcB, VectorA, 4 / WN, false>(
        args, groups, stream, m, n);
}

} // namespace
} // namespace ck_tile

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_splitk4_device_args(
    void* args, int groups, hipStream_t stream, uint64_t tiles, int tpg, int m, int n, int k)
{
    (void)tiles;
    (void)tpg;
    if(args == nullptr || groups < 1 || groups > 1024 || m < 1 || m > 64 || n < 64 || n % 64 != 0 ||
       k < 256 || k % 256 != 0 || k > 8192)
        return -1;
    const bool use_wn2 =
        (n % 128 == 0) &&
        ((k >= 2048) || (k == 768 && ((m <= 16 && groups == 4) || (m > 16 && groups >= 32))));
    if(use_wn2)
    {
        if(m <= 16)
            return ck_tile::launch_decode_splitk<1, 2, false, false>(args, groups, stream, m, n);
        return ck_tile::launch_decode_splitk<2, 2, false, true>(args, groups, stream, m, n);
    }
    if(groups == 64 && m == 64 && n == 256 && k == 512)
    {
        using Pipeline = ck_tile::DecodeSplitKPipeline<2, 4, 1, false, true, 4, false, 8, true, 4>;
        return ck_tile::launch_bf16_nn_decode_grid<Pipeline, 8>(
            args, groups, stream, static_cast<uint64_t>(groups) * 8, 8);
    }
    if(m <= 16)
        return ck_tile::launch_decode_splitk<1, 1, false, false>(args, groups, stream, m, n);
    return ck_tile::launch_decode_splitk<2, 1, false, true>(args, groups, stream, m, n);
}

namespace {

using Bf16     = ck_tile::bf16_t;
using Row      = ck_tile::tensor_layout::gemm::RowMajor;
using GroupArg = ck_tile::UniversalGemmKernelArgs<1, 1, 0>;
using ck_tile::address_space_enum;
using ck_tile::safe_underlying_type_t;

template <typename Config>
using Shape = ck_tile::TileGemmShape<
    ck_tile::sequence<Config::M_Tile, Config::N_Tile, Config::K_Tile>,
    ck_tile::sequence<Config::M_Warp, Config::N_Warp, Config::K_Warp>,
    ck_tile::sequence<Config::M_Warp_Tile, Config::N_Warp_Tile, Config::K_Warp_Tile>>;

template <typename Config>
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

template <typename Config>
using Problem = ck_tile::UniversalGemmPipelineProblem<Bf16,
                                                      Bf16,
                                                      float,
                                                      Shape<Config>,
                                                      Traits<Config>,
                                                      Config::Scheduler,
                                                      true,
                                                      ck_tile::TailNumber::Full,
                                                      ck_tile::null_type,
                                                      ck_tile::null_type,
                                                      false,
                                                      2,
                                                      2>;

CK_TILE_DEVICE ck_tile::V7UniformTileParams tile_params(const GroupArg& arg, int row, int col)
{
    ck_tile::V7UniformTileParams p{};
    p.a_ptr    = arg.as_ptr[0];
    p.b_ptr    = arg.bs_ptr[0];
    p.d_ptr    = arg.e_ptr;
    p.m        = arg.M;
    p.n        = arg.N;
    p.k        = arg.K;
    p.a_stride = arg.stride_As[0];
    p.b_stride = arg.stride_Bs[0];
    p.d_stride = arg.stride_E;
    p.m_start  = row;
    p.n_start  = col;
    return p;
}

using HeadPipeline =
    ck_tile::GemmPipelineV7M128K32<Problem<GemmConfigV7SmallExperiment<5>>, 128, false, 0, 0, 64>;
using TailPipeline =
    ck_tile::GemmPipelineV7SmallMK32Pgr4<Problem<GemmConfigV7SmallExperiment<1>>, 128, false, 64>;

struct SplitLastWave
{
    static constexpr int kBlockSize      = HeadPipeline::BlockSize;
    static constexpr int kColumnsPerTile = HeadPipeline::G::kBlockN;
    static constexpr int kLdsBytes       = HeadPipeline::G::kLdsBytes > TailPipeline::G::kLdsBytes
                                               ? HeadPipeline::G::kLdsBytes
                                               : TailPipeline::G::kLdsBytes;
    static_assert(HeadPipeline::BlockSize == TailPipeline::BlockSize);
    static_assert(HeadPipeline::G::kBlockM == 2 * TailPipeline::G::kBlockM);
    static_assert(kColumnsPerTile == TailPipeline::G::kBlockN);

    template <typename Pipeline>
    CK_TILE_DEVICE static void run(const ck_tile::V7UniformTileParams& p)
    {
        typename Pipeline::AccTile acc;
        Pipeline::run_tile(p, acc, nullptr);
        ck_tile::GroupedGemmV7SmallMStoreEpilogue<Bf16,
                                                  typename Pipeline::AccTile,
                                                  typename Pipeline::G,
                                                  true>::store_tile(p, acc, nullptr);
    }

    template <typename TilesPerGroup>
    CK_TILE_DEVICE void operator()(const void CK_TILE_CONSTANT_ADDRESS_SPACE* args,
                                   TilesPerGroup tiles_per_group,
                                   int head_tiles) const
    {
        const int block = ck_tile::get_block_1d_id();
        // Full waves use one CTA per 128x128 tile. The last wave has two
        // CTAs per tile, each computing a different half of M.
        const bool head         = block < head_tiles;
        const int tail_block    = block - head_tiles;
        const int tile          = head ? block : head_tiles + tail_block / 2;
        const int group         = tile / tiles_per_group;
        const int col           = (tile % tiles_per_group) * kColumnsPerTile;
        const auto* descriptors = reinterpret_cast<const ck_tile::GemmTransKernelArgImpl<0>*>(
            ck_tile::cast_pointer_to_generic_address_space(args));
        if(head)
            run<HeadPipeline>(tile_params(descriptors[group].group_karg, 0, col));
        else
            run<TailPipeline>(tile_params(
                descriptors[group].group_karg, (tail_block % 2) * TailPipeline::G::kBlockM, col));
    }
};

struct CoopFullM32W8
{
    using Geometry                     = ck_tile::decode_nn_cooperative::Geometry<2, 32, 4, 8>;
    static constexpr int kBlockSize    = 512;
    static constexpr int kMinOccupancy = 1;
    static constexpr int kLdsBytes     = Geometry::LdsBytes;

    CK_TILE_DEVICE static void run_tile(const GroupArg& arg, int tile, int)
    {
        const ck_tile::decode_nn_mainline::Params p{static_cast<const uint16_t*>(arg.as_ptr[0]),
                                                    static_cast<const uint16_t*>(arg.bs_ptr[0]),
                                                    static_cast<uint16_t*>(arg.e_ptr),
                                                    32,
                                                    arg.N,
                                                    arg.K,
                                                    arg.stride_As[0],
                                                    arg.stride_Bs[0],
                                                    arg.stride_E,
                                                    tile * 128};
        ck_tile::decode_nn_cooperative::run<2, 32, 4, false, false, 8, false, 64, 2048, 1024>(p);
    }
};

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_split_last_wave_device_args(
    void* args, int groups, hipStream_t stream, int tiles_per_group, int cu)
{
    if(args == nullptr || groups <= 0 || tiles_per_group <= 0 || cu <= 0)
        return -1;
    const int total   = groups * tiles_per_group;
    const int tail    = total % cu;
    const auto launch = [&](auto divisor) {
        const auto kernel = ck_tile::make_kernel<SplitLastWave::kBlockSize, 1>(
            SplitLastWave{},
            dim3(static_cast<unsigned>(total + tail)),
            dim3(SplitLastWave::kBlockSize),
            SplitLastWave::kLdsBytes,
            ck_tile::cast_pointer_to_constant_address_space(args),
            divisor,
            total - tail);
        ck_tile::launch_kernel(ck_tile::stream_config{stream}, kernel);
    };
    if(tiles_per_group == 8)
        launch(ck_tile::number<8>{});
    else
        launch(tiles_per_group);
    return 0;
}

extern "C" int ck_tile_hcu_grouped_gemm_bf16_nn_decode_coop_m32_w8_device_args(void* args,
                                                                               int groups,
                                                                               hipStream_t stream)
{
    if(args == nullptr || groups <= 0)
        return -1;
    constexpr int tiles_per_group = 8;
    return ck_tile::launch_bf16_nn_decode_grid<CoopFullM32W8, tiles_per_group>(
        args, groups, stream, static_cast<uint64_t>(groups) * tiles_per_group, tiles_per_group);
}
