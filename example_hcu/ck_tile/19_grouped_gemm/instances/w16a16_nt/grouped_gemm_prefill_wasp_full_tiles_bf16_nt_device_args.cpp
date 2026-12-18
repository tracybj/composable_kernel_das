// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "grouped_gemm_prefill_device_args.hpp"
#include "../grouped_gemm_impl.hpp"

template <typename T>
int launch_grouped_gemm_prefill_wasp_full_tiles(void* args, int groups, int m, int n, int k,
                                               hipStream_t stream)
{
    using Config = GemmConfigWasp256<T>;
    return launch_grouped_gemm_prefill_wasp_config<Config>(args, groups, m, n, k, stream);
}

template int launch_grouped_gemm_prefill_wasp_full_tiles<ck_tile::bf16_t>(void*, int, int, int, int, hipStream_t);

template int launch_grouped_gemm_prefill_wasp_full_tiles<ck_tile::half_t>(void*, int, int, int, int, hipStream_t);
