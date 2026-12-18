// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "grouped_gemm_prefill_device_args.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nt_prefill_kernel.hpp"

template <typename T>
int launch_grouped_gemm_prefill_uniform256(void* args, int groups, int m, int n, int k,
                                         hipStream_t stream)
{
    return static_cast<int>(ck_tile::launch_grouped_gemm_prefill<false, 1, 256, 8, T>(
        static_cast<const ck_tile::GemmTransKernelArg*>(args), groups, m, n, k, stream));
}

template int launch_grouped_gemm_prefill_uniform256<ck_tile::bf16_t>(void*, int, int, int, int, hipStream_t);

template int launch_grouped_gemm_prefill_uniform256<ck_tile::half_t>(void*, int, int, int, int, hipStream_t);
