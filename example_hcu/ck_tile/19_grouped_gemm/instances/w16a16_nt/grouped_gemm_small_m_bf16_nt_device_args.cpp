// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nt_small_m_kernel.hpp"

#include <cstdint>

// Internal provider for the public device-args adapter. The adapter checks the
// device architecture and the caller's explicit SmallM descriptor promise.
// Keep the descriptors unchanged: SmallM uses group_karg and computes its own
// (tile, group) grid, independently of the generic kernel's block_start/end.
int launch_grouped_gemm_small_m_device_args(const ck_tile::GroupedGemmProblem& problem,
                                            void* device_args,
                                            hipStream_t stream)
{
    if(device_args == nullptr || !ck_tile::is_grouped_gemm_small_m_compatible(problem))
        return static_cast<int>(hipErrorInvalidValue);

    const auto launch = problem.data_type == ck_tile::GroupedGemmDataType::fp16
        ? ck_tile::launch_grouped_gemm_small_m<ck_tile::half_t>
        : ck_tile::launch_grouped_gemm_small_m<ck_tile::bf16_t>;
    return static_cast<int>(launch(static_cast<const ck_tile::GemmTransKernelArg*>(device_args),
                                   problem.group_count, problem.m.extent, problem.n.extent,
                                   problem.k.extent, stream));
}
