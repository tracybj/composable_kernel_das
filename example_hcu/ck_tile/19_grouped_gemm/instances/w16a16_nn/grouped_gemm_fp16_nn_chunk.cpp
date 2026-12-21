// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"
#include "ck_tile/ops/group_gemm/kernel/w16a16_nn_decode_kernel.hpp"

int launch_fp16_nn_v7(const ck_tile::GroupedGemmProblem&,
                      ck_tile::GroupedGemmInstanceId,
                      void*,
                      std::uint32_t,
                      hipStream_t);

int launch_fp16_nn_chunk(const ck_tile::GroupedGemmProblem& p,
                         ck_tile::GroupedGemmInstanceId id,
                         void* args,
                         hipStream_t stream)
{
    using Id  = ck_tile::GroupedGemmInstanceId;
    int chunk = 0;
    Id inner  = Id::fp16_nn_small_m_k32_exact;
    if(id == Id::fp16_nn_chunk8)
        chunk = 8;
    if(id == Id::fp16_nn_chunk16)
        chunk = 16;
    if(chunk == 0)
        return -1;
    const int groups = p.group_count;
    auto* descs      = static_cast<ck_tile::GemmTransKernelArgImpl<0>*>(args);
    auto part        = p;
    for(int first = 0; first < groups; first += chunk)
    {
        part.group_count = std::min(chunk, groups - first);
        const int status = launch_fp16_nn_v7(part, inner, descs + first, 0, stream);
        if(status)
            return status;
    }
    return 0;
}
