// SPDX-License-Identifier: MIT
#pragma once

#include "ck_tile/core.hpp"
#include <hip/hip_runtime.h>

// The full-tile WASP variants live in a separate code object.

template <typename T>
int launch_grouped_gemm_prefill_wasp(void* args, int groups, int m, int n, int k, hipStream_t stream);
extern template int launch_grouped_gemm_prefill_wasp<ck_tile::bf16_t>(
    void*, int, int, int, int, hipStream_t);
extern template int launch_grouped_gemm_prefill_wasp<ck_tile::half_t>(
    void*, int, int, int, int, hipStream_t);

template <typename T>
int launch_grouped_gemm_prefill_wasp_full_tiles(void* args, int groups, int m, int n, int k, hipStream_t stream);
extern template int launch_grouped_gemm_prefill_wasp_full_tiles<ck_tile::bf16_t>(
    void*, int, int, int, int, hipStream_t);
extern template int launch_grouped_gemm_prefill_wasp_full_tiles<ck_tile::half_t>(
    void*, int, int, int, int, hipStream_t);

template <typename T>
int launch_grouped_gemm_prefill_uniform256(void* args, int groups, int m, int n, int k, hipStream_t stream);
extern template int launch_grouped_gemm_prefill_uniform256<ck_tile::bf16_t>(
    void*, int, int, int, int, hipStream_t);
extern template int launch_grouped_gemm_prefill_uniform256<ck_tile::half_t>(
    void*, int, int, int, int, hipStream_t);
