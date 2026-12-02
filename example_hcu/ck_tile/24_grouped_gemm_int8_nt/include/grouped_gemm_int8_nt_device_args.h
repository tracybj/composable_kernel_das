// SPDX-License-Identifier: MIT
#ifndef CK_TILE_EXAMPLE_GROUPED_GEMM_INT8_NT_DEVICE_ARGS_H
#define CK_TILE_EXAMPLE_GROUPED_GEMM_INT8_NT_DEVICE_ARGS_H

#include <stddef.h>
#include <stdint.h>

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"

#ifdef __cplusplus
extern "C" {
#endif

// Generalized device-args v2 ABI version, extensible across layouts, dtypes,
// and quantization schemes (w16a16, w8a8_int8, w8a8_fp8, w4a16, w4a8).
#define CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION 2u

// Historical macro retained for source compatibility with INT8 NT v2 callers.
#define CK_TILE_HCU_GROUPED_GEMM_SCALED_ABI_VERSION CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION

typedef enum ck_tile_hcu_grouped_gemm_ext_data_type_v2
{
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INVALID_V2  = 0,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2     = 1,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2     = 2,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2     = 3,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT4_V2     = 4,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP8_E4M3_V2 = 5,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP8_E5M2_V2 = 6
} ck_tile_hcu_grouped_gemm_ext_data_type_v2;

typedef enum ck_tile_hcu_grouped_gemm_ext_data_type_mask_v2
{
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_FP16_V2     = 1u << 0,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_BF16_V2     = 1u << 1,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_INT8_V2     = 1u << 2,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_INT4_V2     = 1u << 3,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_FP8_E4M3_V2 = 1u << 4,
    CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_FP8_E5M2_V2 = 1u << 5
} ck_tile_hcu_grouped_gemm_ext_data_type_mask_v2;

typedef enum ck_tile_hcu_grouped_gemm_quant_mode_v2
{
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_INVALID_V2             = 0,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_NONE_V2                = 1,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_TENSORWISE_V2          = 2,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2 = 3,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_GROUPWISE_K_V2         = 4
} ck_tile_hcu_grouped_gemm_quant_mode_v2;

typedef enum ck_tile_hcu_grouped_gemm_quant_mode_mask_v2
{
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_NONE_V2                = 1u << 0,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_TENSORWISE_V2          = 1u << 1,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2 = 1u << 2,
    CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_GROUPWISE_K_V2         = 1u << 3
} ck_tile_hcu_grouped_gemm_quant_mode_mask_v2;

typedef enum ck_tile_hcu_grouped_gemm_quant_flags_v2
{
    // A/B/C strides are dense row-major (K/K/N for NT), A scale is scalar per
    // group, B is per channel, and both scales are present in nonempty groups.
    CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2   = 1u << 0,
    // Reserved former packed-B flag. Select/run reject requests that set it.
    CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_PACKED_B_AVAILABLE_V2    = 1u << 1,
    // Reserved for asymmetric zero-point quantization (e.g. w4a16/w4a8).
    CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_ASYMMETRIC_ZERO_POINT_V2 = 1u << 2,
    // Scales stored as FP32 (default when zero for channelwise INT8).
    CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2      = 1u << 3
} ck_tile_hcu_grouped_gemm_quant_flags_v2;

typedef enum ck_tile_hcu_grouped_gemm_ext_contract_flags_v2
{
    // Matches v1 C transposed view contract bit.
    CK_TILE_HCU_GROUPED_GEMM_EXT_CONTRACT_C_TRANSPOSED_VIEW_V2 =
        CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_C_TRANSPOSED_VIEW_V1,
    CK_TILE_HCU_GROUPED_GEMM_EXT_CONTRACT_PACKED_B_V2              = 1u << 1,
    CK_TILE_HCU_GROUPED_GEMM_EXT_CONTRACT_INT4_NIBBLE_K_PACKED_V2  = 1u << 2,
    CK_TILE_HCU_GROUPED_GEMM_EXT_CONTRACT_ZERO_POINT_REQUIRED_V2   = 1u << 3
} ck_tile_hcu_grouped_gemm_ext_contract_flags_v2;

// Generalized problem summary supporting dtype/layout/quantization combinations
// without reading GPU group lengths on the selector path.
typedef struct ck_tile_hcu_grouped_gemm_problem_v2
{
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t a_data_type;    // ck_tile_hcu_grouped_gemm_ext_data_type_v2
    int32_t b_data_type;    // ck_tile_hcu_grouped_gemm_ext_data_type_v2
    int32_t c_data_type;    // ck_tile_hcu_grouped_gemm_ext_data_type_v2
    int32_t layout;         // ck_tile_hcu_grouped_gemm_layout_v1
    int32_t quant_mode;     // ck_tile_hcu_grouped_gemm_quant_mode_v2
    int32_t group_size;     // K group size for GROUPWISE_K, 0 otherwise
    int32_t group_count;
    int32_t k_batch;        // Must be 1 for current precompiled kernels
    uint32_t problem_flags; // ck_tile_hcu_grouped_gemm_problem_flags_v1
    uint32_t quant_flags;   // ck_tile_hcu_grouped_gemm_quant_flags_v2
    ck_tile_hcu_grouped_gemm_dimension_v1 m;
    ck_tile_hcu_grouped_gemm_dimension_v1 n;
    ck_tile_hcu_grouped_gemm_dimension_v1 k;
    // Upper bound on every actual M. For a common M, this must equal m.extent.
    int32_t max_m;
    // Upper bounds on the group strides, in elements.
    int32_t max_stride_a;
    int32_t max_stride_b;
    int32_t max_stride_c;
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_problem_v2;

// One entry per group in GPU memory. Strides are 0 for scalar and 1 for
// per-row A or per-column B. A null pointer represents unit scale.
typedef struct ck_tile_hcu_grouped_gemm_int8_scale_v2
{
    const float* a;
    const float* b;
    int32_t a_stride;
    int32_t b_stride;
} ck_tile_hcu_grouped_gemm_int8_scale_v2;

typedef struct ck_tile_hcu_grouped_gemm_launch_v2
{
    uint32_t struct_size;
    uint32_t abi_version;
    // GPU GemmTransKernelArg array, caller-owned and kept alive until stream completion.
    const void* device_args;
    // GPU per-group scale array (ck_tile_hcu_grouped_gemm_int8_scale_v2[group_count]
    // for CHANNELWISE_ROW_COL FP32 scaling).
    const void* device_scales;
    // Optional auxiliary quant descriptor (e.g. groupwise scales/zero-points); must be NULL
    // when not required by the selected instance.
    const void* device_quant_args;
    // Caller-owned preallocated workspace; must satisfy ck_tile_hcu_grouped_gemm_workspace_size_v2.
    void* workspace;
    uint64_t workspace_bytes;
    uint32_t num_cu; // Must be zero (default CK grid).
    uint32_t expected_instance_id;
    void* stream;
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_launch_v2;

typedef struct ck_tile_hcu_grouped_gemm_candidate_info_v2
{
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t instance_id;
    uint32_t architecture_mask; // ck_tile_hcu_grouped_gemm_architecture_mask_v1
    uint32_t a_data_type_mask;  // ck_tile_hcu_grouped_gemm_ext_data_type_mask_v2
    uint32_t b_data_type_mask;  // ck_tile_hcu_grouped_gemm_ext_data_type_mask_v2
    uint32_t c_data_type_mask;  // ck_tile_hcu_grouped_gemm_ext_data_type_mask_v2
    uint32_t layout_mask;       // ck_tile_hcu_grouped_gemm_layout_mask_v1
    uint32_t quant_mode_mask;   // ck_tile_hcu_grouped_gemm_quant_mode_mask_v2
    uint32_t contract_flags;    // ck_tile_hcu_grouped_gemm_ext_contract_flags_v2
    uint64_t workspace_bytes;
    char canonical_name[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_candidate_info_v2;

// Generalized v2 public C ABI following: select -> query -> build device args -> run.
// Uses ck_tile_hcu_grouped_gemm_selection_v1 (struct_size and abi_version = 1).
int ck_tile_hcu_grouped_gemm_select_device_args_v2(
    const ck_tile_hcu_grouped_gemm_problem_v2* problem,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

int ck_tile_hcu_grouped_gemm_query_instance_v2(
    uint32_t instance_id,
    ck_tile_hcu_grouped_gemm_candidate_info_v2* candidate);

int ck_tile_hcu_grouped_gemm_workspace_size_v2(
    const ck_tile_hcu_grouped_gemm_problem_v2* problem,
    size_t* workspace_bytes);

int ck_tile_hcu_grouped_gemm_run_device_args_v2(
    const ck_tile_hcu_grouped_gemm_problem_v2* problem,
    const ck_tile_hcu_grouped_gemm_launch_v2* launch,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

// Size in bytes of one opaque device kernel argument element (ck_tile::GemmTransKernelArg).
size_t ck_tile_hcu_grouped_gemm_device_args_size_v2(void);

// ---------------------------------------------------------------------------
// Historical INT8-NT-specific v2 entry points (retained for compatibility)
// ---------------------------------------------------------------------------

typedef enum ck_tile_hcu_grouped_gemm_int8_flags_v2
{
    // A/B/C strides are K/K/N, A scale is scalar per group, B is per channel,
    // and both scales are present in every nonempty group.
    CK_TILE_HCU_GROUPED_GEMM_INT8_DENSE_CHANNEL_SCALE_V2 =
        CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2,
    // Reserved former packed-B flag. Select/run reject requests that set it.
    CK_TILE_HCU_GROUPED_GEMM_INT8_PACKED_B_AVAILABLE_V2 =
        CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_PACKED_B_AVAILABLE_V2
} ck_tile_hcu_grouped_gemm_int8_flags_v2;

typedef enum ck_tile_hcu_grouped_gemm_int8_contract_v2
{
    CK_TILE_HCU_GROUPED_GEMM_INT8_PACKED_B_V2 = 1u << 0
} ck_tile_hcu_grouped_gemm_int8_contract_v2;

typedef struct ck_tile_hcu_grouped_gemm_int8_problem_v2
{
    uint32_t struct_size;
    uint32_t abi_version;
    // CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_{BF16,FP16}_V1.
    int32_t output_type;
    int32_t group_count;
    uint32_t problem_flags; // ck_tile_hcu_grouped_gemm_problem_flags_v1
    uint32_t int8_flags;
    ck_tile_hcu_grouped_gemm_dimension_v1 m;
    int32_t n;
    int32_t k;
    // Upper bound on every actual M. For a common M, this must equal m.extent.
    int32_t max_m;
    // Upper bounds on the group strides, in elements.
    int32_t max_stride_a;
    int32_t max_stride_b;
    int32_t max_stride_c;
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_int8_problem_v2;

typedef struct ck_tile_hcu_grouped_gemm_int8_launch_v2
{
    uint32_t struct_size;
    uint32_t abi_version;
    // GPU GemmTransKernelArg array. A/C are row-major, B is logical NT.
    // Bind original row-major [N,K] B with its actual row stride. k_batch = 1.
    const void* device_args;
    const ck_tile_hcu_grouped_gemm_int8_scale_v2* device_scales;
    uint32_t num_cu; // Currently must be zero (default grid).
    uint32_t expected_instance_id;
    void* stream;
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_int8_launch_v2;

typedef struct ck_tile_hcu_grouped_gemm_int8_candidate_info_v2
{
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t instance_id;
    uint32_t architecture_mask;
    uint32_t layout_mask;
    int32_t output_type;
    uint32_t contract_flags;
    char canonical_name[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_int8_candidate_info_v2;

int ck_tile_hcu_grouped_gemm_select_int8_nt_device_args_v2(
    const ck_tile_hcu_grouped_gemm_int8_problem_v2* problem,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

int ck_tile_hcu_grouped_gemm_query_int8_nt_instance_v2(
    uint32_t instance_id,
    ck_tile_hcu_grouped_gemm_int8_candidate_info_v2* candidate);

int ck_tile_hcu_grouped_gemm_run_int8_nt_device_args_v2(
    const ck_tile_hcu_grouped_gemm_int8_problem_v2* problem,
    const ck_tile_hcu_grouped_gemm_int8_launch_v2* launch,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

// Size in bytes of one opaque device kernel argument element (GemmTransKernelArg).
size_t ck_tile_hcu_grouped_gemm_int8_nt_device_args_size_v2(void);

// Historical descriptor retained for source and binary compatibility.
typedef struct ck_tile_hcu_grouped_gemm_int8_pack_arg_v2
{
    const int8_t* source;
    int8_t* packed;
    int32_t n;
    int32_t k;
    int32_t stride;
} ck_tile_hcu_grouped_gemm_int8_pack_arg_v2;

// Historical API retained for ABI compatibility. Always returns UNSUPPORTED.
int ck_tile_hcu_grouped_gemm_pack_int8_nt_weights_v2(
    const ck_tile_hcu_grouped_gemm_int8_pack_arg_v2* device_args,
    int32_t group_count,
    int32_t n,
    int32_t k,
    void* stream);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // CK_TILE_EXAMPLE_GROUPED_GEMM_INT8_NT_DEVICE_ARGS_H
