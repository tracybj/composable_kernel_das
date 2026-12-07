// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#ifndef CK_TILE_OPS_GEMM_GROUPED_GEMM_DEVICE_ARGS_H
#define CK_TILE_OPS_GEMM_GROUPED_GEMM_DEVICE_ARGS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION 1u
#define CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY 160u

typedef enum ck_tile_hcu_grouped_gemm_device_args_status_v1
{
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1           = 0,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1  = -1,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1       = -2,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1   = -3,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1  = -4,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1       = -5,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1 = -6,
    CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1    = -100
} ck_tile_hcu_grouped_gemm_device_args_status_v1;

typedef enum ck_tile_hcu_grouped_gemm_data_type_v1
{
    CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INVALID_V1 = 0,
    CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1    = 1,
    CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1    = 2
} ck_tile_hcu_grouped_gemm_data_type_v1;

typedef enum ck_tile_hcu_grouped_gemm_layout_v1
{
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_INVALID_V1 = 0,
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1      = 1,
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1      = 2,
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_TN_V1      = 3
} ck_tile_hcu_grouped_gemm_layout_v1;

// Stable IDs name precompiled CK candidates. Consumers may select among
// already-linked entries, but cannot instantiate C++ templates at runtime.
typedef enum ck_tile_hcu_grouped_gemm_instance_id_v1
{
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NONE_V1 = 0,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_SELECTED_V1 = 1000,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BF16_NN_FIXED_SRD_LDS8_V1 = 1001,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BF16_NN_FAST_VMEM3_V1 = 1002,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_BLAS_TRANSPOSED_V1 = 1003,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_BW_FAMILY_LOGICAL_K_TAIL_V1 = 1004,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_256_M_ONLY_PADDING_V1 = 2000,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_DSREADM_BACKWARD_M_ONLY_PADDING_V1 = 2001,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX936_V3_DEFAULT_BACKWARD_M_ONLY_PADDING_V1 = 2002,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX938_MLS_LARGE_256_V1 = 3000,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_GFX938_MLS_SMALL_128_V1 = 3001,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_M_ONLY_PADDING_V1 = 4000,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_128_FULL_PADDING_V1 = 4001,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_NONPADDING_V1 = 4002,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_FULL_PADDING_V1 = 4003,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_V1 = 4009,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V3_128_M4_FULL_PADDING_GFX936_V1 = 4010,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V4_64_M01_4_GFX936_V1 = 4011,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V6_M32_NONPADDING_MLE8_FAMILY_B_GFX936_V1 = 4104,
    // v7: the uniform Direct-to-LDS NN / TN kernels driven through the
    // device-args ABI.
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V7_BF16_NN_V1 = 5000,
    CK_TILE_HCU_GROUPED_GEMM_INSTANCE_V8_BF16_TN_V1 = 5001
} ck_tile_hcu_grouped_gemm_instance_id_v1;

typedef enum ck_tile_hcu_grouped_gemm_candidate_family_v1
{
    CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_BW_V1 = 0,
    CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX936_V3_V1 = 1,
    CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_GFX938_MLS_V1 = 2,
    CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V4_V1 = 3,
    CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_V7_V1 = 4
} ck_tile_hcu_grouped_gemm_candidate_family_v1;

typedef enum ck_tile_hcu_grouped_gemm_architecture_mask_v1
{
    CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1 = 1u << 0,
    CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1 = 1u << 1,
    CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX946_V1 = 1u << 2
} ck_tile_hcu_grouped_gemm_architecture_mask_v1;

typedef enum ck_tile_hcu_grouped_gemm_data_type_mask_v1
{
    CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V1 = 1u << 0,
    CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V1 = 1u << 1
} ck_tile_hcu_grouped_gemm_data_type_mask_v1;

typedef enum ck_tile_hcu_grouped_gemm_layout_mask_v1
{
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1 = 1u << 0,
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1 = 1u << 1,
    CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_TN_V1 = 1u << 2
} ck_tile_hcu_grouped_gemm_layout_mask_v1;

typedef enum ck_tile_hcu_grouped_gemm_candidate_contract_flags_v1
{
    CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_CONTRACT_C_TRANSPOSED_VIEW_V1 = 1u << 0
} ck_tile_hcu_grouped_gemm_candidate_contract_flags_v1;

typedef enum ck_tile_hcu_grouped_gemm_dimension_kind_v1
{
    CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 = 0,
    CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1 = 1
} ck_tile_hcu_grouped_gemm_dimension_kind_v1;

typedef enum ck_tile_hcu_grouped_gemm_problem_flags_v1
{
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1 = 1u << 0,
    // Set only when the caller knows that host-visible per-group logical lengths differ.
    // A DEVICE_LENGTHS_WITH_CAPACITY dimension may still describe homogeneous groups.
    CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1  = 1u << 1
} ck_tile_hcu_grouped_gemm_problem_flags_v1;

typedef enum ck_tile_hcu_grouped_gemm_selection_reason_v1
{
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_INVALID_CONTRACT_V1 = 0,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_BW_FAMILY_V1        = 1,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_GFX936_V3_V1        = 2,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_GFX938_MLS_V1       = 3,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_V4_ALIGNED_V1       = 4,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_V4_BF16_PADDING_V1  = 5,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_V4_N_ALIGNED_V1     = 6,
    CK_TILE_HCU_GROUPED_GEMM_SELECTION_V4_FALLBACK_V1      = 7
} ck_tile_hcu_grouped_gemm_selection_reason_v1;

// These opt-outs expose CK's rollback policy without letting a consumer name
// or instantiate a C++ template. Zero selects the CK production policy.
typedef enum ck_tile_hcu_grouped_gemm_policy_disable_flags_v1
{
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BW_FAMILY_V1 = 1u << 0,
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_V3_V1  = 1u << 1,
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_DSREADM_V1 = 1u << 2,
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX938_MLS_V1 = 1u << 3,
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_GFX936_BF16_NN_PROMOTED_V1 = 1u << 4,
    CK_TILE_HCU_GROUPED_GEMM_POLICY_DISABLE_BF16_TN_LOGICAL_K_TAIL_V1 = 1u << 5
} ck_tile_hcu_grouped_gemm_policy_disable_flags_v1;

typedef struct ck_tile_hcu_grouped_gemm_dimension_v1
{
    uint32_t kind;
    uint32_t reserved;
    int64_t extent;
} ck_tile_hcu_grouped_gemm_dimension_v1;

// `extent` is a logical common length or a host-visible backing capacity. The
// API never copies or reads the device-resident per-group lengths.
typedef struct ck_tile_hcu_grouped_gemm_problem_v1
{
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t data_type;
    int32_t layout;
    int32_t group_count;
    uint32_t problem_flags;
    uint32_t policy_disable_flags;
    uint32_t reserved0;
    ck_tile_hcu_grouped_gemm_dimension_v1 m;
    ck_tile_hcu_grouped_gemm_dimension_v1 n;
    ck_tile_hcu_grouped_gemm_dimension_v1 k;
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_problem_v1;

typedef struct ck_tile_hcu_grouped_gemm_selection_v1
{
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t instance_id;
    int32_t reason;
    char instance_name[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_selection_v1;

typedef struct ck_tile_hcu_grouped_gemm_launch_v1
{
    uint32_t struct_size;
    uint32_t abi_version;
    const void* device_args;
    uint32_t num_cu;
    uint32_t expected_instance_id;
    void* stream;
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_launch_v1;

typedef struct ck_tile_hcu_grouped_gemm_candidate_info_v1
{
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t instance_id;
    int32_t family;
    uint32_t architecture_mask;
    uint32_t data_type_mask;
    uint32_t layout_mask;
    uint32_t contract_flags;
    char canonical_name[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_candidate_info_v1;

int ck_tile_hcu_grouped_gemm_select_device_args_v1(
    const ck_tile_hcu_grouped_gemm_problem_v1* problem,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

int ck_tile_hcu_grouped_gemm_run_device_args_v1(
    const ck_tile_hcu_grouped_gemm_problem_v1* problem,
    const ck_tile_hcu_grouped_gemm_launch_v1* launch,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

const char* ck_tile_hcu_grouped_gemm_instance_name_v1(uint32_t instance_id);

int ck_tile_hcu_grouped_gemm_query_instance_v1(
    uint32_t instance_id,
    ck_tile_hcu_grouped_gemm_candidate_info_v1* candidate);

// ---------------------------------------------------------------------------
// Quantized device-args v2 C ABI extension (w8 / w4; v1 remains non-quantized).
// Compatible extension: v1 structures and meanings remain unchanged.
// ---------------------------------------------------------------------------
#define CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION 2u
#define CK_TILE_HCU_GROUPED_GEMM_SELECTION_W8A8_INT8_NT_V2 20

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

// Enumerate and test specific compiled instances for offline tuning.
typedef enum ck_tile_hcu_grouped_gemm_candidate_support_status_v1
{
    CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1        = 0,
    CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1      = 1,
    CK_TILE_HCU_GROUPED_GEMM_SUPPORT_INVALID_ARGUMENT_V1 = 2,
    CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1 = 3
} ck_tile_hcu_grouped_gemm_candidate_support_status_v1;

typedef struct ck_tile_hcu_grouped_gemm_candidate_probe_v2
{
    uint32_t struct_size;
    uint32_t abi_version;   // CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2
    uint32_t instance_id;
    int32_t support_status; // ck_tile_hcu_grouped_gemm_candidate_support_status_v1
    uint32_t architecture_mask;
    uint32_t a_data_type_mask;
    uint32_t b_data_type_mask;
    uint32_t c_data_type_mask;
    uint32_t layout_mask;
    uint32_t quant_mode_mask;
    uint32_t contract_flags;
    uint64_t workspace_bytes;
    char canonical_name[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
    uint64_t reserved[4];
} ck_tile_hcu_grouped_gemm_candidate_probe_v2;

int ck_tile_hcu_grouped_gemm_list_candidates_v2(
    uint32_t* instance_ids, size_t capacity, size_t* count);

int ck_tile_hcu_grouped_gemm_probe_instance_v2(
    const ck_tile_hcu_grouped_gemm_problem_v2* problem,
    uint32_t instance_id,
    ck_tile_hcu_grouped_gemm_candidate_probe_v2* probe);

int ck_tile_hcu_grouped_gemm_run_instance_v2(
    const ck_tile_hcu_grouped_gemm_problem_v2* problem,
    uint32_t instance_id,
    const ck_tile_hcu_grouped_gemm_launch_v2* launch,
    ck_tile_hcu_grouped_gemm_selection_v1* selection);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // CK_TILE_OPS_GEMM_GROUPED_GEMM_DEVICE_ARGS_H
