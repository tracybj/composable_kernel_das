// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_selector.hpp"
#include "ck_tile/host/device_prop.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
extern "C" std::size_t ck_tile_w8a8_int8_nt_device_args_size_private();
extern "C" int ck_tile_w8a8_int8_nt_probe_private(
    unsigned, int, int, int, int, int, int, int, int, int);
extern "C" int ck_tile_w8a8_int8_nt_launch_private(
    unsigned, unsigned, const void*, const void*, int, int, int, hipStream_t);
#endif

namespace {

using Problem   = ck_tile_hcu_grouped_gemm_problem_v2;
using Launch    = ck_tile_hcu_grouped_gemm_launch_v2;
using Candidate = ck_tile_hcu_grouped_gemm_candidate_info_v2;
using Selection = ck_tile_hcu_grouped_gemm_selection_v1;

constexpr int UnsupportedArch = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1;
constexpr int Success         = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1;
constexpr int Invalid         = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
constexpr int Unsupported     = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
constexpr int Mismatch        = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1;
constexpr int InternalError   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;
constexpr auto V2Abi          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_V2_ABI_VERSION;

bool dispatch_trace_enabled()
{
    const char* value = std::getenv("CK_TILE_HCU_GROUPED_GEMM_DISPATCH_TRACE");
    return value != nullptr && value[0] != '0';
}

template <typename T>
int validate(const T* argument, uint32_t version)
{
    if(argument == nullptr)
        return Invalid;
    if(argument->struct_size < sizeof(T))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1;
    if(argument->abi_version != version)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1;
    if(!std::all_of(std::begin(argument->reserved),
                    std::end(argument->reserved),
                    [](uint64_t reserved) { return reserved == 0; }))
        return Invalid;
    return Success;
}

int validate_launch(const Launch* launch)
{
    const int status = validate(launch, V2Abi);
    if(status != Success)
        return status;
    if(launch->device_args == nullptr || launch->device_scales == nullptr)
        return Invalid;
    if(launch->device_quant_args != nullptr || launch->num_cu != 0)
        return Unsupported;
    return Success;
}

struct Instance
{
    uint32_t id;
    int32_t ext_c_data_type;
    unsigned key;
    const char* name;
};

Instance find_instance(uint32_t id)
{
    const auto key = ck_tile::int8_nt_instance_key(id);
    const char* name = ck_tile::int8_nt_instance_name(key);
    if(name == nullptr)
        return {};
    const bool is_fp16 = (id & ck_tile::Int8NtFp16Bit) != 0;
    return {id,
            is_fp16 ? CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2
                    : CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2,
            static_cast<unsigned>(key),
            name};
}

void copy_instance_name(char* out, const Instance& instance)
{
    const bool bf16 = instance.ext_c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2;
    std::snprintf(out,
                  CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY,
                  "gfx936_w8a8_int8_nt_%s_%s",
                  bf16 ? "bf16" : "fp16",
                  instance.name);
}

struct NtProblemShape
{
    std::int32_t n;
    std::int32_t k;
    bool common;
    bool uniform;
    bool dense;
};

int validate_problem(const Problem* p, NtProblemShape& shape)
{
    const int status = validate(p, V2Abi);
    if(status != Success)
        return status;

    constexpr unsigned Empty  = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
    constexpr unsigned Ragged = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
    constexpr unsigned Dense  = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2;
    constexpr unsigned Packed = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_PACKED_B_AVAILABLE_V2;
    constexpr unsigned Zp     = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_ASYMMETRIC_ZERO_POINT_V2;
    constexpr unsigned Fp32Sc = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    constexpr unsigned KnownQ = Dense | Packed | Zp | Fp32Sc;

    if((p->problem_flags & ~(Empty | Ragged)) || (p->quant_flags & ~KnownQ) ||
       p->m.reserved != 0 || p->n.reserved != 0 || p->k.reserved != 0)
        return Invalid;

    if(p->a_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INVALID_V2 ||
       p->b_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INVALID_V2 ||
       p->c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INVALID_V2 ||
       p->layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_INVALID_V1 ||
       p->quant_mode == CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_INVALID_V2 || p->group_count <= 0 ||
       p->k_batch <= 0 || p->group_size < 0)
        return Invalid;

    if(p->group_size != 0 && p->quant_mode != CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_GROUPWISE_K_V2)
        return Invalid;

    const bool n_common = p->n.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    const bool k_common = p->k.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    if(!n_common || !k_common)
        return Unsupported;
    if(p->n.extent <= 0 || p->k.extent <= 0 ||
       p->n.extent > std::numeric_limits<int32_t>::max() ||
       p->k.extent > std::numeric_limits<int32_t>::max())
        return Unsupported;
    const int32_t n = static_cast<int32_t>(p->n.extent);
    const int32_t k = static_cast<int32_t>(p->k.extent);

    if((p->quant_flags & (Packed | Zp)) != 0 || p->k_batch != 1 ||
       p->layout != CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1 ||
       p->a_data_type != CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2 ||
       p->b_data_type != CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2 ||
       (p->c_data_type != CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2 &&
        p->c_data_type != CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2) ||
       p->quant_mode != CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2)
        return Unsupported;

    const bool common = p->m.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    const bool capacity =
        p->m.kind == CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1;
    const bool uniform = common && (p->problem_flags & (Empty | Ragged)) == 0;
    const bool dense   = (p->quant_flags & Dense) != 0;
    if((!common && !capacity) ||
       (common && (p->m.extent != p->max_m || (p->problem_flags & Ragged))) || p->max_m <= 0 ||
       p->max_m > p->m.extent || p->m.extent <= 0 || p->max_stride_a < k ||
       p->max_stride_b < k || p->max_stride_c < n || p->max_stride_a % 16 != 0 ||
       p->max_stride_b % 16 != 0 || p->max_stride_c % 4 != 0 ||
       (dense && (p->max_stride_a != k || p->max_stride_b != k || p->max_stride_c != n)))
        return Invalid;

    constexpr auto MaxSpan = std::numeric_limits<int32_t>::max();
    if(int64_t(p->max_m) * p->max_stride_a > MaxSpan ||
       int64_t(p->max_m) * p->max_stride_c > MaxSpan || int64_t(n) * p->max_stride_b > MaxSpan)
        return Unsupported;

    if(ck_tile::get_hcu_target_enum() != ck_tile::hcu_target_enum::gfx936)
        return UnsupportedArch;
    shape = {n, k, common, uniform, dense};
    return Success;
}

int select_core(const Problem* p, Instance& instance)
{
    NtProblemShape shape{};
    const int status = validate_problem(p, shape);
    if(status != Success)
        return status;

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    (void)instance;
    return UnsupportedArch;
#else
    const auto [n, k, common, uniform, dense] = shape;
    constexpr auto MaxSpan = std::numeric_limits<int32_t>::max();
    constexpr unsigned Empty = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;
    constexpr unsigned Ragged = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
    ck_tile::GroupedGemmProblem summary{};
    summary.arch                     = ck_tile::GroupedGemmArch::gfx936;
    summary.layout                   = ck_tile::GroupedGemmLayout::nt;
    summary.group_count              = p->group_count;
    summary.m                        = common
                                           ? ck_tile::GroupedGemmDimensionSummary::Common(p->m.extent)
                                           : ck_tile::GroupedGemmDimensionSummary::DeviceLengthsWithCapacity(p->m.extent);
    summary.n                        = ck_tile::GroupedGemmDimensionSummary::Common(n);
    summary.k                        = ck_tile::GroupedGemmDimensionSummary::Common(k);
    summary.may_have_empty_groups    = (p->problem_flags & Empty) != 0;
    summary.group_lengths_are_ragged = (p->problem_flags & Ragged) != 0;
    if(!ck_tile::is_valid_w8a8_int8_nt_problem(summary))
        return Unsupported;

    const auto m       = p->max_m;
    const bool is_fp16 = p->c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2;
    const bool native  = uniform && (m % 256 == 0 || m == 128 || m == 64 || m == 32) &&
                        n % 256 == 0 && k % 128 == 0 && k < 16384 &&
                        int64_t(256) * p->max_stride_a <= MaxSpan;
    ck_tile::Int8NtSelectionDomain domain{};
    domain.native_wasp          = native;
    domain.uniform_nonempty     = uniform;
    domain.raw_transposed       = p->max_stride_a < 16384;
    domain.dense_scalar_a       = dense;
    domain.dense_channel_scales = dense;
    domain.fp16_output          = is_fp16;
    domain.contiguous_operands  = p->max_stride_a == k && p->max_stride_b == k &&
                                  p->max_stride_c == n;
    const auto id = ck_tile::select_int8_nt_instance(summary, m, ck_tile::get_num_cu(), domain);
    instance = find_instance(id);
    return instance.id == 0 ? Unsupported : Success;
#endif
}

uint64_t required_workspace_bytes(const Instance&) { return 0; }

int write_selection(const Instance& instance, Selection* out)
{
    const int status = validate(out, CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION);
    if(status != Success)
        return status;
    const uint32_t out_size = out->struct_size;
    *out                    = {};
    out->struct_size        = out_size;
    out->abi_version        = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    out->instance_id        = instance.id;
    out->reason             = CK_TILE_HCU_GROUPED_GEMM_SELECTION_W8A8_INT8_NT_V2;
    copy_instance_name(out->instance_name, instance);
    return Success;
}

int launch_core(const Problem* problem,
                const Launch* launch,
                const Instance& instance,
                Selection* output)
{
    int status = Success;
    if(launch->expected_instance_id != 0 && launch->expected_instance_id != instance.id)
        return Mismatch;

    const uint64_t needed_workspace = required_workspace_bytes(instance);
    if(launch->workspace_bytes < needed_workspace || (needed_workspace > 0 && launch->workspace == nullptr))
        return Invalid;

    if(output != nullptr)
    {
        status = write_selection(instance, output);
        if(status != Success)
            return status;
    }

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    (void)launch->stream;
    return UnsupportedArch;
#else
    const auto output_type =
        instance.ext_c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2
            ? ck_tile::int8_output_types::Bf16
            : ck_tile::int8_output_types::Fp16;
    const auto n = static_cast<int32_t>(problem->n.extent);
    const auto k = static_cast<int32_t>(problem->k.extent);
    status       = ck_tile_w8a8_int8_nt_launch_private(output_type,
                                                 instance.key,
                                                 launch->device_args,
                                                 launch->device_scales,
                                                 problem->group_count,
                                                 problem->max_m,
                                                 n,
                                                 static_cast<hipStream_t>(launch->stream));
    status       = status == 0 ? Success : InternalError;
    if(dispatch_trace_enabled() || status != Success)
    {
        char instance_name_buf[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
        copy_instance_name(instance_name_buf, instance);
        std::fprintf(stderr,
                     "CK_W8A8_INT8_NT_GROUPED_GEMM_DISPATCH status=%d instance_id=%u "
                     "instance_name=%s c_data_type=%d group_count=%d max_m=%d n=%d k=%d "
                     "quant_flags=%u\n",
                     status,
                     instance.id,
                     instance_name_buf,
                     problem->c_data_type,
                     problem->group_count,
                     problem->max_m,
                     n,
                     k,
                     problem->quant_flags);
    }
    return status;
#endif
}

int probe_core(const Problem* p, uint32_t req_id, Instance& instance)
{
    NtProblemShape shape{};
    const int status = validate_problem(p, shape);
    if(status != Success)
        return status;

#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    (void)req_id;
    (void)instance;
    return UnsupportedArch;
#else
    const Instance inst = find_instance(req_id);
    if(inst.id == 0 || inst.ext_c_data_type != p->c_data_type)
        return Unsupported;
    const int ok = ck_tile_w8a8_int8_nt_probe_private(inst.key,
                                                      p->group_count,
                                                      static_cast<int>(p->max_m),
                                                      shape.n,
                                                      shape.k,
                                                      p->max_stride_a,
                                                      p->max_stride_b,
                                                      p->max_stride_c,
                                                      shape.uniform ? 1 : 0,
                                                      shape.dense ? 1 : 0);
    if(!ok)
        return Unsupported;
    instance = inst;
    return Success;
#endif
}

} // namespace

extern "C" int ck_tile_hcu_grouped_gemm_select_device_args_v2(const Problem* problem,
                                                              Selection* output)
{
    try
    {
        Instance instance{};
        const int status = select_core(problem, instance);
        return status == Success ? write_selection(instance, output) : status;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_query_instance_v2(uint32_t id, Candidate* out)
{
    try
    {
        const int status = validate(out, V2Abi);
        if(status != Success)
            return status;
#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
        (void)id;
        return UnsupportedArch;
#else
        const auto instance = find_instance(id);
        if(instance.id == 0)
            return Unsupported;
        const uint32_t out_size = out->struct_size;
        *out                    = {};
        out->struct_size        = out_size;
        out->abi_version        = V2Abi;
        out->instance_id        = id;
        out->architecture_mask  = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
        out->a_data_type_mask   = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_INT8_V2;
        out->b_data_type_mask   = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_INT8_V2;
        out->c_data_type_mask =
            instance.ext_c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2
                ? CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_BF16_V2
                : CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_FP16_V2;
        out->layout_mask     = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1;
        out->quant_mode_mask = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2;
        out->contract_flags  = 0u;
        out->workspace_bytes = required_workspace_bytes(instance);
        copy_instance_name(out->canonical_name, instance);
        return Success;
#endif
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_workspace_size_v2(const Problem* problem,
                                                          std::size_t* workspace_bytes)
{
    try
    {
        if(workspace_bytes == nullptr)
            return Invalid;
        Instance instance{};
        const int status = select_core(problem, instance);
        if(status != Success)
            return status;
        *workspace_bytes = static_cast<std::size_t>(required_workspace_bytes(instance));
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_run_device_args_v2(const Problem* problem,
                                                           const Launch* launch,
                                                           Selection* output)
{
    try
    {
        const int status = validate_launch(launch);
        if(status != Success)
            return status;
        Instance instance{};
        const int selected = select_core(problem, instance);
        return selected == Success ? launch_core(problem, launch, instance, output) : selected;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" std::size_t ck_tile_hcu_grouped_gemm_device_args_size_v2()
{
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
    return ck_tile_w8a8_int8_nt_device_args_size_private();
#else
    return 0;
#endif
}

extern "C" int ck_tile_hcu_grouped_gemm_list_candidates_v2(
    uint32_t* instance_ids, std::size_t capacity, std::size_t* count)
{
    try
    {
        if(count == nullptr || (capacity > 0 && instance_ids == nullptr))
            return Invalid;
        std::size_t total = 0;
        auto emit_id      = [&](uint32_t id) {
            if(instance_ids != nullptr && total < capacity)
                instance_ids[total] = id;
            ++total;
        };
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT)
        for(auto key : ck_tile::int8_nt_instance_keys)
        {
            emit_id(ck_tile::int8_nt_public_id(key, false));
            emit_id(ck_tile::int8_nt_public_id(key, true));
        }
#endif
        *count = total;
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_probe_instance_v2(
    const Problem* problem,
    uint32_t req_id,
    ck_tile_hcu_grouped_gemm_candidate_probe_v2* probe)
{
    try
    {
        const int status = validate(probe, V2Abi);
        if(status != Success)
            return status;
        if(problem == nullptr)
            return Invalid;
        const uint32_t out_size = probe->struct_size;
        *probe                  = {};
        probe->struct_size      = out_size;
        probe->abi_version      = V2Abi;
        probe->instance_id      = req_id;
        probe->support_status   = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1;

        Candidate candidate{};
        candidate.struct_size = sizeof(candidate);
        candidate.abi_version = V2Abi;
        const int metadata = ck_tile_hcu_grouped_gemm_query_instance_v2(req_id, &candidate);
        if(metadata == Success)
        {
            probe->architecture_mask = candidate.architecture_mask;
            probe->a_data_type_mask   = candidate.a_data_type_mask;
            probe->b_data_type_mask   = candidate.b_data_type_mask;
            probe->c_data_type_mask   = candidate.c_data_type_mask;
            probe->layout_mask        = candidate.layout_mask;
            probe->quant_mode_mask    = candidate.quant_mode_mask;
            probe->contract_flags     = candidate.contract_flags;
            probe->workspace_bytes    = candidate.workspace_bytes;
            std::copy_n(candidate.canonical_name,
                        sizeof(probe->canonical_name),
                        probe->canonical_name);
        }
        else if(metadata != Unsupported && metadata != UnsupportedArch)
            return metadata;

        Instance instance{};
        const int supported = probe_core(problem, req_id, instance);
        if(supported == Success)
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
        else if(supported == UnsupportedArch)
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_ARCH_V1;
        else if(supported == Invalid)
            probe->support_status = CK_TILE_HCU_GROUPED_GEMM_SUPPORT_INVALID_ARGUMENT_V1;
        else if(supported != Unsupported)
            return supported;
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_run_instance_v2(const Problem* problem,
                                                        uint32_t instance_id,
                                                        const Launch* launch,
                                                        Selection* output)
{
    try
    {
        const int status = validate_launch(launch);
        if(status != Success)
            return status;
        Instance instance{};
        const int probed = probe_core(problem, instance_id, instance);
        return probed == Success ? launch_core(problem, launch, instance, output) : probed;
    }
    catch(...)
    {
        return InternalError;
    }
}
