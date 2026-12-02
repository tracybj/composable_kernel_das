// SPDX-License-Identifier: MIT

#include "include/grouped_gemm_int8_nt_device_args.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>

#include "instances/grouped_int8_nt_selector.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_selector.hpp"

extern "C" std::size_t ck_tile_int8_nt_device_args_size_private();
extern "C" int ck_tile_int8_scaled_launch_private(
    unsigned, unsigned, const void*, const void*, int, int, int, hipStream_t);

namespace {

using Problem       = ck_tile_hcu_grouped_gemm_problem_v2;
using Launch        = ck_tile_hcu_grouped_gemm_launch_v2;
using Candidate     = ck_tile_hcu_grouped_gemm_candidate_info_v2;
using Int8Problem   = ck_tile_hcu_grouped_gemm_int8_problem_v2;
using Int8Launch    = ck_tile_hcu_grouped_gemm_int8_launch_v2;
using Int8Candidate = ck_tile_hcu_grouped_gemm_int8_candidate_info_v2;
using Selection     = ck_tile_hcu_grouped_gemm_selection_v1;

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

struct Instance
{
    uint32_t id;
    int32_t legacy_output_type;
    int32_t ext_c_data_type;
    unsigned key;
    const char* name;
};

// The ranges are disjoint from v1 and encode output type, then the compiled
// raw specialization or scaled route. K-parallel has two row specializations.
constexpr uint32_t Base = 0x01000000;
constexpr uint32_t Fp16 = 0x00100000;
constexpr const char* instance_name(unsigned key)
{
    using namespace ck_tile;
    switch(key & ~int8_instance_ids::TwoRowsBit)
    {
#define CK_INT8_ROUTE(id, abi, kind, ...) \
    case int8_instance_ids::from_route(int8_routes::id): return #id;
#include "instances/grouped_int8_nt_routes.inc"
#undef CK_INT8_ROUTE
#define CK_INT8_LEGACY_TILE(name, ...) \
    case static_cast<unsigned>(GroupedGemmInstanceId::name): return #name;
#define CK_INT8_LEGACY_WASP(name, ...) CK_INT8_LEGACY_TILE(name)
#define CK_INT8_LEGACY_DIRECT(name) CK_INT8_LEGACY_TILE(name)
#define CK_INT8_LEGACY_DIRECT_EPI(name, ...) CK_INT8_LEGACY_TILE(name)
#include "instances/grouped_int8_nt_legacy_instances.inc"
#undef CK_INT8_LEGACY_DIRECT_EPI
#undef CK_INT8_LEGACY_DIRECT
#undef CK_INT8_LEGACY_WASP
#undef CK_INT8_LEGACY_TILE
    default: return nullptr;
    }
}

Instance find_instance(uint32_t id)
{
    using namespace ck_tile::int8_instance_ids;
    constexpr uint32_t ValidBits = Base | Fp16 | Mask;
    if((id & Base) == 0 || (id & ~ValidBits) != 0)
        return {};
    const auto key = id & Mask;
    if((key & TwoRowsBit) && route_for(key) != ck_tile::int8_routes::KParallelDecode)
        return {};
    const char* name = instance_name(key);
    if(name == nullptr)
        return {};
    const bool is_fp16 = (id & Fp16) != 0;
    return {id,
            is_fp16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1
                    : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1,
            is_fp16 ? CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2
                    : CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2,
            key,
            name};
}

void copy_instance_name(char* out, const Instance& instance)
{
    const bool bf16  = instance.legacy_output_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
    const char* rows = "";
    if(ck_tile::int8_instance_ids::route_for(instance.key) == ck_tile::int8_routes::KParallelDecode)
        rows = (instance.key & ck_tile::int8_instance_ids::TwoRowsBit) ? "_m2" : "_m1";
    std::snprintf(out,
                  CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY,
                  "gfx936_int8_nt_%s_%s%s",
                  bf16 ? "bf16" : "fp16",
                  instance.name,
                  rows);
}

int map_legacy_output_type(int32_t legacy_output_type)
{
    if(legacy_output_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1)
        return CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2;
    if(legacy_output_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1)
        return CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2;
    return CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INVALID_V2;
}

int translate_legacy_problem(const Int8Problem* src, Problem& dst)
{
    const int status = validate(src, V2Abi);
    if(status != Success)
        return status;
    constexpr unsigned LegacyDense  = CK_TILE_HCU_GROUPED_GEMM_INT8_DENSE_CHANNEL_SCALE_V2;
    constexpr unsigned LegacyPacked = CK_TILE_HCU_GROUPED_GEMM_INT8_PACKED_B_AVAILABLE_V2;
    if(src->int8_flags & ~(LegacyDense | LegacyPacked))
        return Invalid;
    const int32_t mapped_c = map_legacy_output_type(src->output_type);
    if(mapped_c == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INVALID_V2)
        return Unsupported;

    dst               = {};
    dst.struct_size   = sizeof(dst);
    dst.abi_version   = V2Abi;
    dst.a_data_type   = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2;
    dst.b_data_type   = CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_INT8_V2;
    dst.c_data_type   = mapped_c;
    dst.layout        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    dst.quant_mode    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    dst.group_size    = 0;
    dst.group_count   = src->group_count;
    dst.k_batch       = 1;
    dst.problem_flags = src->problem_flags;
    dst.quant_flags   = src->int8_flags | CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    dst.m             = src->m;
    dst.n             = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, src->n};
    dst.k             = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1, 0, src->k};
    dst.max_m         = src->max_m;
    dst.max_stride_a  = src->max_stride_a;
    dst.max_stride_b  = src->max_stride_b;
    dst.max_stride_c  = src->max_stride_c;
    return Success;
}

int select_core(const Problem* p, Instance& instance)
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
       p->quant_mode == CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_INVALID_V2 ||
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

    // Reject host-known unsupported modes, layouts, dtypes, and flags before launch.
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
    if(!ck_tile::is_valid_grouped_gemm_int8_nt_problem(summary))
        return Unsupported;

    const auto m       = p->max_m;
    const bool is_fp16 = p->c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_FP16_V2;
    const bool native  = uniform && (m % 256 == 0 || m == 128 || m == 64 || m == 32) &&
                        n % 256 == 0 && k % 128 == 0 && k < 16384 &&
                        int64_t(256) * p->max_stride_a <= MaxSpan;
    ck_tile::Int8CachedPlanRouteDomain domain{};
    domain.native_wasp          = native;
    domain.uniform_nonempty     = uniform;
    domain.raw_transposed       = p->max_stride_a < 16384;
    domain.dense_scalar_a       = dense;
    domain.dense_channel_scales = dense;
    domain.fp16_output          = is_fp16;
    const auto selection =
        ck_tile::int8_cached_select_plan(summary, m, ck_tile::get_num_cu(), domain);
    const auto key = selection.route == ck_tile::int8_routes::LegacyRaw
                         ? static_cast<unsigned>(selection.legacy_instance)
                         : ck_tile::int8_instance_ids::from_route(selection.route, m);
    const auto id = Base | (is_fp16 ? Fp16 : 0) | key;
    instance      = find_instance(id);
    return instance.id == 0 ? Unsupported : Success;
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
    out->reason             = CK_TILE_HCU_GROUPED_GEMM_SELECTION_INT8_NT_V1;
    copy_instance_name(out->instance_name, instance);
    return Success;
}

int launch_core(const Problem* problem,
                const void* device_args,
                const void* device_scales,
                const void* device_quant_args,
                const void* workspace,
                uint64_t workspace_bytes,
                uint32_t num_cu,
                uint32_t expected_instance_id,
                void* stream,
                Selection* output)
{
    if(device_args == nullptr || device_scales == nullptr)
        return Invalid;
    if(device_quant_args != nullptr || num_cu != 0)
        return Unsupported;

    Instance instance{};
    int status = select_core(problem, instance);
    if(status != Success)
        return status;
    if(expected_instance_id != 0 && expected_instance_id != instance.id)
        return Mismatch;

    const uint64_t needed_workspace = required_workspace_bytes(instance);
    if(workspace_bytes < needed_workspace || (needed_workspace > 0 && workspace == nullptr))
        return Invalid;

    if(output != nullptr)
    {
        status = write_selection(instance, output);
        if(status != Success)
            return status;
    }

    const auto output_type = instance.legacy_output_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1
                                 ? ck_tile::int8_output_types::Bf16
                                 : ck_tile::int8_output_types::Fp16;
    const auto n = static_cast<int32_t>(problem->n.extent);
    const auto k = static_cast<int32_t>(problem->k.extent);
    status       = ck_tile_int8_scaled_launch_private(output_type,
                                                instance.key,
                                                device_args,
                                                device_scales,
                                                problem->group_count,
                                                problem->max_m,
                                                n,
                                                static_cast<hipStream_t>(stream));
    status       = status == 0 ? Success : InternalError;
    if(dispatch_trace_enabled() || status != Success)
    {
        char instance_name[CK_TILE_HCU_GROUPED_GEMM_INSTANCE_NAME_CAPACITY];
        copy_instance_name(instance_name, instance);
        std::fprintf(stderr,
                     "CK_INT8_NT_GROUPED_GEMM_DISPATCH status=%d instance_id=%u "
                     "instance_name=%s c_data_type=%d group_count=%d max_m=%d n=%d k=%d "
                     "quant_flags=%u\n",
                     status,
                     instance.id,
                     instance_name,
                     problem->c_data_type,
                     problem->group_count,
                     problem->max_m,
                     n,
                     k,
                     problem->quant_flags);
    }
    return status;
}

} // namespace

// ---------------------------------------------------------------------------
// Generalized v2 public C ABI entry points
// ---------------------------------------------------------------------------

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
        out->c_data_type_mask   =
            instance.ext_c_data_type == CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_BF16_V2
                ? CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_BF16_V2
                : CK_TILE_HCU_GROUPED_GEMM_EXT_DATA_TYPE_MASK_FP16_V2;
        out->layout_mask        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1;
        out->quant_mode_mask    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_MASK_CHANNELWISE_ROW_COL_V2;
        out->contract_flags     = 0u;
        out->workspace_bytes    = required_workspace_bytes(instance);
        copy_instance_name(out->canonical_name, instance);
        return Success;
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
        const int status = validate(launch, V2Abi);
        if(status != Success)
            return status;
        return launch_core(problem,
                           launch->device_args,
                           launch->device_scales,
                           launch->device_quant_args,
                           launch->workspace,
                           launch->workspace_bytes,
                           launch->num_cu,
                           launch->expected_instance_id,
                           launch->stream,
                           output);
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" std::size_t ck_tile_hcu_grouped_gemm_device_args_size_v2()
{
    return ck_tile_int8_nt_device_args_size_private();
}

// ---------------------------------------------------------------------------
// Historical INT8-NT-specific v2 entry points (compatibility wrappers)
// ---------------------------------------------------------------------------

extern "C" int ck_tile_hcu_grouped_gemm_select_int8_nt_device_args_v2(const Int8Problem* problem,
                                                                      Selection* output)
{
    try
    {
        Problem general_problem{};
        int status = translate_legacy_problem(problem, general_problem);
        if(status != Success)
            return status;
        Instance instance{};
        status = select_core(&general_problem, instance);
        return status == Success ? write_selection(instance, output) : status;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_query_int8_nt_instance_v2(uint32_t id, Int8Candidate* out)
{
    try
    {
        const int status = validate(out, V2Abi);
        if(status != Success)
            return status;
        const auto instance = find_instance(id);
        if(instance.id == 0)
            return Unsupported;
        const uint32_t out_size = out->struct_size;
        *out                    = {};
        out->struct_size        = out_size;
        out->abi_version        = V2Abi;
        out->instance_id        = id;
        out->architecture_mask  = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
        out->layout_mask        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NT_V1;
        out->output_type        = instance.legacy_output_type;
        out->contract_flags     = 0u;
        copy_instance_name(out->canonical_name, instance);
        return Success;
    }
    catch(...)
    {
        return InternalError;
    }
}

extern "C" int ck_tile_hcu_grouped_gemm_run_int8_nt_device_args_v2(const Int8Problem* problem,
                                                                   const Int8Launch* launch,
                                                                   Selection* output)
{
    try
    {
        int status = validate(launch, V2Abi);
        if(status != Success)
            return status;
        Problem general_problem{};
        status = translate_legacy_problem(problem, general_problem);
        if(status != Success)
            return status;
        return launch_core(&general_problem,
                           launch->device_args,
                           launch->device_scales,
                           nullptr,
                           nullptr,
                           0,
                           launch->num_cu,
                           launch->expected_instance_id,
                           launch->stream,
                           output);
    }
    catch(...)
    {
        return InternalError;
    }
}

// Retain the ABI symbol for callers built against the former pack API.
extern "C" int ck_tile_hcu_grouped_gemm_pack_int8_nt_weights_v2(
    const ck_tile_hcu_grouped_gemm_int8_pack_arg_v2*, int32_t, int32_t, int32_t, void*)
{
    return Unsupported;
}

extern "C" std::size_t ck_tile_hcu_grouped_gemm_int8_nt_device_args_size_v2()
{
    return ck_tile_hcu_grouped_gemm_device_args_size_v2();
}
