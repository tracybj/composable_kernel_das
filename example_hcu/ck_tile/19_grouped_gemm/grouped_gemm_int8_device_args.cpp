// SPDX-License-Identifier: MIT
// Compatible INT8 row/column scale extension of the grouped-GEMM C ABI.
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_selector.hpp"
#include "ck_tile/host/device_prop.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_resolve_variant(int, int, int, int);
extern "C" int ck_tile_hcu_grouped_gemm_int8_nn_run_device_args(
    int, int, const void*, const ck_tile_hcu_grouped_gemm_scales_v2*, int, int, int, int, void*);
#endif

namespace {
constexpr int Invalid     = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1;
constexpr int Unsupported = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1;
constexpr int Internal    = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INTERNAL_ERROR_V1;

template <class T>
int header(const T* p, unsigned version)
{
    if(!p)
        return Invalid;
    if(p->abi_version != version)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_VERSION_V1;
    if(p->struct_size < sizeof(T))
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_BAD_STRUCT_SIZE_V1;
    return 0;
}
bool zero(const uint64_t* p, unsigned n)
{
    for(unsigned i = 0; i < n; ++i)
        if(p[i])
            return false;
    return true;
}
int problem_variant(const ck_tile_hcu_grouped_gemm_problem_v2* p, int& variant)
{
    int rc = header(p, 2);
    if(rc)
        return rc;
    rc = header(&p->problem, 1);
    if(rc)
        return rc;
    const auto& q = p->problem;
    if(p->reserved0 || q.reserved0 || !zero(p->reserved, 4) || !zero(q.reserved, 4) ||
       q.m.reserved || q.n.reserved || q.k.reserved)
        return Invalid;
    if(q.group_count < 1 || q.group_count > 1024 || q.m.extent < 1 || q.n.extent < 1 ||
       q.k.extent < 1)
        return Invalid;
    if(q.data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2 ||
       q.layout != CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1 || q.problem_flags ||
       q.policy_disable_flags || q.m.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       q.n.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       q.k.kind != CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1 ||
       (p->output_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1 &&
        p->output_data_type != CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1) ||
       p->scale_mode != CK_TILE_HCU_GROUPED_GEMM_SCALE_ROWCOL_V2 ||
       p->argument_flags != CK_TILE_HCU_GROUPED_GEMM_ARGS_REQUIRED_INT8_V2 ||
       q.m.extent > 16 * 65535 || q.n.extent > std::numeric_limits<int>::max() ||
       q.k.extent > std::numeric_limits<int>::max() || q.n.extent % 4 || q.k.extent % 4 ||
       q.m.extent * q.k.extent > std::numeric_limits<int>::max() ||
       q.n.extent * q.k.extent > std::numeric_limits<int>::max() ||
       q.m.extent * q.n.extent > std::numeric_limits<int>::max())
        return Unsupported;
    static const auto target = ck_tile::get_hcu_target_enum();
    if(target != ck_tile::hcu_target_enum::gfx936)
        return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1;
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
    variant = ck_tile_hcu_grouped_gemm_int8_nn_resolve_variant(q.group_count,
                                                               static_cast<int>(q.m.extent),
                                                               static_cast<int>(q.n.extent),
                                                               static_cast<int>(q.k.extent));
    return ck_tile::find_int8_nn_instance(static_cast<uint32_t>(variant)) ? 0 : Unsupported;
#else
    (void)variant;
    return Unsupported;
#endif
}
unsigned instance_id(const ck_tile_hcu_grouped_gemm_problem_v2& p, int variant)
{
    return (p.output_data_type == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1
                ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2
                : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2) +
           variant;
}
void name(char* dst, unsigned capacity, unsigned id)
{
    const bool fp16     = id >= CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
    const unsigned base = fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2
                               : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2;
    std::snprintf(dst,
                  capacity,
                  "ck.gg.gfx936.int8.NN.rowcol.%s.variant_%u",
                  fp16 ? "fp16" : "bf16",
                  id - base);
}
void write_selection(ck_tile_hcu_grouped_gemm_selection_v2& s, unsigned id)
{
    s             = {};
    s.struct_size = sizeof(s);
    s.abi_version = 2;
    s.instance_id = id;
    s.reason      = CK_TILE_HCU_GROUPED_GEMM_SELECTION_INT8_NN_V2;
    name(s.instance_name, sizeof(s.instance_name), id);
}
} // namespace

extern "C" int
ck_tile_hcu_grouped_gemm_select_device_args_v2(const ck_tile_hcu_grouped_gemm_problem_v2* p,
                                               ck_tile_hcu_grouped_gemm_selection_v2* s)
{
    try
    {
        int rc = header(s, 2);
        if(rc)
            return rc;
        int variant;
        rc = problem_variant(p, variant);
        if(rc)
            return rc;
        write_selection(*s, instance_id(*p, variant));
        return 0;
    }
    catch(...)
    {
        return Internal;
    }
}

extern "C" int
ck_tile_hcu_grouped_gemm_query_instance_v2(uint32_t id,
                                           ck_tile_hcu_grouped_gemm_candidate_info_v2* c)
{
    int rc = header(c, 2);
    if(rc)
        return rc;
    const bool fp16     = id >= CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2;
    const unsigned base = fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2
                               : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2;
    if(id < base || !ck_tile::find_int8_nn_instance(id - base))
        return Unsupported;
#if !defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
    return Unsupported;
#endif
    *c                   = {};
    c->struct_size       = sizeof(*c);
    c->abi_version       = 2;
    c->instance_id       = id;
    c->family            = CK_TILE_HCU_GROUPED_GEMM_CANDIDATE_FAMILY_INT8_NN_V2;
    c->architecture_mask = CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX936_V1;
    c->data_type_mask    = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT8_V2;
    c->layout_mask       = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_MASK_NN_V1;
    c->contract_flags    = CK_TILE_HCU_GROUPED_GEMM_CONTRACT_ROWCOL_SCALE_V2 |
                        CK_TILE_HCU_GROUPED_GEMM_CONTRACT_INT8_ALIGNED_V2 |
                        (fp16 ? CK_TILE_HCU_GROUPED_GEMM_CONTRACT_OUTPUT_FP16_V2
                              : CK_TILE_HCU_GROUPED_GEMM_CONTRACT_OUTPUT_BF16_V2);
    name(c->canonical_name, sizeof(c->canonical_name), id);
    return 0;
}

extern "C" int
ck_tile_hcu_grouped_gemm_run_device_args_v2(const ck_tile_hcu_grouped_gemm_problem_v2* p,
                                            const ck_tile_hcu_grouped_gemm_launch_v2* l,
                                            ck_tile_hcu_grouped_gemm_selection_v2* s)
{
    try
    {
        int rc = header(l, 2);
        if(rc)
            return rc;
        rc = header(&l->launch, 1);
        if(rc)
            return rc;
        if(s)
        {
            rc = header(s, 2);
            if(rc)
                return rc;
        }
        if(!zero(l->reserved, 4) || !zero(l->launch.reserved, 4) ||
           !l->launch.device_args || !l->device_scales ||
           reinterpret_cast<uintptr_t>(l->launch.device_args) % 8 ||
           reinterpret_cast<uintptr_t>(l->device_scales) %
               alignof(ck_tile_hcu_grouped_gemm_scales_v2))
            return Invalid;
        int variant;
        rc = problem_variant(p, variant);
        if(rc)
            return rc;
        const unsigned id = instance_id(*p, variant);
        if(l->launch.expected_instance_id && l->launch.expected_instance_id != id)
            return CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1;
        if(s)
            write_selection(*s, id);
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN)
        const auto& q = p->problem;
        return ck_tile_hcu_grouped_gemm_int8_nn_run_device_args(p->output_data_type,
                                                                variant,
                                                                l->launch.device_args,
                                                                l->device_scales,
                                                                q.group_count,
                                                                static_cast<int>(q.m.extent),
                                                                static_cast<int>(q.n.extent),
                                                                static_cast<int>(q.k.extent),
                                                                l->launch.stream);
#else
        return Unsupported;
#endif
    }
    catch(...)
    {
        return Internal;
    }
}
