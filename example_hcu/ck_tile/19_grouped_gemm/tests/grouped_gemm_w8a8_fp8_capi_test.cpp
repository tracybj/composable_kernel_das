// SPDX-License-Identifier: MIT
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nt_instance_ids.hpp"
#include "ck_tile/host/device_prop.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
void require_capi(bool cond, const char* expr, int line)
{
    if(!cond)
    {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}
} // namespace
#define CHECK_CAPI(cond) require_capi((cond), #cond, __LINE__)

int main()
{
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_device_args_size_v2() > 0);

    std::size_t count = 0;
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &count) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
    CHECK_CAPI(count > 0);
    std::vector<uint32_t> ids(count);
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_list_candidates_v2(ids.data(), ids.size(), &count) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);

    // Check FP8 candidate metadata when FP8 providers are compiled in
    const uint32_t e4m3_nn_id =
        CK_TILE_HCU_GROUPED_GEMM_INSTANCE_FP8_E4M3_NN_BF16_BASE_V2 + 58u;
    const uint32_t e5m2_nt_id = ck_tile::w8a8_nt_public_id(
        ck_tile::Int8NtInstanceKey::NativeM256N256, ck_tile::W8a8NtDataType::fp8_e5m2, true);

    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_FP8_NN)
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_query_instance_v2(e4m3_nn_id, &info) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
    CHECK_CAPI(info.a_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP8_E4M3_V2);
    CHECK_CAPI(info.c_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2);
    CHECK_CAPI((info.architecture_mask & CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1) != 0);
#else
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_query_instance_v2(e4m3_nn_id, &info) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1);
#endif

#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_FP8_NT)
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_query_instance_v2(e5m2_nt_id, &info) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
    CHECK_CAPI(info.a_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP8_E5M2_V2);
    CHECK_CAPI(info.c_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP16_V2);
    CHECK_CAPI((info.architecture_mask & CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1) != 0);
#else
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_query_instance_v2(e5m2_nt_id, &info) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1);
#endif

    // Mixed A/B dtype should still be rejected as UNSUPPORTED
    ck_tile_hcu_grouped_gemm_problem_v2 prob{};
    prob.struct_size  = sizeof(prob);
    prob.abi_version  = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    prob.a_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP8_E4M3_V2;
    prob.b_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP8_E5M2_V2;
    prob.c_data_type  = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
    prob.layout       = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    prob.quant_mode   = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    prob.group_count  = 4;
    prob.k_batch      = 1;
    prob.quant_flags  = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2 |
                       CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    prob.m.kind       = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    prob.m.extent     = 256;
    prob.n.kind       = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    prob.n.extent     = 256;
    prob.k.kind       = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    prob.k.extent     = 256;
    prob.max_m        = 256;
    prob.max_stride_a = 256;
    prob.max_stride_b = 256;
    prob.max_stride_c = 256;

    ck_tile_hcu_grouped_gemm_selection_v2 sel{};
    sel.struct_size = sizeof(sel);
    sel.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    CHECK_CAPI(ck_tile_hcu_grouped_gemm_select_device_args_v2(&prob, &sel) ==
               CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1);

    // Matching FP8 E4M3 problem: check runtime arch contract cleanly even if host GPU is gfx936
    prob.b_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP8_E4M3_V2;
    int device_count = 0;
    if(hipGetDeviceCount(&device_count) == hipSuccess && device_count > 0)
    {
        const auto target = ck_tile::get_hcu_target_enum();
        const int rc      = ck_tile_hcu_grouped_gemm_select_device_args_v2(&prob, &sel);
        if(target == ck_tile::hcu_target_enum::gfx938 ||
           target == ck_tile::hcu_target_enum::gfx946)
        {
#if defined(CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_FP8_NT)
            CHECK_CAPI(rc == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
            CHECK_CAPI(sel.reason == CK_TILE_HCU_GROUPED_GEMM_SELECTION_W8A8_FP8_NT_V2);

            // A fixed E4M3-only ID must be usable exactly on the target
            // device and must reject incompatible calls via the public API.
            const auto mixed_id = ck_tile::w8a8_nt_public_id(
                ck_tile::Int8NtInstanceKey::Fp8MixedM128N256K256W8,
                ck_tile::W8a8NtDataType::fp8_e4m3,
                false);
            CHECK_CAPI(mixed_id != 0);
            CHECK_CAPI(ck_tile_hcu_grouped_gemm_query_instance_v2(mixed_id, &info) ==
                       CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
            CHECK_CAPI(info.architecture_mask ==
                       CK_TILE_HCU_GROUPED_GEMM_ARCHITECTURE_MASK_GFX938_V1);
            CHECK_CAPI(info.a_data_type_mask ==
                       CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_FP8_E4M3_V2);
            CHECK_CAPI(info.c_data_type_mask ==
                       CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_BF16_V2);
            auto supported = [&](const ck_tile_hcu_grouped_gemm_problem_v2& p) {
                ck_tile_hcu_grouped_gemm_candidate_probe_v2 probe{};
                probe.struct_size = sizeof(probe);
                probe.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
                CHECK_CAPI(ck_tile_hcu_grouped_gemm_probe_instance_v2(&p, mixed_id, &probe) ==
                           CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
                return probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1;
            };
            prob.quant_flags = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
            prob.group_count = 16;
            prob.max_m = prob.m.extent = 128;
            prob.max_stride_a = prob.max_stride_b = prob.k.extent = 2048;
            prob.max_stride_c = prob.n.extent = 4096;
            const bool applicable =
                target == ck_tile::hcu_target_enum::gfx938 && ck_tile::get_num_cu() == 64;
            CHECK_CAPI(supported(prob) == applicable);
            CHECK_CAPI(ck_tile_hcu_grouped_gemm_select_device_args_v2(&prob, &sel) ==
                       CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1);
            CHECK_CAPI((sel.instance_id == mixed_id) == applicable);
            auto bad = prob;
            bad.max_stride_c += 16;
            CHECK_CAPI(!supported(bad));
            bad = prob;
            bad.k_batch = 2;
            CHECK_CAPI(!supported(bad));
            bad = prob;
            bad.quant_flags |= CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2;
            CHECK_CAPI(!supported(bad));
            bad = prob;
            bad.max_stride_a = bad.max_stride_b = bad.k.extent = 2176;
            CHECK_CAPI(!supported(bad));
            bad = prob;
            bad.c_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;
            CHECK_CAPI(!supported(bad));
            bad = prob;
            bad.a_data_type = bad.b_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP8_E5M2_V2;
            CHECK_CAPI(!supported(bad));
#else
            CHECK_CAPI(rc == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1);
#endif
        }
        else
        {
            CHECK_CAPI(rc == CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_ARCH_V1);
        }
    }

    std::cout << "W8A8_FP8_CAPI_TEST_PASS\n";
    return 0;
}
