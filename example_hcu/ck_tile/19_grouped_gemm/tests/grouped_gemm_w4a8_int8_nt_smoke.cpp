// SPDX-License-Identifier: MIT
#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "grouped_gemm_reference.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using Args = ck_tile::GemmTransKernelArg;
using Scales = ck_tile_hcu_grouped_gemm_int8_scale_v2;
constexpr auto Abi = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
constexpr auto Common = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
constexpr auto Ragged = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
constexpr auto MayBeEmpty = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_MAY_HAVE_EMPTY_GROUPS_V1;

void require(bool condition, const char* message)
{
    if(!condition)
        throw std::runtime_error(message);
}

template <typename T>
T abi_record()
{
    T value{};
    value.struct_size = sizeof(T);
    value.abi_version = Abi;
    return value;
}

template <typename C>
C reference_convert(float value)
{
    if constexpr(std::is_same_v<C, ck_tile::half_t>)
        return ck_tile::bit_cast<C>(grouped_gemm_float_to_half_bits(value));
    else
        return ck_tile::type_convert<C>(value);
}

struct TestGroup
{
    ck_tile::DeviceMem a, b, c, a_scale, b_scale;
};

template <typename C>
void run_case(int n, int k, const std::vector<int>& lengths, bool padded, bool extremes)
{
    constexpr bool Fp16 = std::is_same_v<C, ck_tile::half_t>;
    constexpr auto Output = Fp16 ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2
                                 : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
    const int packed_k = (k + 1) / 2;
    const int stride_a = k + (padded ? 3 : 0);
    const int stride_b = packed_k + (padded ? 5 : 0);
    const int stride_c = n + (padded ? 7 : 0);
    const auto sentinel = ck_tile::type_convert<C>(-123.0f);
    const int max_m = *std::max_element(lengths.begin(), lengths.end());

    std::vector<TestGroup> buffers(lengths.size());
    std::vector<Args> args;
    std::vector<Scales> scales;
    std::vector<std::vector<C>> expected;
    for(std::size_t g = 0; g < lengths.size(); ++g)
    {
        const int m = lengths[g];
        const int group_index = static_cast<int>(g);
        auto& [da, db, dc, dsa, dsb] = buffers[g];
        if(m == 0)
        {
            args.emplace_back(ck_tile::UniversalGemmKernelArgs<>{{nullptr}, {nullptr}, {}, nullptr,
                                  m, n, k, {stride_a}, {stride_b}, {}, stride_c, 1});
            scales.push_back({});
            expected.emplace_back();
            continue;
        }

        std::vector<int8_t> a(m * stride_a);
        std::vector<uint8_t> packed(n * stride_b, 0xff);
        std::vector<int8_t> w(n * k);
        std::vector<float> sa(m), sb(n);
        for(int row = 0; row < m; ++row)
        {
            sa[row] = extremes ? 1.0f / 128 : (2 + row % 7) / 127.0f;
            for(int i = 0; i < k; ++i)
                a[row * stride_a + i] = extremes ? std::numeric_limits<int8_t>::min() :
                    static_cast<int8_t>((i * 23 + row * 37 + group_index * 31) % 256 - 128);
        }

        for(int col = 0; col < n; ++col)
        {
            sb[col] = extremes ? 1.0f / 128 : (3 + col % 11) / 253.0f;
            for(int i = 0; i < k; ++i)
            {
                const int q = extremes ? -8 : (i * 5 + i / 16 + col * 3 + group_index) % 16 - 8;
                w[col * k + i] = static_cast<int8_t>(q);
                const auto nibble = static_cast<uint8_t>(q) & 0x0f;
                auto& byte = packed[col * stride_b + i / 2];
                if(i % 2 == 0)
                    byte = static_cast<uint8_t>((byte & 0x0f) | (nibble << 4));
                else
                    byte = static_cast<uint8_t>((byte & 0xf0) | nibble);
            }
        }

        const int a_scale_stride = g == 2 ? 0 : 1;
        const bool unit_b_scale = g == 3;
        auto& ref = expected.emplace_back(m * stride_c, sentinel);
        for(int row = 0; row < m; ++row)
            for(int col = 0; col < n; ++col)
            {
                int32_t sum = 0;
                for(int i = 0; i < k; ++i)
                    sum += int(a[row * stride_a + i]) * int(w[col * k + i]);
                ref[row * stride_c + col] = reference_convert<C>(
                    (static_cast<float>(sum) * sa[row * a_scale_stride]) *
                    (unit_b_scale ? 1.0f : sb[col]));
            }

        std::vector<C> initial(ref.size(), sentinel);
        da.Realloc(a.size());
        da.ToDevice(a.data());
        db.Realloc(packed.size());
        db.ToDevice(packed.data());
        dc.Realloc(initial.size() * sizeof(C));
        dc.ToDevice(initial.data());
        dsa.Realloc(sa.size() * sizeof(float));
        dsa.ToDevice(sa.data());
        dsb.Realloc(sb.size() * sizeof(float));
        dsb.ToDevice(sb.data());
        scales.push_back({static_cast<const float*>(dsa.GetDeviceBuffer()),
                          unit_b_scale ? nullptr : static_cast<const float*>(dsb.GetDeviceBuffer()),
                          a_scale_stride, 1});
        args.emplace_back(ck_tile::UniversalGemmKernelArgs<>{{da.GetDeviceBuffer()},
                              {db.GetDeviceBuffer()}, {}, dc.GetDeviceBuffer(),
                              m, n, k, {stride_a}, {stride_b}, {}, stride_c, 1});
    }

    ck_tile::DeviceMem dargs(sizeof(Args) * args.size());
    ck_tile::DeviceMem dscales(sizeof(Scales) * scales.size());
    dargs.ToDevice(args.data());
    dscales.ToDevice(scales.data());

    auto problem = abi_record<ck_tile_hcu_grouped_gemm_problem_v2>();
    problem.a_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.b_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT4_V2;
    problem.c_data_type = Output;
    problem.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    problem.quant_mode = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    problem.group_count = static_cast<int>(lengths.size());
    problem.k_batch = 1;
    if(lengths.size() > 1)
    {
        problem.m = {CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1, 0, max_m + 4};
        problem.problem_flags = Ragged | MayBeEmpty;
    }
    else
        problem.m = {Common, 0, max_m};
    problem.n = {Common, 0, n};
    problem.k = {Common, 0, k};
    problem.max_m = max_m;
    problem.max_stride_a = stride_a;
    problem.max_stride_b = stride_b;
    problem.max_stride_c = stride_c;
    problem.quant_flags = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;

    const auto compat_id = Fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A8_NT_FP16_V2
                                : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A8_NT_BF16_V2;
    auto selection = abi_record<ck_tile_hcu_grouped_gemm_selection_v2>();
    require(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection) == 0 &&
            selection.instance_id != 0 && selection.instance_id != compat_id &&
            selection.reason == CK_TILE_HCU_GROUPED_GEMM_SELECTION_W4A8_INT8_NT_V2,
            "W4A8 selection failed");
    const uint32_t selected_id = selection.instance_id;

    auto info = abi_record<ck_tile_hcu_grouped_gemm_candidate_info_v2>();
    require(ck_tile_hcu_grouped_gemm_query_instance_v2(selected_id, &info) == 0 &&
            info.b_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT4_V2 &&
            (info.contract_flags & CK_TILE_HCU_GROUPED_GEMM_CONTRACT_INT4_NIBBLE_K_PACKED_V2),
            "W4A8 candidate metadata failed");
    auto compat_info = abi_record<ck_tile_hcu_grouped_gemm_candidate_info_v2>();
    require(ck_tile_hcu_grouped_gemm_query_instance_v2(compat_id, &compat_info) == 0 &&
            compat_info.b_data_type_mask == CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_MASK_INT4_V2,
            "W4A8 compat candidate metadata failed");

    auto probe = abi_record<ck_tile_hcu_grouped_gemm_candidate_probe_v2>();
    require(ck_tile_hcu_grouped_gemm_probe_instance_v2(&problem, selected_id, &probe) == 0 &&
            probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1,
            "W4A8 candidate probe failed");
    require(ck_tile_hcu_grouped_gemm_probe_instance_v2(&problem, compat_id, &probe) == 0 &&
            probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_SUPPORTED_V1,
            "W4A8 compat candidate probe failed");
    const auto other = Fp16 ? CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A8_NT_BF16_V2
                            : CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A8_NT_FP16_V2;
    require(ck_tile_hcu_grouped_gemm_probe_instance_v2(&problem, other, &probe) == 0 &&
            probe.support_status == CK_TILE_HCU_GROUPED_GEMM_SUPPORT_UNSUPPORTED_V1,
            "W4A8 accepted mismatched output instance");

    std::size_t workspace = 1;
    require(ck_tile_hcu_grouped_gemm_workspace_size_v2(&problem, &workspace) == 0 &&
            workspace == 0, "W4A8 workspace query failed");

    auto launch = abi_record<ck_tile_hcu_grouped_gemm_launch_v2>();
    launch.device_args = dargs.GetDeviceBuffer();
    launch.device_scales = dscales.GetDeviceBuffer();
    launch.expected_instance_id = selected_id;
    const auto status = padded
        ? ck_tile_hcu_grouped_gemm_run_instance_v2(&problem, selected_id, &launch, &selection)
        : ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, &selection);
    require(status == 0, "W4A8 launch failed");
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    for(std::size_t g = 0; g < expected.size(); ++g)
    {
        const auto& ref = expected[g];
        if(ref.empty())
            continue;
        std::vector<C> output(ref.size());
        buffers[g].c.FromDevice(output.data());
        for(std::size_t i = 0; i < output.size(); ++i)
            if(ck_tile::bit_cast<uint16_t>(output[i]) != ck_tile::bit_cast<uint16_t>(ref[i]))
            {
                std::fprintf(stderr, "group=%zu row=%zu col=%zu got=%g want=%g\n", g,
                             i / stride_c, i % stride_c, ck_tile::type_convert<float>(output[i]),
                             ck_tile::type_convert<float>(ref[i]));
                throw std::runtime_error("W4A8 differs from signed INT4 CPU reference");
            }
    }

    auto unsupported = problem;
    unsupported.layout = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    require(ck_tile_hcu_grouped_gemm_select_device_args_v2(&unsupported, &selection) ==
            CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1, "W4A8 accepted NN");
    unsupported = problem;
    unsupported.k.extent = 131072;
    require(ck_tile_hcu_grouped_gemm_select_device_args_v2(&unsupported, &selection) ==
            CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1, "W4A8 accepted overflowing K");

    unsupported = problem;
    unsupported.max_stride_b = packed_k - 1;
    require(ck_tile_hcu_grouped_gemm_select_device_args_v2(&unsupported, &selection) ==
            CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1,
            "W4A8 accepted too small a packed B stride");

    std::printf("PASS %s N=%d K=%d groups=%zu max_M=%d\n", Fp16 ? "FP16" : "BF16",
                n, k, lengths.size(), max_m);
}

template <typename C>
void run_cases()
{
    run_case<C>(1, 1, {1}, false, false);
    run_case<C>(67, 39, {3, 0, 19, 1}, true, false);
    run_case<C>(128, 4096, {32}, false, false);
    run_case<C>(131, 256, {65, 0, 17, 33}, false, false);
    run_case<C>(131, 256, {65, 0, 17, 33}, true, false);
    std::vector<int> direct_lengths(128, 0);
    direct_lengths[0] = 128;
    direct_lengths[1] = 65;
    direct_lengths.back() = 17;
    run_case<C>(256, 256, direct_lengths, false, false);
    run_case<C>(256, 256, direct_lengths, true, false);
    run_case<C>(17, 512, {1}, false, false);
    run_case<C>(33, 1232, {1, 0, 1}, true, false);
    run_case<C>(5, 3072, {1}, false, false);
    run_case<C>(13, 512, {2, 1, 0, 2}, false, false);
    run_case<C>(13, 1024, {2, 1, 0, 2}, true, false);
    run_case<C>(37, 1024, {4, 3, 2, 1, 0}, false, false);
    run_case<C>(37, 1232, {4, 3, 2, 1, 0}, true, false);
    run_case<C>(128, 256, {8, 3, 0, 8}, false, false);
    run_case<C>(256, 256, {32, 17, 0, 31}, false, false);
    run_case<C>(256, 256, {32, 17, 0, 31}, true, false);
    run_case<C>(67, 1536, {1, 0, 1}, true, false);
    run_case<C>(67, 2336, {1, 0, 1}, false, false);
    run_case<C>(64, 2688, {4, 2, 0, 3}, false, false);
    run_case<C>(64, 1536, {8, 4, 3, 0}, false, false);
    run_case<C>(64, 1536, {8, 4, 3, 0}, true, false);
    run_case<C>(64, 128, {4, 2, 0, 3}, false, false);
    run_case<C>(64, 640, {4, 2, 0, 3}, true, false);
    std::vector<int> masked_wasp_lengths(40, 0);
    masked_wasp_lengths.front() = 8;
    masked_wasp_lengths[1] = 3;
    masked_wasp_lengths.back() = 7;
    run_case<C>(160, 640, masked_wasp_lengths, false, false);
    run_case<C>(160, 1536, {32, 17, 0, 32}, false, false);
    run_case<C>(160, 4608, {16, 7, 0, 16}, false, false);
    run_case<C>(160, 4608, {32, 31, 0, 32}, false, false);
    run_case<C>(160, 4608, {32, 31, 0, 32}, true, false);
    run_case<C>(160, 640, {16, 7, 0, 16}, false, false);
    run_case<C>(160, 640, {16, 7, 0, 16}, true, false);
    run_case<C>(160, 640, {32, 17, 0, 32}, false, false);
    run_case<C>(160, 640, {64, 63, 0, 32}, false, false);
    run_case<C>(256, 128, {2048, 129, 0, 256}, false, false);
    run_case<C>(256, 128, {2048, 129, 0, 256}, true, false);
    run_case<C>(800, 128, {2048, 0, 255}, false, false);
    run_case<C>(132, 1232, {2, 5, 0, 17}, false, false);
    run_case<C>(1, 131071, {1}, false, true);
}

} // namespace

int main()
{
    try
    {
        int device = 0;
        hipDeviceProp_t properties{};
        char pci_bus[64]{};
        HIP_CHECK_ERROR(hipGetDevice(&device));
        HIP_CHECK_ERROR(hipGetDeviceProperties(&properties, device));
        HIP_CHECK_ERROR(hipDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), device));
        std::printf("device=%s arch=%s\n", pci_bus, properties.gcnArchName);
        run_cases<ck_tile::bf16_t>();
        run_cases<ck_tile::half_t>();
        std::size_t count = 0;
        require(ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &count) == 0,
                "Cannot count candidates");
        std::vector<uint32_t> ids(count);
        require(ck_tile_hcu_grouped_gemm_list_candidates_v2(ids.data(), ids.size(), &count) == 0,
                "Cannot list candidates");
        require(std::count(ids.begin(), ids.end(), CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A8_NT_BF16_V2) == 1 &&
                std::count(ids.begin(), ids.end(), CK_TILE_HCU_GROUPED_GEMM_INSTANCE_W4A8_NT_FP16_V2) == 1,
                "W4A8 candidates missing or duplicated");
        return 0;
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
