// SPDX-License-Identifier: MIT
// INT8 row/token + column/channel scale coverage in the unified public-ABI driver.
#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/int8_nn_instances.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/host.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void hip_check(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}
void api_check(int status)
{
    if(status)
        throw std::runtime_error("CK public ABI status=" + std::to_string(status));
}
struct Stream
{
    hipStream_t value{};
    Stream() { hip_check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking)); }
    ~Stream()
    {
        if(value)
            (void)hipStreamDestroy(value);
    }
};
struct Event
{
    hipEvent_t value{};
    Event() { hip_check(hipEventCreate(&value)); }
    ~Event()
    {
        if(value)
            (void)hipEventDestroy(value);
    }
};
size_t rounded(size_t n, size_t a) { return (n + a - 1) / a * a; }

// One thread builds the two public v2 argument records for each uniform NN group.
__global__ void build_int8_device_args(ck_tile::GemmTransKernelArg* args,
                                     ck_tile_hcu_grouped_gemm_scales_v2* scales,
                                     const signed char* a,
                                     const signed char* b,
                                     uint16_t* c,
                                     const float* scale_a,
                                     const float* scale_b,
                                     size_t a_stride,
                                     size_t b_stride,
                                     size_t c_stride,
                                     size_t sa_stride,
                                     size_t sb_stride,
                                     int groups,
                                     int m,
                                     int n,
                                     int k)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(group >= static_cast<size_t>(groups))
        return;

    const ck_tile::UniversalGemmKernelArgs<1, 1, 0> karg{
        {a + group * a_stride}, {b + group * b_stride}, {}, c + group * c_stride,
        m, n, k, {k}, {n}, {}, n, 1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
    scales[group] = {scale_a + group * sa_stride, scale_b + group * sb_stride};
}

// Independent IEEE FP16 RNE reference. The toolchain's host float_to_fp16_hip
// helper truncates finite mantissas; the GPU v_cvt_f16_f32 instruction rounds.
uint16_t reference_fp16_rne(float value)
{
    const uint32_t bits     = ck_tile::bit_cast<uint32_t>(value);
    const uint16_t sign     = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const unsigned exponent = (bits >> 23) & 0xffu;
    const unsigned mantissa = bits & 0x7fffffu;
    if(exponent == 0xffu)
        return sign | 0x7c00u | (mantissa ? 0x200u | (mantissa >> 13) : 0u);
    const int e = static_cast<int>(exponent) - 127 + 15;
    if(e >= 31)
        return sign | 0x7c00u;
    if(e <= 0)
    {
        if(e < -10)
            return sign;
        const unsigned significand = mantissa | 0x800000u;
        const unsigned shift       = 14 - e;
        unsigned rounded           = significand >> shift;
        const unsigned discarded   = significand & ((1u << shift) - 1u);
        const unsigned halfway     = 1u << (shift - 1u);
        rounded += discarded > halfway || (discarded == halfway && (rounded & 1u));
        return sign | static_cast<uint16_t>(rounded);
    }
    const unsigned rounded = (mantissa + 0xfffu + ((mantissa >> 13) & 1u)) >> 13;
    return sign | static_cast<uint16_t>((static_cast<unsigned>(e) << 10) + rounded);
}

template <class Output>
int run_int8(const std::map<std::string, std::string>& options)
{
    auto text = [&](const std::string& k, const std::string& d) {
        auto i = options.find(k);
        return i == options.end() ? d : i->second;
    };
    auto integer = [&](const std::string& k, int d) {
        return std::stoi(text(k, std::to_string(d)));
    };
    const int g = integer("groups", 4), m = integer("m", 32), n = integer("n", 1024),
              k      = integer("k", 2048);
    const int warmup = integer("warmup", 10), samples = integer("samples", 30);
    const bool validate = integer("validate", 1) != 0, timing = integer("time", 1) != 0;
    const int include_args_build = integer("include-args-build", 1);
    const int repeats             = integer("correctness-repeats", 3),
              validation_elements = integer("validation-elements", 4096);
    if(g < 1 || m < 1 || n < 1 || k < 1 || warmup < 0 || samples < 1 || repeats < 1 ||
       validation_elements < 0)
        throw std::runtime_error("invalid dimensions or sampling options");
    if(text("layout", "NN") != "NN" || text("scale", "rowcol") != "rowcol" ||
       text("backend", "ck") != "ck" ||
       !text("group-lengths", "").empty() || integer("allow-empty-groups", 0) != 0 ||
       integer("variable-capacity", 0) != 0)
        throw std::runtime_error("INT8 v2 currently requires uniform NN, rowcol scale and backend=ck");
    if(include_args_build != 0 && include_args_build != 1)
        throw std::runtime_error("--include-args-build expects 0 or 1");

    ck_tile_hcu_grouped_gemm_problem_v2 problem{};
    problem.struct_size      = sizeof(problem);
    problem.abi_version      = 2;
    auto& q                  = problem.problem;
    q.struct_size            = sizeof(q);
    q.abi_version            = 1;
    q.data_type              = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    q.layout                 = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    q.group_count            = g;
    q.m.extent               = m;
    q.n.extent               = n;
    q.k.extent               = k;
    problem.output_data_type = std::is_same_v<Output, ck_tile::bf16_t>
                                   ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1
                                   : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V1;
    problem.scale_mode       = CK_TILE_HCU_GROUPED_GEMM_SCALE_ROWCOL_V2;
    problem.argument_flags   = CK_TILE_HCU_GROUPED_GEMM_ARGS_REQUIRED_INT8_V2;
    ck_tile_hcu_grouped_gemm_selection_v2 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = 2;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection));
    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = 2;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(selection.instance_id, &info));
    std::cout << "CONFIG dtype=int8 layout=NN groups=" << g << " m=" << m << " n=" << n
              << " k=" << k << " output_dtype=" << text("output-dtype", "bf16")
              << " scale=rowcol include_args_build=" << include_args_build
              << " stream=caller_nondefault" << std::endl;
    std::cout << "SELECT instance_id=" << selection.instance_id
              << " instance_name=" << selection.instance_name
              << " contract_flags=" << info.contract_flags << std::endl;

    constexpr size_t Guard      = 128;
    constexpr uint16_t Sentinel = 0x5a5a;
    const size_t a_stride       = rounded(static_cast<size_t>(m) * k, 256);
    const size_t b_stride       = rounded(static_cast<size_t>(k) * n, 256);
    const size_t c_stride       = rounded(static_cast<size_t>(m) * n + 2 * Guard, 128);
    const size_t elements       = static_cast<size_t>(g) * m * n;
    const size_t sa_stride = rounded(m, 64), sb_stride = rounded(n, 64);
    std::vector<signed char> a(g * a_stride), b(g * b_stride);
    std::vector<float> sa(static_cast<size_t>(g) * sa_stride),
        sb(static_cast<size_t>(g) * sb_stride);
    std::vector<uint16_t> c(g * c_stride, Sentinel);
    ck_tile::DeviceMem da(a.size()), db(b.size()), dc(c.size() * sizeof(uint16_t));
    ck_tile::DeviceMem dsa(sa.size() * sizeof(float)), dsb(sb.size() * sizeof(float));
    ck_tile::DeviceMem dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg));
    ck_tile::DeviceMem dscales(static_cast<size_t>(g) * sizeof(ck_tile_hcu_grouped_gemm_scales_v2));
    Stream stream;
    constexpr unsigned Threads = 256;
    const unsigned blocks      = (static_cast<unsigned>(g) - 1) / Threads + 1;
    auto build_args = [&] {
        build_int8_device_args<<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<ck_tile_hcu_grouped_gemm_scales_v2*>(dscales.GetDeviceBuffer()),
            static_cast<const signed char*>(da.GetDeviceBuffer()),
            static_cast<const signed char*>(db.GetDeviceBuffer()),
            static_cast<uint16_t*>(dc.GetDeviceBuffer()) + Guard,
            static_cast<const float*>(dsa.GetDeviceBuffer()),
            static_cast<const float*>(dsb.GetDeviceBuffer()),
            a_stride,
            b_stride,
            c_stride,
            sa_stride,
            sb_stride,
            g,
            m,
            n,
            k);
        hip_check(hipGetLastError());
    };
    ck_tile_hcu_grouped_gemm_launch_v2 launch{};
    launch.struct_size        = sizeof(launch);
    launch.abi_version        = 2;
    launch.launch.struct_size = sizeof(launch.launch);
    launch.launch.abi_version = 1;
    launch.launch.device_args = dargs.GetDeviceBuffer();
    launch.device_scales =
        static_cast<const ck_tile_hcu_grouped_gemm_scales_v2*>(dscales.GetDeviceBuffer());
    launch.launch.expected_instance_id = selection.instance_id;
    launch.launch.stream               = stream.value;
    launch.launch.num_cu               = integer("num-cu", 0);
    auto launch_gemm                   = [&] {
        api_check(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, nullptr));
    };
    auto launch_ck = [&] {
        if(include_args_build)
            build_args();
        launch_gemm();
    };
    auto fill = [&](int seed) {
        for(size_t i = 0; i < a.size(); ++i)
            a[i] = validate ? static_cast<signed char>((i + seed * 3) % 7 - 3) : 0;
        for(size_t i = 0; i < b.size(); ++i)
            b[i] = validate ? static_cast<signed char>((i * 3 + seed) % 7 - 3) : 0;
        for(size_t i = 0; i < sa.size(); ++i)
            sa[i] = 0.5f + 0.125f * ((i + seed) % 7);
        for(size_t i = 0; i < sb.size(); ++i)
            sb[i] = 0.75f + 0.125f * ((i + seed) % 5);
        da.ToDevice(a.data());
        db.ToDevice(b.data());
        dsa.ToDevice(sa.data());
        dsb.ToDevice(sb.data());
        std::fill(c.begin(), c.end(), Sentinel);
        dc.ToDevice(c.data());
    };
    fill(0);
    build_args();

    if(integer("contract-tests", 1))
    {
        auto bad        = problem;
        bad.abi_version = 1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -2)
            throw std::runtime_error("version rejection failed");
        bad                       = problem;
        bad.problem.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("ragged rejection failed");
        bad                = problem;
        bad.problem.m.kind = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_DEVICE_LENGTHS_WITH_CAPACITY_V1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("capacity rejection failed");
        bad                = problem;
        bad.argument_flags = 0;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("argument contract rejection failed");
        auto wrong                        = launch;
        wrong.launch.expected_instance_id = selection.instance_id + 1;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr) != -6)
            throw std::runtime_error("instance mismatch rejection failed");
        wrong               = launch;
        wrong.device_scales = nullptr;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr) != -1)
            throw std::runtime_error("null scales rejection failed");
        int registered_instances = 0;
        for(uint32_t base : {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2})
            for(const auto& instance : ck_tile::int8_nn_instances)
            {
                const auto id          = base + static_cast<uint32_t>(instance.id);
                auto candidate        = info;
                candidate.abi_version = 2;
                api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(id, &candidate));
                if(candidate.instance_id != id)
                    throw std::runtime_error("query instance mismatch");
                ++registered_instances;
            }
        auto invalid        = info;
        invalid.abi_version = 2;
        if(ck_tile_hcu_grouped_gemm_query_instance_v2(10001, &invalid) != -5)
            throw std::runtime_error("unknown instance rejection failed");
        auto old_problem = problem.problem;
        ck_tile_hcu_grouped_gemm_selection_v1 old_selection{};
        old_selection.struct_size = sizeof(old_selection);
        old_selection.abi_version = 1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v1(&old_problem, &old_selection) == 0)
            throw std::runtime_error("v1 must not reinterpret scaled INT8 semantics");
        std::cout << "CONTRACT negative_tests=8 registered_instances=" << registered_instances
                  << " result=PASS" << std::endl;
    }
    if(integer("capture", 1))
    {
        // Check the run ABI with ready device arguments.
        hip_check(hipStreamSynchronize(stream.value));
        hipGraph_t graph{};
        hip_check(hipStreamBeginCapture(stream.value, hipStreamCaptureModeGlobal));
        launch_gemm();
        hip_check(hipStreamEndCapture(stream.value, &graph));
        size_t nodes = 0;
        hip_check(hipGraphGetNodes(graph, nullptr, &nodes));
        hip_check(hipGraphDestroy(graph));
        if(nodes != 1)
            throw std::runtime_error("run must capture exactly one compute kernel");
        std::cout << "CAPTURE nodes=1 result=PASS" << std::endl;
    }
    for(int repeat = 0; validate && repeat < repeats; ++repeat)
    {
        fill(repeat);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        dc.FromDevice(c.data());
        size_t checked = 0, failed = 0;
        const size_t checks = validation_elements == 0
                                  ? elements
                                  : std::min(elements, static_cast<size_t>(validation_elements));
        for(size_t t = 0; t < checks; ++t)
        {
            const size_t index =
                checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
            const size_t group = index / (static_cast<size_t>(m) * n), row = (index / n) % m,
                         col = index % n;
            int64_t sum      = 0;
            for(int kk = 0; kk < k; ++kk)
                sum += static_cast<int>(a[group * a_stride + row * k + kk]) *
                       static_cast<int>(b[group * b_stride + static_cast<size_t>(kk) * n + col]);
            const float value = static_cast<float>(static_cast<int32_t>(sum)) *
                                (sa[group * sa_stride + row] * sb[group * sb_stride + col]);
            const uint16_t expected = [&] {
                if constexpr(std::is_same_v<Output, ck_tile::bf16_t>)
                    return ck_tile::bit_cast<uint16_t>(ck_tile::type_convert<Output>(value));
                else
                    return reference_fp16_rne(value);
            }();
            failed += c[group * c_stride + Guard + row * n + col] != expected;
            ++checked;
        }
        size_t guard_failed = 0;
        for(int group = 0; group < g; ++group)
        {
            for(size_t i = 0; i < Guard; ++i)
                guard_failed += c[group * c_stride + i] != Sentinel;
            for(size_t i = Guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                guard_failed += c[group * c_stride + i] != Sentinel;
        }
        std::cout << "ACCURACY backend=ck_scaled_cpu repeat=" << repeat << " checked=" << checked
                  << " failed=" << failed << " redzone_failed=" << guard_failed << std::endl;
        if(failed || guard_failed)
            throw std::runtime_error("scaled INT8 correctness failure");
    }
    if(timing)
    {
        for(int i = 0; i < warmup; ++i)
            launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        Event start, stop;
        std::vector<float> times;
        for(int sample = 0; sample < samples; ++sample)
        {
            hip_check(hipEventRecord(start.value, stream.value));
            launch_ck();
            hip_check(hipEventRecord(stop.value, stream.value));
            hip_check(hipEventSynchronize(stop.value));
            float ms;
            hip_check(hipEventElapsedTime(&ms, start.value, stop.value));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const float median = times.size() % 2
                                 ? times[times.size() / 2]
                                 : (times[times.size() / 2 - 1] + times[times.size() / 2]) * 0.5f;
        const double mean  = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double variance    = 0;
        for(float x : times)
            variance += (x - mean) * (x - mean);
        const double cv = mean ? std::sqrt(variance / times.size()) / mean : 0;
        std::cout << "PERF backend=ck_device_args median_ms=" << median << " mean_ms=" << mean
                  << " min_ms=" << times.front() << " max_ms=" << times.back() << " cv=" << cv
                  << " tflops=" << 2.0 * g * m * n * k / median / 1e9 << std::endl;
    }
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}
} // namespace

int run_grouped_gemm_int8_device_args_benchmark(int argc, char* argv[])
{
    try
    {
        std::map<std::string, std::string> options;
        for(int i = 1; i < argc; ++i)
        {
            std::string value = argv[i];
            auto eq           = value.find('=');
            if(value.rfind("--", 0) != 0 || eq == std::string::npos)
                throw std::runtime_error("expected --key=value");
            const std::string key                = value.substr(2, eq - 2);
            const std::vector<std::string> known = {"dtype",
                                                    "layout",
                                                    "groups",
                                                    "m",
                                                    "n",
                                                    "k",
                                                    "backend",
                                                    "scale",
                                                    "output-dtype",
                                                    "warmup",
                                                    "samples",
                                                    "validate",
                                                    "correctness-repeats",
                                                    "validation-elements",
                                                    "time",
                                                    "include-args-build",
                                                    "group-lengths",
                                                    "allow-empty-groups",
                                                    "variable-capacity",
                                                    "output-redzone",
                                                    "num-cu",
                                                    "blas-streams",
                                                    "blas-root",
                                                    "blas-lib",
                                                    "contract-tests",
                                                    "capture"};
            if(std::find(known.begin(), known.end(), key) == known.end())
                throw std::runtime_error("unknown option " + key);
            options[key] = value.substr(eq + 1);
        }
        if(!options.count("output-dtype") || options.at("output-dtype") == "bf16")
            return run_int8<ck_tile::bf16_t>(options);
        if(options.at("output-dtype") == "fp16")
            return run_int8<ck_tile::fp16_t>(options);
        throw std::runtime_error("INT8 scaled output must be bf16 or fp16");
    }
    catch(const std::exception& e)
    {
        std::cerr << "SUMMARY result=FAIL reason=\"" << e.what() << "\"" << std::endl;
        return 1;
    }
}
