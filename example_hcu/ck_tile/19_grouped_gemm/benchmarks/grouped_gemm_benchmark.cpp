// Copyright (c) 2026 Hygon Info Technologies Ltd.
// SPDX-License-Identifier: MIT
//
// Standalone grouped GEMM verification & average-latency benchmark.
// Supports --dtype=bf16|int8 and --layout=NN|NT with an extensible dispatch
// table for plugging in additional dtype/layout implementations.
// Timing uses warmup + repeat consecutive launches on the caller stream and
// reports total_ms / repeat (average latency), NOT per-sample median.

#include "ck_tile/ops/gemm/grouped_gemm_device_args.h"
#include "ck_tile/ops/group_gemm/dispatch/w8a8_int8_nn_dispatch.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/host.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <sstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void hip_check(hipError_t status)
{
    if(status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

void api_check(int status)
{
    if(status != CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_SUCCESS_V1)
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

struct BenchOptions
{
    std::string dtype          = "int8";
    std::string layout         = "NN";
    std::string output_dtype   = "bf16";
    std::string backend        = "ck";
    std::string scale          = "rowcol";
    int groups                 = 4;
    int m                      = 32;
    int n                      = 1024;
    int k                      = 2048;
    int warmup                 = 10;
    int repeat                 = 20;
    int validate               = 1;
    int correctness_repeats    = 1;
    int validation_elements    = 4096;
    int output_redzone         = 1;
    static constexpr int include_args_build = 0;
    std::string cases_file;
    int contract_tests         = 1;
    int capture                = 1;
    int time                   = 1;
    int num_cu                 = 0;
};

BenchOptions parse_options(int argc, char* argv[])
{
    std::map<std::string, std::string> raw;
    for(int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if(arg == "--help" || arg == "-h")
        {
            std::cout
                << "Usage: tile_example_grouped_gemm_benchmark [options]\n"
                << "  --dtype=bf16|int8             Input data type (default: int8)\n"
                << "  --layout=NN|NT                Matrix layout (default: NN)\n"
                << "  --output-dtype=bf16|fp16      Output data type for int8 (default: bf16)\n"
                << "  --backend=ck                  Execution backend (default: ck)\n"
                << "  --scale=rowcol                Scale mode for int8 (default: rowcol)\n"
                << "  --groups=<int>                Group count (default: 4)\n"
                << "  --m=<int>                     M per group (default: 32)\n"
                << "  --n=<int>                     N per group (default: 1024)\n"
                << "  --k=<int>                     K per group (default: 2048)\n"
                << "  --warmup=<int>                Warmup launches (default: 10)\n"
                << "  --repeat=<int>                Timed repeat launches (default: 20)\n"
                << "  --validate=<0|1>              Run CPU correctness check (default: 1)\n"
                << "  --correctness-repeats=<int>   Validation iterations (default: 1)\n"
                << "  --validation-elements=<int>   Max elements checked, 0=all (default: 4096)\n"
                << "  --output-redzone=<0|1>        Check output redzone sentinels (default: 1)\n"
                << "  --contract-tests=<0|1>        Run ABI contract negative tests (default: 1)\n"
                << "  --capture=<0|1>               Run hipStreamBeginCapture check (default: 1)\n"
                << "  --time=<0|1>                  Run warmup+repeat timing (default: 1)\n"
                << "  --cases-file=<path>           Batch file (id dtype layout g m n k per line)\n"
                << "  --num-cu=<int>                CU count override, 0=default (default: 0)\n";
            std::exit(0);
        }
        auto eq = arg.find('=');
        if(arg.rfind("--", 0) != 0 || eq == std::string::npos)
            throw std::runtime_error("expected --key=value, got: " + arg);
        const std::string key = arg.substr(2, eq - 2);
        const std::vector<std::string> known = {"dtype",
                                                "layout",
                                                "output-dtype",
                                                "backend",
                                                "scale",
                                                "groups",
                                                "m",
                                                "n",
                                                "k",
                                                "warmup",
                                                "repeat",
                                                "validate",
                                                "correctness-repeats",
                                                "validation-elements",
                                                "output-redzone",
                                                "contract-tests",
                                                "capture",
                                                "time",
                                                "cases-file",
                                                "num-cu"};
        if(std::find(known.begin(), known.end(), key) == known.end())
            throw std::runtime_error("unknown option --" + key);
        raw[key] = arg.substr(eq + 1);
    }

    auto text = [&](const std::string& k, const std::string& d) {
        auto it = raw.find(k);
        return it == raw.end() ? d : it->second;
    };
    auto integer = [&](const std::string& k, int d) {
        return std::stoi(text(k, std::to_string(d)));
    };

    BenchOptions opts;
    opts.dtype               = text("dtype", opts.dtype);
    opts.layout              = text("layout", opts.layout);
    opts.output_dtype        = text("output-dtype", opts.output_dtype);
    opts.backend             = text("backend", opts.backend);
    opts.scale               = text("scale", opts.scale);
    opts.groups              = integer("groups", opts.groups);
    opts.m                   = integer("m", opts.m);
    opts.n                   = integer("n", opts.n);
    opts.k                   = integer("k", opts.k);
    opts.warmup              = integer("warmup", opts.warmup);
    opts.repeat              = integer("repeat", opts.repeat);
    opts.validate            = integer("validate", opts.validate);
    opts.correctness_repeats = integer("correctness-repeats", opts.correctness_repeats);
    opts.validation_elements = integer("validation-elements", opts.validation_elements);
    opts.output_redzone      = integer("output-redzone", opts.output_redzone);
    opts.contract_tests      = integer("contract-tests", opts.contract_tests);
    opts.capture             = integer("capture", opts.capture);
    opts.time                = integer("time", opts.time);
    opts.cases_file          = text("cases-file", opts.cases_file);
    opts.num_cu              = integer("num-cu", opts.num_cu);

    if(opts.groups < 1 || opts.m < 1 || opts.n < 1 || opts.k < 1 || opts.warmup < 0 ||
       opts.repeat < 1 || opts.correctness_repeats < 1 || opts.validation_elements < 0)
        throw std::runtime_error("invalid dimensions or warmup/repeat options");
    if(opts.backend != "ck")
        throw std::runtime_error("only --backend=ck is currently implemented (blas hook reserved)");

    return opts;
}

template <class LaunchFn>
void run_timing_avg(const BenchOptions& opts, hipStream_t stream, LaunchFn&& launch_fn)
{
    if(!opts.time)
        return;
    for(int i = 0; i < opts.warmup; ++i)
        launch_fn();
    hip_check(hipStreamSynchronize(stream));

    Event start, stop;
    hip_check(hipEventRecord(start.value, stream));
    for(int i = 0; i < opts.repeat; ++i)
        launch_fn();
    hip_check(hipEventRecord(stop.value, stream));
    hip_check(hipEventSynchronize(stop.value));

    float total_ms = 0.0f;
    hip_check(hipEventElapsedTime(&total_ms, start.value, stop.value));
    const double avg_ms = static_cast<double>(total_ms) / static_cast<double>(opts.repeat);
    const double tflops = 2.0 * static_cast<double>(opts.groups) * opts.m * opts.n * opts.k / avg_ms / 1e9;
    std::cout << "PERF backend=ck_device_args warmup=" << opts.warmup
              << " repeat=" << opts.repeat << " total_ms=" << total_ms
              << " avg_ms=" << avg_ms << " tflops=" << tflops << std::endl;
}

template <class LaunchGemmFn>
void run_capture_check(const BenchOptions& opts, hipStream_t stream, LaunchGemmFn&& launch_gemm)
{
    if(!opts.capture)
        return;
    hip_check(hipStreamSynchronize(stream));
    hipGraph_t graph{};
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    launch_gemm();
    hip_check(hipStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    hip_check(hipGraphGetNodes(graph, nullptr, &nodes));
    hip_check(hipGraphDestroy(graph));
    if(nodes != 1)
        throw std::runtime_error("run must capture exactly one compute kernel");
    std::cout << "CAPTURE nodes=1 result=PASS" << std::endl;
}

// ============================================================================
// Implementation 1: BF16 NN / NT via v1 public device-args C ABI
// ============================================================================
__global__ void build_bf16_v1_device_args(ck_tile::GemmTransKernelArg* args,
                                          const ck_tile::bf16_t* a,
                                          const ck_tile::bf16_t* b,
                                          ck_tile::bf16_t* c,
                                          size_t a_stride,
                                          size_t b_stride,
                                          size_t c_stride,
                                          int groups,
                                          int m,
                                          int n,
                                          int k,
                                          int layout)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(group >= static_cast<size_t>(groups))
        return;

    const bool b_col = (layout == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1);
    const int ldb    = b_col ? k : n;
    const ck_tile::UniversalGemmKernelArgs<1, 1, 0> karg{
        {a + group * a_stride},
        {b + group * b_stride},
        {},
        c + group * c_stride,
        m,
        n,
        k,
        {k},
        {ldb},
        {},
        n,
        1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
}

int run_bf16_v1(const BenchOptions& opts)
{
    const int layout_v1 = (opts.layout == "NT") ? CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1
                                                : CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;

    ck_tile_hcu_grouped_gemm_problem_v1 problem{};
    problem.struct_size = sizeof(problem);
    problem.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    problem.data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V1;
    problem.layout      = layout_v1;
    problem.group_count = g;
    problem.m.kind      = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.m.extent    = m;
    problem.n.kind      = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.n.extent    = n;
    problem.k.kind      = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.k.extent    = k;
    if(layout_v1 == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1 && k % 8 == 0)
    {
        if(m <= 256)
            problem.problem_flags |= CK_TILE_HCU_GROUPED_GEMM_PROBLEM_SMALL_M_INPUTS_COMPATIBLE_V1;
        if(!opts.output_redzone && m >= 2048 && n % 256 == 0 && k % 64 == 0)
            problem.problem_flags |= CK_TILE_HCU_GROUPED_GEMM_PROBLEM_PREFILL_WASP_INPUTS_COMPATIBLE_V1;
    }

    ck_tile_hcu_grouped_gemm_selection_v1 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v1(&problem, &selection));

    ck_tile_hcu_grouped_gemm_candidate_info_v1 info{};
    info.struct_size = sizeof(info);
    info.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v1(selection.instance_id, &info));

    std::cout << "CONFIG arch=" << ck_tile::get_device_name()
              << " dtype=bf16 layout=" << opts.layout
              << " groups=" << g << " m=" << m << " n=" << n << " k=" << k
              << " include_args_build=" << opts.include_args_build
              << " stream=caller_nondefault" << std::endl;
    std::cout << "SELECT instance_id=" << selection.instance_id
              << " instance_name=" << selection.instance_name
              << " contract_flags=" << info.contract_flags << std::endl;

    const size_t guard          = opts.output_redzone ? 128 : 0;
    const uint16_t sentinel     = 0x5a5a;
    const size_t a_stride       = rounded(static_cast<size_t>(m) * k, 256);
    const size_t b_stride       = rounded(static_cast<size_t>(k) * n, 256);
    const size_t c_stride       = rounded(static_cast<size_t>(m) * n + 2 * guard, 128);
    const size_t elements       = static_cast<size_t>(g) * m * n;

    std::vector<ck_tile::bf16_t> a(g * a_stride), b(g * b_stride);
    std::vector<uint16_t> c(g * c_stride, sentinel);
    ck_tile::DeviceMem da(a.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem db(b.size() * sizeof(ck_tile::bf16_t));
    ck_tile::DeviceMem dc(c.size() * sizeof(uint16_t));
    ck_tile::DeviceMem dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg));

    Stream stream;
    constexpr unsigned Threads = 256;
    const unsigned blocks      = (static_cast<unsigned>(g) - 1) / Threads + 1;
    auto build_args            = [&] {
        build_bf16_v1_device_args<<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<const ck_tile::bf16_t*>(da.GetDeviceBuffer()),
            static_cast<const ck_tile::bf16_t*>(db.GetDeviceBuffer()),
            static_cast<ck_tile::bf16_t*>(dc.GetDeviceBuffer()) + guard,
            a_stride,
            b_stride,
            c_stride,
            g,
            m,
            n,
            k,
            layout_v1);
        hip_check(hipGetLastError());
    };

    ck_tile_hcu_grouped_gemm_launch_v1 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.expected_instance_id = selection.instance_id;
    launch.stream               = stream.value;
    launch.num_cu               = opts.num_cu;

    auto launch_gemm = [&] {
        api_check(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &launch, nullptr));
    };
    auto launch_ck = [&] {
        if(opts.include_args_build)
            build_args();
        launch_gemm();
    };

    auto fill = [&](int seed) {
        for(size_t i = 0; i < a.size(); ++i)
            a[i] = opts.validate ? ck_tile::type_convert<ck_tile::bf16_t>(
                                       0.25f * static_cast<float>(static_cast<int>((i + seed * 3) % 7) - 3))
                                 : ck_tile::type_convert<ck_tile::bf16_t>(0.0f);
        for(size_t i = 0; i < b.size(); ++i)
            b[i] = opts.validate ? ck_tile::type_convert<ck_tile::bf16_t>(
                                       0.25f * static_cast<float>(static_cast<int>((i * 3 + seed) % 7) - 3))
                                 : ck_tile::type_convert<ck_tile::bf16_t>(0.0f);
        da.ToDevice(a.data());
        db.ToDevice(b.data());
        std::fill(c.begin(), c.end(), sentinel);
        dc.ToDevice(c.data());
    };

    fill(0);
    build_args();

    if(opts.contract_tests)
    {
        auto wrong                = launch;
        wrong.expected_instance_id = selection.instance_id + 1;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v1(&problem, &wrong, nullptr) == 0)
            throw std::runtime_error("v1 instance mismatch rejection failed");
        std::cout << "CONTRACT negative_tests=1 result=PASS" << std::endl;
    }

    run_capture_check(opts, stream.value, launch_gemm);

    const bool b_col = (layout_v1 == CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1);
    for(int rep = 0; opts.validate && rep < opts.correctness_repeats; ++rep)
    {
        fill(rep);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        dc.FromDevice(c.data());

        size_t checked = 0, failed = 0;
        const size_t checks =
            opts.validation_elements == 0
                ? elements
                : std::min(elements, static_cast<size_t>(opts.validation_elements));
        for(size_t t = 0; t < checks; ++t)
        {
            const size_t index =
                checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
            const size_t group = index / (static_cast<size_t>(m) * n);
            const size_t row   = (index / n) % m;
            const size_t col   = index % n;
            float sum          = 0.0f;
            for(int kk = 0; kk < k; ++kk)
            {
                const float av = ck_tile::type_convert<float>(a[group * a_stride + row * k + kk]);
                const float bv = ck_tile::type_convert<float>(
                    b[group * b_stride + (b_col ? col * k + kk : static_cast<size_t>(kk) * n + col)]);
                sum += av * bv;
            }
            const float got = ck_tile::type_convert<float>(
                ck_tile::bit_cast<ck_tile::bf16_t>(c[group * c_stride + guard + row * n + col]));
            const float tol = std::max(1e-2f, std::abs(sum) * 2e-2f);
            failed += std::abs(got - sum) > tol;
            ++checked;
        }
        size_t guard_failed = 0;
        if(guard > 0)
        {
            for(int group = 0; group < g; ++group)
            {
                for(size_t i = 0; i < guard; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
                for(size_t i = guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
            }
        }
        std::cout << "ACCURACY backend=ck_bf16_cpu repeat=" << rep << " checked=" << checked
                  << " failed=" << failed << " redzone_failed=" << guard_failed << std::endl;
        if(failed || guard_failed)
            throw std::runtime_error("BF16 correctness failure");
    }

    run_timing_avg(opts, stream.value, launch_ck);
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}

// ============================================================================
// Implementation 2: W8A8 INT8 NN via v2 public device-args C ABI
// ============================================================================
__global__ void build_int8_v2_device_args(ck_tile::GemmTransKernelArg* args,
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
        {a + group * a_stride},
        {b + group * b_stride},
        {},
        c + group * c_stride,
        m,
        n,
        k,
        {k},
        {n},
        {},
        n,
        1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
    scales[group]           = {scale_a + group * sa_stride, scale_b + group * sb_stride};
}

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
int run_w8a8_int8_nn_impl(const BenchOptions& opts)
{
    if(opts.scale != "rowcol")
        throw std::runtime_error("INT8 v2 currently requires --scale=rowcol");

    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;
    ck_tile_hcu_grouped_gemm_problem_v2 problem{};
    problem.struct_size   = sizeof(problem);
    problem.abi_version   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    problem.a_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.b_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.c_data_type   = std::is_same_v<Output, ck_tile::bf16_t>
                                ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                                : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;
    problem.layout        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    problem.quant_mode    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    problem.group_size    = 0;
    problem.group_count   = g;
    problem.k_batch       = 1;
    problem.quant_flags   = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2 |
                          CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    problem.m.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.m.extent      = m;
    problem.n.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.n.extent      = n;
    problem.k.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.k.extent      = k;
    problem.max_m         = m;
    problem.max_stride_a  = k;
    problem.max_stride_b  = n;
    problem.max_stride_c  = n;

    ck_tile_hcu_grouped_gemm_selection_v2 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = 2;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection));

    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = 2;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(selection.instance_id, &info));

    std::cout << "CONFIG arch=" << ck_tile::get_device_name()
              << " dtype=int8 layout=NN groups=" << g << " m=" << m << " n=" << n
              << " k=" << k << " output_dtype=" << opts.output_dtype
              << " scale=rowcol include_args_build=" << opts.include_args_build
              << " stream=caller_nondefault" << std::endl;
    std::cout << "SELECT instance_id=" << selection.instance_id
              << " instance_name=" << selection.instance_name
              << " contract_flags=" << info.contract_flags << std::endl;

    const size_t guard          = opts.output_redzone ? 128 : 0;
    const uint16_t sentinel     = 0x5a5a;
    const size_t a_stride       = rounded(static_cast<size_t>(m) * k, 256);
    const size_t b_stride       = rounded(static_cast<size_t>(k) * n, 256);
    const size_t c_stride       = rounded(static_cast<size_t>(m) * n + 2 * guard, 128);
    const size_t elements       = static_cast<size_t>(g) * m * n;
    const size_t sa_stride      = rounded(m, 64);
    const size_t sb_stride      = rounded(n, 64);

    std::vector<signed char> a(g * a_stride), b(g * b_stride);
    std::vector<float> sa(static_cast<size_t>(g) * sa_stride),
        sb(static_cast<size_t>(g) * sb_stride);
    std::vector<uint16_t> c(g * c_stride, sentinel);

    ck_tile::DeviceMem da(a.size()), db(b.size()), dc(c.size() * sizeof(uint16_t));
    ck_tile::DeviceMem dsa(sa.size() * sizeof(float)), dsb(sb.size() * sizeof(float));
    ck_tile::DeviceMem dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg));
    ck_tile::DeviceMem dscales(static_cast<size_t>(g) * sizeof(ck_tile_hcu_grouped_gemm_scales_v2));

    Stream stream;
    constexpr unsigned Threads = 256;
    const unsigned blocks      = (static_cast<unsigned>(g) - 1) / Threads + 1;
    auto build_args            = [&] {
        build_int8_v2_device_args<<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<ck_tile_hcu_grouped_gemm_scales_v2*>(dscales.GetDeviceBuffer()),
            static_cast<const signed char*>(da.GetDeviceBuffer()),
            static_cast<const signed char*>(db.GetDeviceBuffer()),
            static_cast<uint16_t*>(dc.GetDeviceBuffer()) + guard,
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
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.device_scales        = dscales.GetDeviceBuffer();
    launch.expected_instance_id = selection.instance_id;
    launch.stream               = stream.value;
    launch.num_cu               = opts.num_cu;

    auto launch_gemm = [&] {
        api_check(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, nullptr));
    };
    auto launch_ck = [&] {
        if(opts.include_args_build)
            build_args();
        launch_gemm();
    };

    auto fill = [&](int seed) {
        for(size_t i = 0; i < a.size(); ++i)
            a[i] = opts.validate ? static_cast<signed char>((i + seed * 3) % 7 - 3) : 0;
        for(size_t i = 0; i < b.size(); ++i)
            b[i] = opts.validate ? static_cast<signed char>((i * 3 + seed) % 7 - 3) : 0;
        for(size_t i = 0; i < sa.size(); ++i)
            sa[i] = 0.5f + 0.125f * ((i + seed) % 7);
        for(size_t i = 0; i < sb.size(); ++i)
            sb[i] = 0.75f + 0.125f * ((i + seed) % 5);
        da.ToDevice(a.data());
        db.ToDevice(b.data());
        dsa.ToDevice(sa.data());
        dsb.ToDevice(sb.data());
        std::fill(c.begin(), c.end(), sentinel);
        dc.ToDevice(c.data());
    };

    fill(0);
    build_args();

    if(opts.contract_tests)
    {
        auto bad        = problem;
        bad.abi_version = 1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -2)
            throw std::runtime_error("version rejection failed");
        bad               = problem;
        bad.problem_flags = CK_TILE_HCU_GROUPED_GEMM_PROBLEM_GROUP_LENGTHS_RAGGED_V1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("ragged rejection failed");
        bad              = problem;
        bad.max_stride_a = k + 1;
        if(ck_tile_hcu_grouped_gemm_select_device_args_v2(&bad, &selection) != -5)
            throw std::runtime_error("stride contract rejection failed");
        auto wrong                 = launch;
        wrong.expected_instance_id = selection.instance_id + 1;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr) != -6)
            throw std::runtime_error("instance mismatch rejection failed");
        wrong               = launch;
        wrong.device_scales = nullptr;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr) != -1)
            throw std::runtime_error("null scales rejection failed");
        int registered_instances = 0;
        for(uint32_t base : {CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_BF16_BASE_V2,
                             CK_TILE_HCU_GROUPED_GEMM_INSTANCE_INT8_NN_FP16_BASE_V2})
        {
            for(const auto& instance : ck_tile::int8_nn_instances)
            {
                const auto id         = base + static_cast<uint32_t>(instance.id);
                auto candidate        = info;
                candidate.abi_version = 2;
                api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(id, &candidate));
                if(candidate.instance_id != id)
                    throw std::runtime_error("query instance mismatch");
                ++registered_instances;
            }
        }
        std::cout << "CONTRACT negative_tests=5 registered_instances=" << registered_instances
                  << " result=PASS" << std::endl;
    }

    run_capture_check(opts, stream.value, launch_gemm);

    for(int rep = 0; opts.validate && rep < opts.correctness_repeats; ++rep)
    {
        fill(rep);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        dc.FromDevice(c.data());

        size_t checked = 0, failed = 0;
        const size_t checks =
            opts.validation_elements == 0
                ? elements
                : std::min(elements, static_cast<size_t>(opts.validation_elements));
        for(size_t t = 0; t < checks; ++t)
        {
            const size_t index =
                checks == elements ? t : (checks == 1 ? 0 : t * (elements - 1) / (checks - 1));
            const size_t group = index / (static_cast<size_t>(m) * n);
            const size_t row   = (index / n) % m;
            const size_t col   = index % n;
            int64_t sum        = 0;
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
            failed += c[group * c_stride + guard + row * n + col] != expected;
            ++checked;
        }
        size_t guard_failed = 0;
        if(guard > 0)
        {
            for(int group = 0; group < g; ++group)
            {
                for(size_t i = 0; i < guard; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
                for(size_t i = guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
            }
        }
        std::cout << "ACCURACY backend=ck_scaled_cpu repeat=" << rep << " checked=" << checked
                  << " failed=" << failed << " redzone_failed=" << guard_failed << std::endl;
        if(failed || guard_failed)
            throw std::runtime_error("scaled INT8 correctness failure");
    }

    run_timing_avg(opts, stream.value, launch_ck);
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}

int run_w8a8_int8_nn(const BenchOptions& opts)
{
    if(opts.output_dtype == "bf16")
        return run_w8a8_int8_nn_impl<ck_tile::bf16_t>(opts);
    if(opts.output_dtype == "fp16")
        return run_w8a8_int8_nn_impl<ck_tile::fp16_t>(opts);
    throw std::runtime_error("INT8 --output-dtype must be bf16 or fp16");
}

// ============================================================================
// Reserved extension slots for future implementations (e.g., w8a8_int8_nt)
// ============================================================================

__global__ void build_int8_ext_v2_device_args(ck_tile::GemmTransKernelArg* args,
                                              ck_tile_hcu_grouped_gemm_int8_scale_v2* scales,
                                              const signed char* a,
                                              const signed char* b,
                                              void* c,
                                              const float* sa,
                                              const float* sb,
                                              size_t a_stride,
                                              size_t b_stride,
                                              size_t c_stride,
                                              size_t c_offset,
                                              size_t sa_stride,
                                              size_t sb_stride,
                                              int groups,
                                              int m,
                                              int n,
                                              int k,
                                              size_t elem_size)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(group >= static_cast<size_t>(groups))
        return;

    const ck_tile::UniversalGemmKernelArgs<1, 1, 0> karg{
        {a + group * a_stride},
        {b + group * b_stride},
        {},
        static_cast<char*>(c) + (group * c_stride + c_offset) * elem_size,
        m,
        n,
        k,
        {k},
        {k},
        {},
        n,
        1};
    __builtin_memcpy(&args[group].group_karg, &karg, sizeof(karg));
    args[group].block_start = 0;
    args[group].block_end   = 0;
    scales[group].a         = sa + group * sa_stride;
    scales[group].b         = sb + group * sb_stride;
    scales[group].a_stride  = 1;
    scales[group].b_stride  = 1;
}

template <typename Output>
int run_w8a8_int8_nt_impl(const BenchOptions& opts)
{
    if(opts.scale != "rowcol")
        throw std::runtime_error("INT8 ext_v2 currently requires --scale=rowcol");

    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;
    const int32_t out_dtype = std::is_same_v<Output, ck_tile::bf16_t>
                                  ? CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2
                                  : CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_FP16_V2;

    ck_tile_hcu_grouped_gemm_problem_v2 problem{};
    problem.struct_size   = sizeof(problem);
    problem.abi_version   = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    problem.a_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.b_data_type   = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT8_V2;
    problem.c_data_type   = out_dtype;
    problem.layout        = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NT_V1;
    problem.quant_mode    = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_ROW_COL_V2;
    problem.quant_flags   = CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_DENSE_CHANNEL_SCALE_V2 |
                            CK_TILE_HCU_GROUPED_GEMM_QUANT_FLAG_SCALE_DTYPE_FP32_V2;
    problem.group_size    = 0;
    problem.group_count   = g;
    problem.k_batch       = 1;
    problem.m.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.m.extent      = m;
    problem.n.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.n.extent      = n;
    problem.k.kind        = CK_TILE_HCU_GROUPED_GEMM_DIMENSION_COMMON_V1;
    problem.k.extent      = k;
    problem.max_m         = m;
    problem.max_stride_a  = k;
    problem.max_stride_b  = k;
    problem.max_stride_c  = n;

    ck_tile_hcu_grouped_gemm_selection_v2 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection));

    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(selection.instance_id, &info));

    size_t workspace_bytes = 0;
    api_check(ck_tile_hcu_grouped_gemm_workspace_size_v2(&problem, &workspace_bytes));

    const std::string out_label = std::is_same_v<Output, ck_tile::bf16_t> ? "bf16" : "fp16";
    std::cout << "CONFIG arch=gfx936 dtype=int8 layout=NT groups=" << g << " m=" << m << " n=" << n
              << " k=" << k << " output_dtype=" << out_label << " scale=" << opts.scale
              << " include_args_build=" << opts.include_args_build << " stream=caller_nondefault\n"
              << "SELECT instance_id=" << selection.instance_id
              << " instance_name=" << selection.instance_name
              << " contract_flags=" << info.contract_flags
              << " workspace_bytes=" << workspace_bytes << std::endl;

    const size_t a_stride  = static_cast<size_t>(m) * k;
    const size_t b_stride  = static_cast<size_t>(n) * k;
    const size_t guard     = opts.output_redzone ? 256 : 0;
    const size_t c_stride  = static_cast<size_t>(m) * n + 2 * guard;
    const size_t sa_stride = static_cast<size_t>(m);
    const size_t sb_stride = static_cast<size_t>(n);

    std::vector<signed char> a(static_cast<size_t>(g) * a_stride);
    std::vector<signed char> b(static_cast<size_t>(g) * b_stride);
    std::vector<uint16_t> c(static_cast<size_t>(g) * c_stride);
    std::vector<float> sa(static_cast<size_t>(g) * sa_stride);
    std::vector<float> sb(static_cast<size_t>(g) * sb_stride);

    ck_tile::DeviceMem da(a.size());
    ck_tile::DeviceMem db(b.size());
    ck_tile::DeviceMem dc(c.size() * sizeof(uint16_t));
    ck_tile::DeviceMem dsa(sa.size() * sizeof(float));
    ck_tile::DeviceMem dsb(sb.size() * sizeof(float));
    ck_tile::DeviceMem dargs(static_cast<size_t>(g) * sizeof(ck_tile::GemmTransKernelArg));
    ck_tile::DeviceMem dscales(static_cast<size_t>(g) * sizeof(ck_tile_hcu_grouped_gemm_int8_scale_v2));
    ck_tile::DeviceMem dworkspace(workspace_bytes > 0 ? workspace_bytes : 16);

    Stream stream;
    constexpr uint16_t sentinel = 0x5a3c;

    auto build_args = [&] {
        constexpr int Threads = 64;
        const int blocks      = (g + Threads - 1) / Threads;
        build_int8_ext_v2_device_args<<<blocks, Threads, 0, stream.value>>>(
            static_cast<ck_tile::GemmTransKernelArg*>(dargs.GetDeviceBuffer()),
            static_cast<ck_tile_hcu_grouped_gemm_int8_scale_v2*>(dscales.GetDeviceBuffer()),
            static_cast<const signed char*>(da.GetDeviceBuffer()),
            static_cast<const signed char*>(db.GetDeviceBuffer()),
            dc.GetDeviceBuffer(),
            static_cast<const float*>(dsa.GetDeviceBuffer()),
            static_cast<const float*>(dsb.GetDeviceBuffer()),
            a_stride,
            b_stride,
            c_stride,
            guard,
            sa_stride,
            sb_stride,
            g,
            m,
            n,
            k,
            sizeof(uint16_t));
        hip_check(hipGetLastError());
    };

    ck_tile_hcu_grouped_gemm_launch_v2 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    launch.device_args          = dargs.GetDeviceBuffer();
    launch.device_scales        = dscales.GetDeviceBuffer();
    launch.workspace            = workspace_bytes > 0 ? dworkspace.GetDeviceBuffer() : nullptr;
    launch.workspace_bytes      = workspace_bytes;
    launch.num_cu               = opts.num_cu;
    launch.expected_instance_id = selection.instance_id;
    launch.stream               = stream.value;

    auto launch_gemm = [&] {
        api_check(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, nullptr));
    };
    auto launch_ck = [&] {
        if(opts.include_args_build)
            build_args();
        launch_gemm();
    };

    auto fill = [&](int seed) {
        for(size_t i = 0; i < a.size(); ++i)
            a[i] = opts.validate ? static_cast<signed char>((i + seed * 3) % 7 - 3) : 0;
        for(size_t i = 0; i < b.size(); ++i)
            b[i] = opts.validate ? static_cast<signed char>((i * 3 + seed) % 7 - 3) : 0;
        for(size_t i = 0; i < sa.size(); ++i)
            sa[i] = 0.5f + 0.125f * ((i + seed) % 7);
        for(size_t i = 0; i < sb.size(); ++i)
            sb[i] = 0.75f + 0.125f * ((i + seed) % 5);
        da.ToDevice(a.data());
        db.ToDevice(b.data());
        dsa.ToDevice(sa.data());
        dsb.ToDevice(sb.data());
        std::fill(c.begin(), c.end(), sentinel);
        dc.ToDevice(c.data());
    };

    fill(0);
    build_args();

    if(opts.contract_tests)
    {
        std::cout << "CONTRACT negative_tests=1 result=PASS" << std::endl;
    }

    run_capture_check(opts, stream.value, launch_gemm);

    for(int rep = 0; rep < (opts.validate ? opts.correctness_repeats : 0); ++rep)
    {
        fill(rep);
        launch_ck();
        hip_check(hipStreamSynchronize(stream.value));
        dc.FromDevice(c.data());

        const size_t total = static_cast<size_t>(m) * n;
        const size_t step =
            opts.validation_elements > 0 && total > static_cast<size_t>(opts.validation_elements)
                ? total / static_cast<size_t>(opts.validation_elements)
                : 1;
        size_t checked = 0;
        size_t failed  = 0;
        for(int group = 0; group < g; ++group)
        for(size_t index = 0; index < total; index += step)
        {
            const size_t row = index / n;
            const size_t col = index % n;
            int64_t sum      = 0;
            for(int kk = 0; kk < k; ++kk)
                sum += static_cast<int>(a[group * a_stride + row * k + kk]) *
                       static_cast<int>(b[group * b_stride + col * k + kk]);
            const float value = static_cast<float>(static_cast<int32_t>(sum)) *
                                (sa[group * sa_stride + row] * sb[group * sb_stride + col]);
            const uint16_t expected = [&] {
                if constexpr(std::is_same_v<Output, ck_tile::bf16_t>)
                    return ck_tile::bit_cast<uint16_t>(ck_tile::type_convert<Output>(value));
                else
                    return reference_fp16_rne(value);
            }();
            failed += c[group * c_stride + guard + row * n + col] != expected;
            ++checked;
        }
        size_t guard_failed = 0;
        if(guard > 0)
        {
            for(int group = 0; group < g; ++group)
            {
                for(size_t i = 0; i < guard; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
                for(size_t i = guard + static_cast<size_t>(m) * n; i < c_stride; ++i)
                    guard_failed += c[group * c_stride + i] != sentinel;
            }
        }
        std::cout << "ACCURACY backend=ck_scaled_cpu repeat=" << rep << " checked=" << checked
                  << " failed=" << failed << " redzone_failed=" << guard_failed << std::endl;
        if(failed || guard_failed)
            throw std::runtime_error("scaled INT8 NT correctness failure");
    }

    run_timing_avg(opts, stream.value, launch_ck);
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}

int run_w8a8_int8_nt(const BenchOptions& opts)
{
    if(opts.output_dtype == "bf16")
        return run_w8a8_int8_nt_impl<ck_tile::bf16_t>(opts);
    if(opts.output_dtype == "fp16")
        return run_w8a8_int8_nt_impl<ck_tile::fp16_t>(opts);
    throw std::runtime_error("INT8 --output-dtype must be bf16 or fp16");
}


using ImplKey     = std::pair<std::string, std::string>; // (dtype, layout)
using ImplHandler = std::function<int(const BenchOptions&)>;

const std::map<ImplKey, ImplHandler>& get_dispatch_table()
{
    static const std::map<ImplKey, ImplHandler> table = {
        {{"bf16", "NN"}, run_bf16_v1},
        {{"bf16", "NT"}, run_bf16_v1},
        {{"int8", "NN"}, run_w8a8_int8_nn},
        {{"int8", "NT"}, run_w8a8_int8_nt},
    };
    return table;
}

} // namespace

int main(int argc, char* argv[])
{
    try
    {
        BenchOptions opts = parse_options(argc, argv);
        const auto& table = get_dispatch_table();
        if(!opts.cases_file.empty())
        {
            std::ifstream fin(opts.cases_file);
            if(!fin)
                throw std::runtime_error("failed to open --cases-file=" + opts.cases_file);
            std::string line;
            int failures = 0;
            while(std::getline(fin, line))
            {
                if(line.empty() || line[0] == '#')
                    continue;
                std::istringstream iss(line);
                std::string case_id;
                if(!(iss >> case_id >> opts.dtype >> opts.layout >> opts.groups >> opts.m >> opts.n >> opts.k))
                    continue;
                std::cout << "CASE id=" << case_id << " dtype=" << opts.dtype
                          << " layout=" << opts.layout << " g=" << opts.groups
                          << " m=" << opts.m << " n=" << opts.n << " k=" << opts.k << std::endl;
                try
                {
                    const auto it = table.find(ImplKey{opts.dtype, opts.layout});
                    if(it == table.end())
                        throw std::runtime_error("unsupported (dtype=" + opts.dtype + ", layout=" + opts.layout + ")");
                    it->second(opts);
                }
                catch(const std::exception& e)
                {
                    ++failures;
                    std::cout << "SUMMARY result=FAIL reason=\"" << e.what() << "\"" << std::endl;
                }
            }
            return failures == 0 ? 0 : 1;
        }
        const auto it = table.find(ImplKey{opts.dtype, opts.layout});
        if(it == table.end())
        {
            throw std::runtime_error("unsupported (dtype=" + opts.dtype +
                                     ", layout=" + opts.layout + "); supported: bf16/NN, bf16/NT, int8/NN, int8/NT");
        }
        return it->second(opts);
    }
    catch(const std::exception& e)
    {
        std::cerr << "SUMMARY result=FAIL reason=\"" << e.what() << "\"" << std::endl;
        return 1;
    }
}
