// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Included inside the unified benchmark's anonymous namespace.

__host__ __device__ uint32_t w4_random(size_t i, uint32_t seed)
{
    uint32_t v = (static_cast<uint32_t>(i) ^ seed) + static_cast<uint32_t>(i >> 32) * 0x9e3779b9u;
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

template <class T>
__global__ void init_w4a16(
    T* a, uint8_t* b, T* scales, size_t na, size_t nb, size_t ns, uint32_t seed, InitMethod method)
{
    const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t step  = static_cast<size_t>(gridDim.x) * blockDim.x;
    for(size_t i = start; i < na; i += step)
    {
        const auto bits = w4_random(i, seed);
        const float x   = method == InitMethod::Rand
                              ? static_cast<float>(bits & 65535u) / 65536.0f - 0.5f
                              : static_cast<float>(static_cast<int>(bits & 255u) - 128) / 256.0f;
        a[i]            = ck_tile::type_convert<T>(x);
    }
    for(size_t i = start; i < nb; i += step)
        b[i] =
            method == InitMethod::Zero ? 0x88 : static_cast<uint8_t>(w4_random(i, seed ^ 0xb453u));
    for(size_t i = start; i < ns; i += step)
        scales[i] = ck_tile::type_convert<T>(
            0.01f + static_cast<float>(w4_random(i, seed ^ 0x5311u) & 1023u) / 16384.0f);
}

template <class T>
GpuValidateResult check_w4_cpu(const ck_tile::grouped_gemm_reference::W4A16Shape& shape,
                               const ck_tile::DeviceMem& da,
                               const ck_tile::DeviceMem& db,
                               const ck_tile::DeviceMem& ds,
                               const ck_tile::DeviceMem& dc,
                               size_t checks,
                               uint32_t seed,
                               InitMethod method)
{
    std::vector<T> a(da.GetBufferSize() / sizeof(T)), scale(ds.GetBufferSize() / sizeof(T)),
        c(dc.GetBufferSize() / sizeof(T));
    std::vector<uint8_t> b(db.GetBufferSize());
    da.FromDevice(a.data());
    db.FromDevice(b.data());
    ds.FromDevice(scale.data());
    dc.FromDevice(c.data());
    // Check the original K-packed bytes after GEMM before using them as a
    // reference. Regenerate each byte by index, without a second weight buffer.
    for(size_t i = 0; i < b.size(); ++i)
    {
        const auto expected =
            method == InitMethod::Zero ? 0x88 : static_cast<uint8_t>(w4_random(i, seed ^ 0xb453u));
        if(b[i] != expected)
            throw std::runtime_error("W4A16 input B changed at byte " + std::to_string(i));
    }
    std::cout << "PACKED_B layout=NN checked_bytes=" << b.size() << " changed=0\n";
    const size_t n = shape.n, k = shape.k, mn = shape.m * n;
    const auto to_float     = [](T x) { return ck_tile::type_convert<float>(x); };
    const auto round_output = [&](float x) { return to_float(ck_tile::type_convert<T>(x)); };
    size_t failed = 0, changed = 0, nonzero = 0;
    float max_abs = 0, max_order_delta = 0;
    for(size_t t = 0; t < checks; ++t)
    {
        const size_t idx = shape.index(t, checks), group = idx / mn, col = idx % n;
        const float factor = to_float(scale[group * n + col]);
        float acc = 0, early = 0;
        for(size_t j = 0; j < k; ++j)
        {
            const int byte = b[(group * k / 2 + j / 2) * n + col];
            const float w  = static_cast<float>(((byte >> (4 * (j % 2))) & 15) - 8);
            const float x  = to_float(a[idx / n * k + j]);
            acc += x * w;
            early += x * round_output(factor * w);
        }
        const float ref   = round_output(acc * factor);
        const float got   = to_float(c[group * shape.c_stride + shape.guard + idx % mn]);
        const float delta = std::abs(ref - round_output(early));
        max_order_delta   = std::max(max_order_delta, delta);
        changed += delta > 0;
        nonzero += std::abs(ref) > 0;
        max_abs = std::max(max_abs, std::abs(got - ref));
        if(!std::isfinite(got) || !std::isfinite(ref) ||
           std::abs(got - ref) > std::max(0.01f, 0.02f * std::abs(ref)))
        {
            if(failed < 4)
                std::cerr << "MISMATCH g=" << group << " m=" << idx % mn / n << " n=" << col
                          << " got=" << got << " ref=" << ref << std::endl;
            ++failed;
        }
    }
    std::cout << "REFERENCE max_abs=" << max_abs << " early_scale_changed=" << changed
              << " max_order_delta=" << max_order_delta << " nonzero=" << nonzero << std::endl;
    return {checks, failed, 0};
}

int run_w4a16_bf16_nn(const BenchOptions& opts)
{
    using T = ck_tile::bf16_t;
    if(opts.output_dtype != "bf16")
        throw std::runtime_error("W4A16 NN requires --output-dtype=bf16");
    if(opts.scale != "channel")
        throw std::runtime_error("W4A16 NN requires --scale=channel");
    const int g = opts.groups, m = opts.m, n = opts.n, k = opts.k;
    ck_tile_hcu_grouped_gemm_problem_v2 problem{};
    problem.struct_size = sizeof(problem);
    problem.abi_version = CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_ABI_VERSION_V2;
    problem.a_data_type = problem.c_data_type = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_BF16_V2;
    problem.b_data_type                       = CK_TILE_HCU_GROUPED_GEMM_DATA_TYPE_INT4_V2;
    problem.layout                            = CK_TILE_HCU_GROUPED_GEMM_LAYOUT_NN_V1;
    problem.quant_mode  = CK_TILE_HCU_GROUPED_GEMM_QUANT_MODE_CHANNELWISE_B_V2;
    problem.group_count = g;
    problem.k_batch     = 1;
    problem.m.extent = problem.max_m = m;
    problem.n.extent = problem.max_stride_b = problem.max_stride_c = n;
    problem.k.extent = problem.max_stride_a = k;

    ck_tile_hcu_grouped_gemm_selection_v2 selection{};
    selection.struct_size = sizeof(selection);
    selection.abi_version = problem.abi_version;
    api_check(ck_tile_hcu_grouped_gemm_select_device_args_v2(&problem, &selection));
    auto probe = [&](uint32_t id, CandidateProbeSummary& out) {
        ck_tile_hcu_grouped_gemm_candidate_probe_v2 pr{};
        pr.struct_size = sizeof(pr);
        pr.abi_version = problem.abi_version;
        api_check(ck_tile_hcu_grouped_gemm_probe_instance_v2(&problem, id, &pr));
        out.instance_id     = pr.instance_id;
        out.support_status  = pr.support_status;
        out.workspace_bytes = pr.workspace_bytes;
        out.contract_flags  = pr.contract_flags;
        out.canonical_name  = pr.canonical_name;
    };
    auto list = [] {
        size_t count = 0;
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v2(nullptr, 0, &count));
        std::vector<uint32_t> ids(count);
        api_check(ck_tile_hcu_grouped_gemm_list_candidates_v2(ids.data(), count, &count));
        return ids;
    };
    const auto arch = ck_tile::get_device_name();
    const TuningQueryKey key{
        arch, opts.output_dtype, "int4", opts.output_dtype, "NN", "channel", g, m, n, k, 1};
    auto plan = resolve_execution_plan(
        opts, key, selection.instance_id, selection.instance_name, probe, list);
    if(opts.tune_enumerate)
        return 0;
    size_t workspace = 0;
    api_check(ck_tile_hcu_grouped_gemm_workspace_size_v2(&problem, &workspace));
    ck_tile_hcu_grouped_gemm_candidate_info_v2 info{};
    info.struct_size = sizeof(info);
    info.abi_version = problem.abi_version;
    api_check(ck_tile_hcu_grouped_gemm_query_instance_v2(plan.instance_id, &info));
    if(workspace || info.workspace_bytes || plan.contract_flags != info.contract_flags)
        throw std::runtime_error("unexpected W4A16 instance contract");
    if(plan.instance_name.empty())
        plan.instance_name = info.canonical_name;
    constexpr uint32_t seed = 0x5744a16u;
    std::cout << "CONFIG arch=" << arch << " dtype=w4a16 layout=NN groups=" << g << " m=" << m
              << " n=" << n << " k=" << k << " output_dtype=" << opts.output_dtype
              << " scale=channel init=" << opts.init << " seed=" << seed
              << " include_args_build=" << opts.include_args_build << " stream=caller_nondefault\n"
              << "SELECT instance_id=" << plan.instance_id
              << " instance_name=" << plan.instance_name
              << " canonical_name=" << plan.canonical_name << " source=" << plan.source
              << " contract_flags=" << info.contract_flags << std::endl;

    const size_t guard = opts.output_redzone ? 256 : 0;
    const size_t mn = static_cast<size_t>(m) * n, stride = mn + 2 * guard;
    const size_t na = static_cast<size_t>(g) * m * k, ns = static_cast<size_t>(g) * n;
    const size_t nb = ns * (k / 2), elements = g * mn;
    using Scale = ck_tile_hcu_grouped_gemm_w4a16_scale_v2;
    using Arg   = ck_tile::GemmTransKernelArg;
    Stream stream;
    ck_tile::DeviceMem da(na * sizeof(T)), db(nb), ds(ns * sizeof(T)), dc(g * stride * sizeof(T)),
        args(g * sizeof(Arg)), scales(g * sizeof(Scale)), errors(sizeof(unsigned long long)),
        redzone(sizeof(unsigned));
    auto* a     = static_cast<T*>(da.GetDeviceBuffer());
    auto* b     = static_cast<uint8_t*>(db.GetDeviceBuffer());
    auto* scale = static_cast<T*>(ds.GetDeviceBuffer());
    auto* c     = static_cast<T*>(dc.GetDeviceBuffer());
    std::vector<Arg> descriptors;
    std::vector<Scale> scale_descriptors;
    for(size_t i = 0; i < static_cast<size_t>(g); ++i)
    {
        descriptors.emplace_back(ck_tile::UniversalGemmKernelArgs<1, 1, 0>{{a + i * m * k},
                                                                           {b + i * (k / 2) * n},
                                                                           {},
                                                                           c + i * stride + guard,
                                                                           m,
                                                                           n,
                                                                           k,
                                                                           {k},
                                                                           {n},
                                                                           {},
                                                                           n,
                                                                           1});
        scale_descriptors.push_back({scale + i * n});
    }
    args.ToDevice(descriptors.data());
    scales.ToDevice(scale_descriptors.data());
    ck_tile_hcu_grouped_gemm_launch_v2 launch{};
    launch.struct_size          = sizeof(launch);
    launch.abi_version          = problem.abi_version;
    launch.device_args          = args.GetDeviceBuffer();
    launch.device_scales        = scales.GetDeviceBuffer();
    launch.expected_instance_id = plan.instance_id;
    launch.stream               = stream.value;
    launch.num_cu               = opts.num_cu;
    auto invoke                 = [&] {
        if(plan.use_explicit)
            api_check(ck_tile_hcu_grouped_gemm_run_instance_v2(
                &problem, plan.instance_id, &launch, nullptr));
        else
            api_check(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &launch, nullptr));
    };
    if(opts.contract_tests)
    {
        auto wrong = launch;
        // The negative check calls the default API even for a forced plan.
        // The successor of an explicit ID may be the valid default instance.
        wrong.expected_instance_id = selection.instance_id + 1;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr) !=
           CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INSTANCE_MISMATCH_V1)
            throw std::runtime_error("W4A16 expected_instance_id check failed");
        wrong               = launch;
        wrong.device_scales = nullptr;
        if(ck_tile_hcu_grouped_gemm_run_device_args_v2(&problem, &wrong, nullptr) !=
           CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_INVALID_ARGUMENT_V1)
            throw std::runtime_error("W4A16 missing scale check failed");
    }
    auto init = [&](int rep) {
        init_w4a16<T><<<gpu_init_grid(std::max(na, nb)), 256, 0, stream.value>>>(
            a, b, scale, na, nb, ns, seed + rep, opts.init_method);
        hip_check(hipGetLastError());
    };
    init(0);
    const size_t checks = opts.validation_elements == 0
                              ? elements
                              : std::min(elements, static_cast<size_t>(opts.validation_elements));
    const ck_tile::grouped_gemm_reference::W4A16Shape shape{g, m, n, k, stride, guard};
    auto validate = [&](int rep) {
        if(rep > 0)
            init(rep);
        hip_check(hipMemsetAsync(c, 0xff, dc.GetBufferSize(), stream.value));
        hip_check(
            hipMemsetAsync(errors.GetDeviceBuffer(), 0, errors.GetBufferSize(), stream.value));
        hip_check(
            hipMemsetAsync(redzone.GetDeviceBuffer(), 0, redzone.GetBufferSize(), stream.value));
        invoke();
        if(opts.validate == 1)
        {
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>(checks, 65535));
            ck_tile::grouped_gemm_reference::gpu_check_w4a16_bf16_nn<T>
                <<<blocks, 256, 0, stream.value>>>(
                    a,
                    b,
                    scale,
                    c,
                    shape,
                    checks,
                    static_cast<unsigned long long*>(errors.GetDeviceBuffer()));
            hip_check(hipGetLastError());
        }
        if(guard)
        {
            ck_tile::grouped_gemm_reference::gpu_redzone_kernel<>
                <<<g, 256, 0, stream.value>>>(static_cast<uint16_t*>(dc.GetDeviceBuffer()),
                                              static_cast<unsigned*>(redzone.GetDeviceBuffer()),
                                              g,
                                              stride,
                                              guard,
                                              mn,
                                              0xffffu,
                                              false);
            hip_check(hipGetLastError());
        }
        hip_check(hipStreamSynchronize(stream.value));
        unsigned long long failed = 0;
        unsigned rz               = 0;
        errors.FromDevice(&failed);
        redzone.FromDevice(&rz);
        auto result =
            opts.validate == 2
                ? check_w4_cpu<T>(shape, da, db, ds, dc, checks, seed + rep, opts.init_method)
                : GpuValidateResult{checks, static_cast<size_t>(failed), 0};
        result.redzone_failed = rz;
        return result;
    };
    if(!opts.instance_ids.empty())
    {
        run_instance_ids_batch(
            opts,
            stream.value,
            probe,
            [&](const ResolvedPlan& cp) {
                plan                        = cp;
                launch.expected_instance_id = plan.instance_id;
            },
            invoke,
            invoke,
            [&] { return validate(0); });
    }
    else
    {
        run_capture_check(opts, stream.value, invoke);
        GpuValidateResult result{};
        if(opts.validate)
            result = validate_selected(
                opts, "w4a16_" + opts.output_dtype, opts.validate == 2 ? "cpu" : "gpu", validate);
        const auto perf = run_timing_avg(opts, stream.value, invoke);
        emit_tuning_json(opts, plan, perf, result.checked, result.failed, result.redzone_failed);
    }
    std::cout << "SUMMARY result=PASS" << std::endl;
    return 0;
}
