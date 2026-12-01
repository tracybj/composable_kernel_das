# INT8 NN grouped GEMM integration

## Directory layout

```text
include/ck_tile/ops/gemm/
  grouped_gemm_device_args.h             # public, C-compatible v1 + additive v2 ABI
include/ck_tile/ops/group_gemm/
  dispatch/
    int8_nn_selector.hpp                 # shape-based default rules
    int8_nn_instances.hpp                # named instance metadata
    int8_nn_instances.inc                # instance catalog and launch bindings
    int8_nn_config_registry.hpp          # compiled tile/pipeline configurations
    int8_nn_dispatch.hpp                 # common configuration guards and legacy host adapter
    int8_nn_device_launch.hpp            # allocation-free device-args launch policy
  kernel/
    int8_nn_kernel.hpp                   # retained internal/legacy kernel wrapper
    int8_nn_device_args_kernel.hpp       # reads GemmTransKernelArg without conversion
    int8_nn_tile_partitioner.hpp
  pipeline/
    int8_nn_problem.hpp
    int8_nn_policy.hpp
    int8_nn_matrix_pipeline.hpp
    int8_nn_wave_private_pipeline.hpp
    int8_nn_mmac_pipeline.hpp
  epilogue/
    int8_nn_epilogue.hpp
example_hcu/ck_tile/19_grouped_gemm/
  grouped_gemm_int8_device_args.cpp       # versioned C adapter
  instances/grouped_gemm_int8_nn_device_args.cpp
  grouped_gemm_int8_nn_device_args_provider_sources.txt
  grouped_gemm_device_args_benchmark.cpp  # unified test entry
  grouped_gemm_int8_device_args_benchmark.cpp
  run_grouped_gemm_device_args_cases.py
  int8_nn_optimized/int8_nn_optimized_dispatch.hpp  # compatibility include only
```

No library header includes an example file. The original optimized configuration
registry and mathematical pipelines are reused by both calling paths. Selection
uses architecture and G/M/N/K properties, not model or phase names. No online
autotuning is performed. Retired configuration IDs remain reserved.

## Public compatibility

The original v1 records, `select/query/run_device_args_v1`, host
`ck_tile_hcu_grouped_gemm_workspace_size` and `ck_tile_hcu_grouped_gemm_run`
remain unchanged. v1 supports its existing float-input semantics. INT8 input with
FP32 row/token A[M] and column/channel B[N] scale and BF16/FP16 output is an
additive v2 extension in the same public header:

`D[m,n] = convert_out(float(sum_k(int8(A[m,k]) * int8(B[k,n]))) *
(scale_a[m] * scale_b[n]))`, with an INT32 accumulator and standard BF16 RNE
or FP16 conversion. There is no alpha/beta or auxiliary-D epilogue in this mode.

```text
problem_v2 -> select_device_args_v2 -> query_instance_v2
           -> caller builds GPU GemmTransKernelArg and scale arrays
           -> run_device_args_v2 on the caller stream
```

The nested problem/launch summaries retain v1 layout/version markers; the outer
v2 records and output selection/query records use version 2. Input dtype is
`DATA_TYPE_INT8_V2`, layout NN, output BF16_V1 or FP16_V1, scale mode ROWCOL_V2.
The default selector resolves the existing configuration guards before launch;
`expected_instance_id` validates that selection and is not a forced variant.

GPU `device_args` remains `ck_tile::GemmTransKernelArg[group_count]`, with the
unchanged `UniversalGemmKernelArgs<1,1,0>` payload. The separate GPU
`ck_tile_hcu_grouped_gemm_scales_v2[group_count]` stores two FP32 pointers per
group. There is no descriptor conversion kernel or additional workspace.

The current v2 support contract is gfx936, 1..1024 uniform nonempty groups,
common M/N/K, k_batch=1, NN row-major contiguous strides K/N/N, N and K multiples
of 4, M <= 16*65535, and each of M*K, N*K, M*N <= INT_MAX. Inputs A/B must be 16 B aligned, output 8 B aligned,
scales 4 B aligned. The caller declares all three argument flags and owns the
validity of device descriptors. CK never reads GPU lengths/descriptors back to
the host. Unsupported ragged/empty/capacity summaries are explicitly rejected;
existing v1 and legacy fallback behavior is retained. `policy_disable_flags`
must be zero for the current INT8 extension. The nonpersistent grid does not
use the optional `num_cu` capacity hint.

All descriptor arrays, scale arrays and tensor allocations are caller-owned and
must outlive the supplied stream operations. The run hot path performs no hidden
allocation, descriptor copy or device synchronization. Failed requests return an
error without retrying the computation.

## Downstream build

Keep the existing `ck_tile_hcu_grouped_gemm` CMake target. On gfx936 it links the
new `ck_tile_hcu_grouped_gemm_int8_nn` provider archive and defines
`CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN=1` for the C adapter. The provider
source manifest is `grouped_gemm_int8_nn_device_args_provider_sources.txt`.
Downstream builds must add the adapter TU plus this manifest's provider TU and
use CK's include directory and the existing gfx936 HCU HIP compilation settings.
The public API does not expose templates or require hipBLASLt at run time.

The retained `tile_example_grouped_gemm_int8_fast` target and host example CLI
remain available. Normal delivery/validation uses the unified public-API entry:

```bash
cmake --build build --target tile_example_grouped_gemm_device_args_benchmark -j 8
HIP_VISIBLE_DEVICES=5 build/bin/tile_example_grouped_gemm_device_args_benchmark \
  --dtype=int8 --output-dtype=bf16 --scale=rowcol --layout=NN --backend=ck \
  --groups=4 --m=32 --n=1024 --k=2048 --include-args-build=0 \
  --validate=1 --output-redzone=1 --warmup=10 --samples=40
```

The example uses nonzero input and nonuniform scales for CPU reference checks,
checks output guard regions, exercises rejection contracts, and captures one
compute kernel on a nondefault caller stream. `--validation-elements=0` checks
every output; the default checks 4096 distributed output elements. Validation
copies/CPU work and descriptor construction stay outside GPU event timing.
For this scaled INT8 NN mode `backend=ck` is explicit: the installed hipBLASLt
has no matching fused row/column-scale NN baseline. No unscaled BLAS time is
presented as scaled correctness/performance evidence. Performance-only input
uses zeros, matching the retained INT8 runner; validation uses nonzero inputs.
CSV rows may add `output_dtype` and `scale`; INT8 rows default to backend=ck.

Batch example: use `run_grouped_gemm_device_args_cases.py` with the same benchmark
and `--cases=grouped_gemm_int8_device_args_cases.csv --dtypes=int8`.

The unified benchmark keeps redzones on 256-byte boundaries, including each
group output, so guard regions do not change the original hipMalloc alignment.
CSV rows may set `launches_per_sample` (the examples use 20) to reduce
single-launch timing jitter. Correctness validation is outside event timing.
