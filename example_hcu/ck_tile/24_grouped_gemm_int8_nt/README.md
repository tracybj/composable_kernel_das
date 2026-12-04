# INT8 NT grouped GEMM

Each expert computes `C[M_e,N] = A[M_e,K] × B[N,K]ᵀ` from signed INT8 inputs.
The standalone device-args example fuses FP32 activation and weight scales
into the epilogue and writes BF16 or FP16. Expert weights can be prepared once
and reused across calls.

The v158 release on card 7 passed numerical validation and reached the frozen
BLASLt workbook target on all 1191 shapes for both scaled outputs. See the
[implementation and acceptance report](docs/CURRENT_INT8_NT_STATUS_AND_FLOW.md),
[scale contract](docs/INT8_SCALE_OUTPUT.md), and
[full benchmark CSV](docs/benchmark/v158/results.csv).

The [v121 INT8 × INT8 → INT32 archive](docs/benchmark/v121_int32/README.md)
records the original 1178-shape NT regression without scales.

## Source layout

| Location | Responsibility |
| --- | --- |
| [instances.cpp](instances.cpp) | Raw INT8 provider entry used by `19_grouped_gemm`. |
| [instances/](instances/) | Selectors, route definitions, and kernel instance types. |
| [providers/](providers/) | HIP launchers for scaled GEMM. |
| [kernels/](kernels/) | INT8 NT kernels, cooperative and WASP main loops, epilogues, and problem definitions. |
| [grouped_gemm_int8_nt_device_args.cpp](grouped_gemm_int8_nt_device_args.cpp) | Standalone generalized v2 and compatibility INT8-NT selection, query, workspace, and launch. |
| [grouped_gemm_int8_nt_device_args_provider_sources.txt](grouped_gemm_int8_nt_device_args_provider_sources.txt) | Providers linked by the standalone device-args target. |
| [grouped_int8_nt_cached_api.cpp](grouped_int8_nt_cached_api.cpp) | Cached weights lifecycle & plan management API implementation. |
| [include/](include/) | Public & internal headers for generalized v2 device-args, cached weights, scaling, and K-parallel args. |
| [benchmarks/](benchmarks/) | Reproduction scripts, benchmark bridges, and frozen input data. |
| [tests/](tests/) | Selector, numerical, and lifecycle checks. |
| [tuning/](tuning/) | Candidates compiled only with `CK_INT8_CACHED_TUNING=ON`. |

## Standalone scaled device-args API

Link `ck_tile_hcu_grouped_gemm_int8_nt_device_args` and include
[grouped_gemm_int8_nt_device_args.h](include/grouped_gemm_int8_nt_device_args.h)
(alongside public header `include/ck_tile/ops/gemm/grouped_gemm_device_args.h`).
The API preserves v1's execution sequence without modifying v1 structs:

```text
populate problem -> select -> query / workspace_size -> build GPU GemmTransKernelArg & scale arrays -> run
```

The header exposes both the generalized versioned v2 surface and the historical
INT8-NT compatibility wrappers:

- **Generalized v2 entry points**:
  `ck_tile_hcu_grouped_gemm_select_device_args_v2`,
  `ck_tile_hcu_grouped_gemm_query_instance_v2`,
  `ck_tile_hcu_grouped_gemm_workspace_size_v2`,
  `ck_tile_hcu_grouped_gemm_run_device_args_v2`, and
  `ck_tile_hcu_grouped_gemm_device_args_size_v2`.
- **Historical INT8-NT compatibility wrappers**:
  `ck_tile_hcu_grouped_gemm_select_int8_nt_device_args_v2`,
  `ck_tile_hcu_grouped_gemm_query_int8_nt_instance_v2`,
  `ck_tile_hcu_grouped_gemm_run_int8_nt_device_args_v2`,
  `ck_tile_hcu_grouped_gemm_int8_nt_device_args_size_v2`, and
  `ck_tile_hcu_grouped_gemm_pack_int8_nt_weights_v2` (always returns
  `CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1`).

### Execution & parameter contract

1. **Problem summary**: Populate `ck_tile_hcu_grouped_gemm_problem_v2` with
   `a_data_type`, `b_data_type`, `c_data_type`, `layout`, `quant_mode`,
   `group_size`, `group_count`, `k_batch`, host-visible `m`/`n`/`k` dimension
   summaries (`COMMON_V1` or `DEVICE_LENGTHS_WITH_CAPACITY_V1` for `m`),
   `max_m`, and max strides. The selector detects `gfx936`, never reads GPU
   group lengths, and rejects unsupported types (`INT4`, `FP8`, `FP16`/`BF16`
   inputs), layouts (`NN`, `TN`), quant modes (`NONE`, `TENSORWISE`,
   `GROUPWISE_K`), `k_batch != 1`, or `PACKED_B_AVAILABLE_V2` with
   `CK_TILE_HCU_GROUPED_GEMM_DEVICE_ARGS_UNSUPPORTED_V1` prior to launch.
2. **Query & raw B contract**: Query the selected ID to inspect architecture,
   A/B/C dtype masks, layout mask, quant mode mask, `contract_flags`, and
   `workspace_bytes` (`0` for current INT8 NT kernels). Bind original row-major
   `[N,K]` B weights with actual row stride and keep caller-owned buffers alive
   through stream completion.
3. **GPU arguments & scales**: Build caller-owned `ck_tile::GemmTransKernelArg`
   elements (`ck_tile_hcu_grouped_gemm_device_args_size_v2()`) and matching
   `ck_tile_hcu_grouped_gemm_int8_scale_v2` FP32 scale records on GPU. A, B, and
   C pointers for nonempty groups must be 16-byte aligned; A/B strides must be
   multiples of 16 and C strides multiples of 4. Set `k_batch=1`. Scale stride `0`
   selects scalar and `1` selects per-row A / per-column B; a null pointer uses
   unit scale. `device_quant_args` is reserved for future groupwise/4-bit modes
   and must be `NULL` here.
4. **Launch on caller stream**: Call `ck_tile_hcu_grouped_gemm_run_device_args_v2`
   with caller `stream`, `num_cu=0`, `workspace_bytes=0`, and
   `expected_instance_id` for instance consistency verification (not arbitrary
   override). The hot path performs zero implicit allocations, zero device
   syncs, and zero GPU length readbacks. Errors return standard v1 status codes
   immediately without masking failures or auto-retrying.

### Downstream build & integration contract

Downstream integrations linking Example 24's device-args library directly must
include the sources, definitions, and compiler flags below:

- **Target / sources**:
  - Header include paths: `include/`, `library/include/`,
    `example_hcu/ck_tile/24_grouped_gemm_int8_nt/include/`.
  - Host API source: `example_hcu/ck_tile/24_grouped_gemm_int8_nt/grouped_gemm_int8_nt_device_args.cpp`.
  - HIP provider sources listed in
    [grouped_gemm_int8_nt_device_args_provider_sources.txt](grouped_gemm_int8_nt_device_args_provider_sources.txt)
    (`providers/grouped_gemm_int8_nt_scaled.cu`).
- **Required compile definitions**:
  `CK_ENABLE_INT8`, `CK_EXPERIMENTAL_BIT_INT_EXTENSION`
  (plus `CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NT` when integrating into
  Example 19's raw INT8 dispatcher on `gfx936`).
- **Required HIP / LLVM codegen flags (`-xhip --offload-arch=gfx936`, C++17)**:
  `-fno-offload-uniform-block`, `-mllvm --lsr-drop-solution=1`,
  `-mllvm -enable-post-misched=0`, `-mllvm -amdgpu-early-inline-all=true`,
  `-mllvm -support-768-vgprs=true`, `-fno-gpu-rdc`.

## Build and reproduce

Set `E` to the absolute path of this example in the `ck_yyc` container.

```bash
B="$E/build/device_args"
cmake -S "$E" -B "$B" -DCMAKE_CXX_COMPILER=/opt/dtk/bin/aicc \
    -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx936
cmake --build "$B" --target tile_example_grouped_gemm_int8_nt_device_args \
    tile_example_grouped_gemm_int8_nt_device_args_c_header_smoke -j 4

export HIP_VISIBLE_DEVICES=7 CUDA_VISIBLE_DEVICES=7 DTK_VISIBLE_DEVICES=7
ctest --test-dir "$B" -R int8_nt_device_args --output-on-failure
"$B/tile_example_grouped_gemm_int8_nt_device_args" \
    --api=v2 --dtype=int8_bf16 --m=16384 --n=1536 --k=2048 --groups=4 \
    --warmup=10 --samples=3 --gemm-repeat=50
```

The standalone benchmark defaults to the generalized `--api=v2` ABI (use
`--api=int8_nt_v2` to exercise the historical wrapper), runs full contract and
rejection tests under `--validate=1`, and verifies every output element and guard.
By default, its HIP event times cover the GEMM including the scaled epilogue.
Add `--include-args-build=1` to time the GPU argument builder as well.

## Scaled cached-weight API

Both Example 24 APIs write BF16 or FP16. Cached plans are created through
`ck_tile_int8_nt_cached_plan_create_v2`. Null scale pointers use unit scales.
Offline tuning is available with `CK_INT8_CACHED_TUNING=ON`. The original
INT32 baseline is archived on the experiment branch.

```bash
B="$E/build/cached"
python3 "$E/build_and_manifest.py" --build "$B" --jobs 2

export HIP_VISIBLE_DEVICES=7 CUDA_VISIBLE_DEVICES=7 DTK_VISIBLE_DEVICES=7
export CK_INT8_CACHED_BUILD="$B"
export CK_INT8_TEST_VERSION=v176
export CK_INT8_CACHED_BENCH_LIB="$B/libck_tile_int8_nt_cached_benchmark.so"
export LD_LIBRARY_PATH="$B:/opt/dtk/lib:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:${LD_LIBRARY_PATH:-}"
GATES="$E/results/max_all_${CK_INT8_TEST_VERSION}_gates"
mkdir -p "$GATES"
export CK_INT8_K_LIFETIME_OUTPUT="$GATES/k_parallel_lifetime.json"
ulimit -c 0
python3 "$E/tests/test_acceptance_host.py"
python3 "$E/tests/test_scaled_api.py" --output "$GATES/scaled_validation.json"
python3 "$E/tests/test_scaled_epilogue.py" --paired --output "$GATES/epilogue_validation.json"
python3 "$E/tests/test_cached_api.py"
python3 "$E/tests/test_lifetime.py"
python3 "$E/tests/test_k_parallel_lifetime.py"
python3 "$E/benchmarks/run_scaled.py" --output "$GATES/scaled_run"
```

The scaled runner times one formal round, with 10 warmups and 50 repetitions per
sample. The reported time is the median of three samples. Weight preparation is
recorded separately. Throughput counts two operations per INT8 multiply-accumulate.
Use a new output directory for each run.

The combined CSV records the planned route and pipeline separately for BF16
and FP16. `legacy_instance` identifies the selected instance when its route is
0. For other routes, `legacy_fallback_instance` reports the compatibility ID
from the plan. Pipeline fields describe the plan selection. An individual
kernel may use a generic epilogue when its vector-store conditions fail.

The [raw INT32 case list](benchmarks/data/cases_int8_nt_1178.csv) can also be
used with the [CSV driver from example 19](../19_grouped_gemm/run_grouped_gemm_device_args_cases.py).

The full 1191-shape Python run additionally uses randomized operands and the
frozen BLASLt target for each shape.

Historical reports and probes are available in the
[v158 source snapshot](https://github.com/tracybj/composable_kernel_das/tree/aed28615896065b68b602a1bb9ccbfcce03f362c/example_hcu/ck_tile/24_grouped_gemm_int8_nt)
and the [experiment branch](https://github.com/tracybj/composable_kernel_das/tree/exp/int8_nt/example_hcu/ck_tile/24_grouped_gemm_int8_nt).
