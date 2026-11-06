# INT8 NN grouped GEMM

The existing `tile_example_grouped_gemm` and
`tile_example_grouped_gemm_int8_fast` targets enable this path automatically for
the default INT8 example configuration. No generated standalone example or
external hipBLASLt installation is required for normal builds.

## Build and run

From the repository root, using the installed HCU HIP toolchain:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/dtk/bin/aicc -DCMAKE_PREFIX_PATH=/opt/dtk \
  -DGPU_TARGETS=gfx936 -DBUILD_DEV=ON -DBUILD_EXAMPLE=ON -DBUILD_TEST=OFF
cmake --build build --target tile_example_grouped_gemm_int8_fast -j 2

HIP_VISIBLE_DEVICES=5 build/bin/tile_example_grouped_gemm_int8_fast \
  -prec=int8 -a_layout=R -b_layout=R -group_count=4 \
  -Ms=1,1,1,1 -Ns=1536,1536,1536,1536 -Ks=2048,2048,2048,2048 \
  -stride_As=2048,2048,2048,2048 -stride_Bs=1536,1536,1536,1536 \
  -stride_Cs=1536,1536,1536,1536 -warmup=10 -repeat=30 -validate=1

HIP_VISIBLE_DEVICES=5 ctest --test-dir build \
  -R 'tile_example_grouped_gemm_int8_(nn_optimized|nn_tail_fallback|nt)_cpu' \
  --output-on-failure
```

The all-dtype target can instead be built with
`cmake --build build --target tile_example_grouped_gemm -j 2`. Both targets use
the same `instances/grouped_gemm_int8.cpp`. GPU 5 is the device used by this
workspace; choose an available device when reproducing elsewhere.

`-validate=1` runs the native CK CPU reference and compares every logical INT32
output exactly. With `-repeat=0`, one correctness launch runs without reporting
a benchmark time. For integer GEMM, the existing CLI's `TFlops` label represents
TOPS: `2 * sum(Mg * Ng * Kg) / (milliseconds * 1e9)`.

## Selection and data flow


The path requires gfx936, INT8 A/B, INT32 accumulation/output, NN row-major A/B/C,
PassThrough epilogue, no D tensors, homogeneous groups, k_batch=1, contiguous
strides (K/N/N), aligned A/B pointers and a validated `(G,M,N,K)` table entry.
The current table has 1178 entries. A table value of 255 retains the legacy
path (0 current entries). Former long-K protection is removed only
for cases with stable measured gains and default-path correctness proof.
Other shapes, strides and layouts fall back.

## Current implementation organization

Selection is the validated static (G,M,N,K) table; no online autotuning is
performed in ordinary dispatch. Variant IDs remain stable and deleted IDs are
reserved. Only INT8 NN is affected by this organization.

* `int8_nn_prefetch_pipeline.hpp`: packed-B, scalar-B, deep register prefetch,
  vector global loads and double-LDS policies. Device class names, tile
  parameters and device bodies stay separate because B transpose, load width
  and K scheduling differ.
* `int8_nn_types.hpp`: shared descriptors and host upload/grid launcher.
* `int8_nn_matrix_pipeline.hpp`: native INT8 MMAC and matrix-read Direct-to-LDS,
  with validated two-slot and parameterized V7 prefill scheduling.
* `int8_nn_splitk_pipeline.hpp`: K partitioning and its exact INT32 reduction.
* `int8_nn_mmac_pipeline.hpp`: original MMAC path and alignment fallback.

Unused INT8 WASP, dot4, prepacked-B, direct-register, packed-B-only and fast
prefill implementation files and their explicit diagnostic entries were
removed. The shared BF16/FP16/FP8 WASP and V7 implementations were not modified.

The old separate scalar/deep/vector/double-LDS headers were folded into the
prefetch header. The cleanup verifies instruction bytes for every retained GPU function
in both original CMake targets; detailed proof is in
`data/pipeline_experiments/main_pipeline_cleanup_gpu_audit.json` and the
complete multi-bundle audit
`data/pipeline_experiments/main_pipeline_cleanup_all_bundle_audit.json`.

## Validation and measurement

Build the original targets with `scripts/build_final.py`; the optional complete
GPU reference is enabled with CK_TILE_GROUPED_GEMM_INT8_GPU_REFERENCE=ON and
CK_GROUPED_GEMM_HIPBLASLT_ROOT. The CK kernel still performs the GEMM.
CK_INT8_GPU_VALIDATE=1 and -validate=1 compare every INT32 output. Independent
CPU checks use CK_INT8_CPU_CROSSCHECK=1. Descriptor upload, initialization and
reference/verification are outside reported kernel time.

The fixed production table contains 38 configurations. CK_INT8_NN_EXPERIMENT
can select one of these existing configuration names for comparison; unknown
or retired names fail explicitly. Online/offline autotuners, MMAC calibration,
old prefill probes and unvalidated compact-decode probes were removed from
the current source. Historical measurement binaries and logs remain intact.
Only the INT8 fast target is rebuilt for this final production-only cleanup.
Detailed instruction/route evidence is in
`data/pipeline_experiments/main_int8_nn_production_cleanup_audit.json`.

All 306 current prefill shapes now use the matrix template; the old prefill-only header and variant 38 were retired after measured replacement.

The selected prefill writeback modes share the same matrix GEMM data flow: the preserved 2-fragment path and the validated 4-fragment XOR scratch layout. Refinement evidence is in `data/pipeline_experiments/prefill_refinement_adoption_audit.json`.

Selected long-K configurations share this same matrix template. They use validated full-tile Direct-to-LDS addressing and, where beneficial, split the MMAC burst around future LDS reads. The original default schedule and short-K writeback paths are retained. Evidence: `data/pipeline_experiments/prefill_longk_adoption_audit.json`.

V32 unifies 4-phase 2-bank Ring4Deep Direct-to-LDS + direct global C writeback (`Int8NNMatrixPipeline` with M-band and N-band L2 tiling), `BK=64` 4-slot Direct-to-LDS decode (`Int8NNDecodeMatrix64Pipeline`), and zero-barrier wave-private Direct-to-LDS + intra-WG LSU decode (`Int8NNWavePrivateLsuPipeline`) inside `int8_nn_matrix_pipeline.hpp`. Evidence: `data/pipeline_experiments/v32_adoption_audit.json`.
