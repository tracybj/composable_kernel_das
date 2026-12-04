# BF16 NN Grouped GEMM：Prefill + Decode 二合一稳态版（`exp/bf16_nn`）

[BF16 NN Prefill 与 Decode 优化设计原理](优化设计原理.md)涵盖地址预计算、流水时序、编译资源、写回和尾波调度，并给出三张历史 Decode 流水图的适用范围。

本分支为基于 `a5d87f92` 的 **Prefill + Decode 二合一生产稳态源码版本**（仅含核心源码、实例提供者、单测与本轻量复现说明；实验原型与全量对比总表 `.xlsx` 不纳入 Git 仓库）。

## 1. 默认路由与稳态实例族（零环境变量）

在 `gfx936` + `BF16` + `NN` + `common M/N/K`（非 ragged、无空 group）下，调用 `ck_tile_hcu_grouped_gemm_select_device_args_v1` 或 `tile_example_grouped_gemm_device_args_benchmark --dtype=bf16 --layout=NN` **无需任何额外环境变量**即可自动按 `M` 区间进入最优稳态内核：

- **Decode 区间（`M <= 256`）**：
  - Cooperative / Direct / Shared Decode 系列（`6012..6035`、`6003` 八级独立流水、`6110` Split-K4、`6113` Coop-K32-D4-SLCB、`6114` M128N256K16-W8）；
  - V7 small-M 与 tail/noslc 系列（`5000..5019`）。
- **Prefill 区间（`M > 256`）**：
  - `7040` / `7041`：`v7.nn_b.uniform_d2l.256x256x16.swizzle(.noslc)`（运行时 2D Tile Swizzle + 基于算子属性的 A-SLC/NoSLC 规则）；
  - `7050` / `7051`：`v7.nn_b.wasp_k64.256x256x64(.slc)`（超长 K `>= 8192` 的 768 线程 DepthU=64 异步双缓冲流水）；
  - `7070`：`v7.nn_b.uniform_d2l.256x256x16.packed_tail`（短 Kpacked LDS epilogue + 128×256 tail-wave 拆分）；
  - `7072`：`v7.nn_b.uniform_d2l.256x256x16.swizzle.noslc.wave_aligned`（wave 对齐 strip 相位旋转）。
  - 注：零环境变量时仅保留既有 `p2_fc2_nn` 默认规则（`G=8, M in [2049,2221], N=2048, K=7168` 默认走 `1002`），其余常见 Prefill 直接默认启用 V7 NN 稳态路由；如设置 `CK_TILE_GROUPED_GEMM_ENABLE_BF16_V7_NN=1` 则强制全走 V7 NN。

### 可选回退 / 调试开关

| 环境变量 | 作用（设为 `1` 时生效） |
|---|---|
| `CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN=1` | 显式关闭 Prefill 默认 V7 NN 路由 |
| `CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_SWIZZLE=1` | 关闭 `7040/7041` 2D Swizzle（退回 `5000/5002`） |
| `CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_WASP_K64=1` | 关闭 `7050/7051` DepthU=64 WASP 路线 |
| `CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_PACKED_TAIL=1` | 关闭 `7070` Packed Tail |
| `CK_TILE_GROUPED_GEMM_DISABLE_BF16_V7_NN_WAVE_ALIGNED=1` | 关闭 `7072` Wave-Aligned Swizzle |

## 2. 构建方法

```bash
export PATH="/opt/dtk/bin:/opt/dtk/hip/bin:$PATH"
export LD_LIBRARY_PATH="/opt/dtk/hip/lib:${LD_LIBRARY_PATH:-}"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/dtk/bin/aicc \
  '-DGPU_TARGETS=gfx936;gfx938' \
  '-DCMAKE_PREFIX_PATH=/opt/dtk;/opt/dtk/llvm;/opt/dtk/hip'

cmake --build build -j16 --target \
  tile_example_grouped_gemm_device_args_benchmark \
  tile_example_grouped_gemm_device_args_query_test \
  tile_example_grouped_gemm_c_api_smoke \
  tile_example_grouped_gemm_selector_test \
  tile_example_grouped_gemm_v7_swizzle_selector_test \
  tile_example_grouped_gemm_v7_wasp_selector_test \
  tile_example_grouped_gemm_v7_remaining_pair_selector_test
```

## 3. 轻量复现测试命令

### CPU 选核与 C ABI 契约单测（无需 GPU）

```bash
./build/bin/tile_example_grouped_gemm_selector_test
./build/bin/tile_example_grouped_gemm_v7_swizzle_selector_test
./build/bin/tile_example_grouped_gemm_v7_wasp_selector_test
./build/bin/tile_example_grouped_gemm_v7_remaining_pair_selector_test
./build/bin/tile_example_grouped_gemm_device_args_query_test
```

### GPU 精度与性能基准复现（以物理 GPU 4 为例，零环境变量）

```bash
ulimit -c 0
HIP_VISIBLE_DEVICES=4 CUDA_VISIBLE_DEVICES=4 ./build/bin/tile_example_grouped_gemm_c_api_smoke

# Prefill 抽检示例（如 ID 97 -> 7070, ID 286 -> 7040, ID 1126 -> 7072, ID 1178 -> 7050）
HIP_VISIBLE_DEVICES=4 CUDA_VISIBLE_DEVICES=4 ./build/bin/tile_example_grouped_gemm_device_args_benchmark \
  --dtype=bf16 --layout=NN --backend=both --blas-lib=/your/path/libhipblaslt.so \
  --groups=4 --m=2048 --n=2048 --k=768 \
  --validate=1 --output-redzone=1 --correctness-repeats=3 \
  --time=1 --warmup=10 --samples=30 --include-args-build=0

# Decode 抽检示例（如 ID 33 -> 6022, ID 621 -> 6025, ID 1185 -> 6110）
HIP_VISIBLE_DEVICES=4 CUDA_VISIBLE_DEVICES=4 ./build/bin/tile_example_grouped_gemm_device_args_benchmark \
  --dtype=bf16 --layout=NN --backend=both --blas-lib=/your/path/libhipblaslt.so \
  --groups=32 --m=16 --n=1024 --k=2048 \
  --validate=1 --output-redzone=1 --correctness-repeats=3 \
  --time=1 --warmup=10 --samples=30 --include-args-build=0
```

## 4. 目录结构说明

- **核心实现**：`include/ck_tile/ops/gemm/{grouped_gemm_selector.hpp,grouped_gemm_device_args.h,grouped_gemm_bw_family_selected.hpp}`、`include/ck_tile/ops/gemm/pipeline/`、`example_hcu/ck_tile/19_grouped_gemm/{grouped_gemm_device_args.cpp,instances/,bf16_nn_decode/}`。
- **独立 1,193 条对比总表**：按规范放在代码仓库之外的工作区目录 `/workspace/bf16_nn_steady_release/BF16_NN_GroupGEMM_Matmul_1193_对比.xlsx`，不随代码提交到 Git。
