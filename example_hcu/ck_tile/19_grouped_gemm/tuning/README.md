# CK Grouped GEMM Offline Tuning & Playback Guide

本目录提供面向 `composable_kernel-das` 全部 4 类集成算子（`w16a16_nn`、`w16a16_nt`、`w8a8_int8_nn`、`w8a8_int8_nt`，覆盖 `fp16` / `bf16` / `int8->bf16` / `int8->fp16`）的离线 Candidate 枚举、安全性/正确性探测、两阶段性能 Tuning，以及 Benchmark 查表回放框架。

---

## 1. 编译构建（gfx936 / `ck_yyc` 容器内）

进入包含 `aicc` / `cmake` / `ninja` 的容器环境（例如 `docker exec -it ck_yyc bash`），在源码树之外新建构建目录并编译 `tile_example_grouped_gemm_benchmark` 及 C/C++ 测试目标：

```bash
export HIP_CLANG_INCLUDE_PATH=$(/opt/dtk/bin/aicc -print-resource-dir)/include

cmake -S /root/workspace/yyc/GroupGemm/release/composable_kernel-das \
      -B /root/workspace/yyc/GroupGemm/release/build_release_tuning \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/opt/dtk/bin/aicc \
      -DBUILD_EXAMPLE=ON \
      -DUSE_BITINT_EXTENSION=ON \
      -DGPU_TARGETS=gfx936 \
      -DCK_GROUPED_GEMM_HIPBLASLT_ROOT=/root/workspace/common/hipblaslt-install

cmake --build /root/workspace/yyc/GroupGemm/release/build_release_tuning --target \
      tile_example_grouped_gemm_benchmark \
      tile_example_grouped_gemm_device_args_c_header_smoke \
      tile_example_grouped_gemm_device_args_query_test \
      tile_example_grouped_gemm_device_args_smoke \
      -j32
```

运行 CTest 验证：

```bash
ctest --test-dir /root/workspace/yyc/GroupGemm/release/build_release_tuning \
      -R "tile_example_grouped_gemm_device_args_(query_test|smoke)" \
      --output-on-failure
```

---

## 2. 如何运行 Offline Tuning

调优入口脚本为 [tune_ck_grouped_gemm.py](tune_ck_grouped_gemm.py)，默认读取同目录下的 [shapes_1191.csv](shapes_1191.csv)（`ID,M,N,K,G,phase`），每个 `(candidate, shape)` 都在独立子进程中执行：
- **Step A（Enumerate & Probe）**：调用 `--tune-enumerate=1`，通过 `list_candidates_*` 与 `probe_instance_*` 过滤出已编译且满足该 shape 对齐/步长/LDS/32-bit 寻址/非 fallback 约束的实例。
- **Step B（Stage 1 初筛）**：在受支持的候选上运行快速 timing（默认 `--screen-warmup=3 --screen-repeat=5`）并执行 CPU 参考精度 + Output Redzone sentinel 校验。
- **Step C（Stage 2 精测）**：取 Stage 1 最优 `Top-K`（默认 `--top-k=5`）外加当前默认 Selector 实例作为 baseline，以正式次数（默认 `--warmup=10 --repeat=20`）+ HIP Graph capture 检查精测并选出 winner。

### 常用命令示例

1. **单 shape 调试或 dry-run 枚举**

```bash
BENCH=/root/workspace/yyc/GroupGemm/release/build_release_tuning/bin/tile_example_grouped_gemm_benchmark

python3 tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NT \
  --m=2048 --n=4096 --k=2048 --groups=4 \
  --gpu=0 --dry-run --out=/tmp/tune_dry
```

2. **对 1191 个 shape 运行某类算子的完整 Tuning（支持断点续跑与 `--detach` 后台）**

```bash
# W8A8 INT8 NT (输出 bf16)
python3 tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NT \
  --all --gpu=0 --out=./out_int8_nt_bf16 --detach

# W8A8 INT8 NN (输出 bf16)
python3 tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NN \
  --all --gpu=1 --out=./out_int8_nn_bf16 --detach

# W16A16 BF16 NN / NT 与 FP16 NN / NT
python3 tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=bf16 --layout=NN --all --gpu=2 --out=./out_bf16_nn --detach

python3 tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=fp16 --layout=NT --all --gpu=3 --out=./out_fp16_nt --detach
```

3. **多卡分片并行（例如 4 张 GPU 并行跑完 1191 shape）**

```bash
for g in 0 1 2 3; do
  python3 tune_ck_grouped_gemm.py \
    --bench-bin "$BENCH" \
    --dtype=int8 --output-dtype=bf16 --layout=NT \
    --all --gpu=$g --shard="$((g+1))/4" \
    --out="./out_int8_nt_shard$((g+1))" --detach
done
```

4. **按 case ID 或 phase（`prefill` / `decode`）子集运行**

```bash
python3 tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NT \
  --case-ids=1-10,500,900 --phase=all \
  --gpu=0 --out=./out_subset
```

### 产出文件说明（`--out` 目录下）

- `tuning_table.csv`：精简回放查找表，供 Benchmark `--tuning-table=...` 直接加载。字段包含：`case_id,arch,a_dtype,b_dtype,c_dtype,layout,quant_mode,groups,m,n,k,uniform_dense,winner_instance_id,winner_canonical_name,winner_instance_name,winner_avg_ms,winner_tflops,default_instance_id,default_avg_ms,speedup_vs_default,status`。
- `results.csv`：全量汇总报告（含 `total_candidates`、`supported_candidates`、`screen_passed`、`default_canonical_name`、`error` 等诊断列）。
- `cases/<case_id>/`：每个 shape 的中间工件（`enumeration.json`、`stage1_<id>.json`、`stage2_<id>.json`、`result.json`）。重新运行不加 `--force` 会自动跳过已有 `result.json` 的 case。
- `progress.json` / `runner.log`：进度快照与后台日志。

---

## 3. 在 Benchmark 中如何使用产出的 Tuning 文档

`tile_example_grouped_gemm_benchmark` 新增了以下运行模式（且保留原有默认 Selector 测试契约不变）：

1. **按 Tuning 表自动选核并校验回放（推荐）**

```bash
$BENCH --dtype=int8 --output-dtype=bf16 --layout=NT \
  --groups=4 --m=2048 --n=4096 --k=2048 \
  --tuning-table=./out_int8_nt_bf16/tuning_table.csv \
  --tuning-miss=error \
  --warmup=10 --repeat=50 --validate=1
```

- 匹配键为 `(arch, a_dtype, b_dtype, c_dtype, layout, quant_mode, groups, m, n, k, uniform_dense)`。
- 命中后会自动调用 `query_instance` / `probe_instance` 核验 `winner_canonical_name` 与当前构建一致性以及 shape 合法性，再通过 `run_instance_*` 强制下发目标实例。
- `--tuning-miss=fallback`（默认）：若查表未命中或名称/约束失效，打印警告并回落至默认 Selector。
- `--tuning-miss=error`：未命中或校验失败时直接报错退出，适合严格 CI 验收。

2. **配合 `--cases-file` 批量按表评测**

```bash
$BENCH --cases-file=my_cases.txt \
  --tuning-table=./out_int8_nt_bf16/tuning_table.csv \
  --tuning-miss=fallback --warmup=10 --repeat=50
```

3. **手动指定单个实例 ID 或名称**

```bash
$BENCH --dtype=bf16 --layout=NN --groups=8 --m=32 --n=2048 --k=2048 \
  --instance-id=7040 --warmup=10 --repeat=50 --validate=1
```

4. **单独导出某 shape 的可用候选清单**

```bash
$BENCH --dtype=fp16 --layout=NN --groups=4 --m=256 --n=2048 --k=2048 --tune-enumerate=1
```

---

## 4. 文件改动清单

### 修改的文件
1. `include/ck_tile/ops/gemm/grouped_gemm_device_args.h`：保持纯 C11 兼容，新增 `ck_tile_hcu_grouped_gemm_candidate_support_status_v1`、`ck_tile_hcu_grouped_gemm_candidate_probe_v1/v2`、`ck_tile_hcu_grouped_gemm_ext_candidate_probe_v2`，以及 `list_candidates` / `probe_instance` / `run_instance` 三套 C ABI（`_v1`、`_v2`、`_ext_*_v2`）。
2. `example_hcu/ck_tile/19_grouped_gemm/grouped_gemm_device_args.cpp`：实现 W16A16 (`v1`) 仅枚举真实编译实例的 `list_candidates_v1`、逐实例契约与 shape/span 探测的 `probe_instance_v1`，以及强制显式 ID 启动的 `run_instance_v1`。
3. `example_hcu/ck_tile/19_grouped_gemm/instances/w8a8_int8_nn/grouped_gemm_w8a8_int8_nn_device_args.cpp`：新增 `ck_tile_hcu_grouped_gemm_int8_nn_probe_variant`，复用 `Int8NNInspectLaunch` 判断实例在不发生静默 fallback 下是否合法。
4. `example_hcu/ck_tile/19_grouped_gemm/grouped_gemm_w8a8_int8_nn_device_args.cpp`：实现 W8A8 INT8 NN (`v2`) 的 `list_candidates_v2`、`probe_instance_v2` 与 `run_instance_v2`。
5. `example_hcu/ck_tile/19_grouped_gemm/providers/grouped_gemm_w8a8_int8_nt.cu`：基于模板参数 `P` 新增 `ck_tile_w8a8_int8_nt_probe_private`，为所有 Cooperative、WASP（严格按 `is_native` 过滤避免退回 `scalar_fallback`）与 K-Parallel (`_m1`/`_m2`) 实例提供准确约束检查。
6. `example_hcu/ck_tile/19_grouped_gemm/grouped_gemm_w8a8_int8_nt_device_args.cpp`：实现 W8A8 INT8 NT (`ext_v2`) 的 `ext_list_candidates_v2`、`ext_probe_instance_v2` 与 `ext_run_instance_v2`。
7. `example_hcu/ck_tile/19_grouped_gemm/benchmarks/grouped_gemm_benchmark.cpp`：补齐 `fp16/NN` 与 `fp16/NT` 支持，新增 `--tune-enumerate`、`--instance-id`、`--instance-name`、`--tuning-table`、`--tuning-miss`、`--json` 能力。
8. `example_hcu/ck_tile/19_grouped_gemm/tests/grouped_gemm_device_args_c_header_smoke.c`：补充新 C ABI 探测结构体在 `-std=c11 -Wall -Wextra -Werror` 下的编译校验。
9. `example_hcu/ck_tile/19_grouped_gemm/tests/grouped_gemm_device_args_query_test.cpp`：补充 `v1`、`v2`、`ext_v2` 候选枚举、合法/非法/未对齐 shape `probe` 单元测试。
10. `example_hcu/ck_tile/19_grouped_gemm/tests/grouped_gemm_device_args_smoke.cpp`：补充 `run_instance_v1` 的显式下发与 `expected_instance_id` 失配负向测试。

### 新增的文件
1. `example_hcu/ck_tile/19_grouped_gemm/tuning/shapes_1191.csv`：1191 个基准 shape 清单（来自 `blaslt_tuning_tools/shapes_1191.csv`）。
2. `example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py`：隔离工作进程、可断点续跑的两阶段离线调优脚本。
3. `example_hcu/ck_tile/19_grouped_gemm/tuning/README.md`：本使用与改动说明文档。
