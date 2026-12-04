# BF16 NN 五组尺寸的 GPU3 调优与验收

2026 年 12 月 4 日，在物理 GPU 3（gfx936，PCI `0000:77:00.0`）上对照合并分支 `fe672e5` 与优化后的默认路径。五组尺寸均通过三次全输出比对。最终三轮的中位数中，最低的 CK / 冻结最快 BLAS 为 1.010742。

| ID | G × M × N × K | 默认实例 | 原 CK 中位 ms | 新 CK 三轮 ms | 新 CK 中位 ms | CK 吞吐提升 | 冻结最快 BLAS ms | 新比值 | 本批达 1.01 | 两批达 1.01 |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| 0220 | 48 × 256 × 4096 × 1536 | 5006 | 0.633442 | 0.613254 / 0.613402 / 0.613276 | 0.613276 | +3.29% | GroupGEMM 0.623680 | 1.016964 | 3/3 | 6/6 |
| 0619 | 32 × 16 × 1024 × 2048 | 6113 | 0.120629 | 0.112972 / 0.113461 / 0.112992 | 0.112992 | +6.76% | GroupGEMM 0.119240 | 1.055293 | 3/3 | 6/6 |
| 0798 | 64 × 64 × 2048 × 4096 | 5019 | 0.837005 | 0.815737 / 0.815490 / 0.816864 | 0.815737 | +2.61% | GroupGEMM 0.832072 | 1.020024 | 3/3 | 5/6 |
| 1126 | 8 × 16384 × 4096 × 7168 | 7072 | 18.187507 | 18.146323 / 18.034745 / 17.996164 | 18.034745 | +0.85% | Matmul 18.228466 | 1.010742 | 2/3 | 5/6 |
| 1131 | 96 × 1 × 6144 × 7168 | 5008 | 6.449215 | 6.238270 / 6.240158 / 6.239814 | 6.239814 | +3.36% | Matmul 6.463782 | 1.035893 | 3/3 | 6/6 |

新比值为卡 0 冻结的 GroupGEMM、Matmul 较短耗时除以卡 3 的新 CK 中位耗时。CK 吞吐提升用卡 3 同批原 CK 中位耗时除以新中位耗时后减一。逐轮表包含两批全部 30 次配对结果，可据此核对边界附近的波动。0798 在第一批的第二轮为 0.84248805 ms，该轮冻结比值为 0.987636。原始进程中位数为 0.8159464 和 0.8690297 ms，门禁通过，两个值均纳入统计。[全精度结果](results.csv) · [两批逐轮数据](rounds.csv)

## 采用的配置

| ID | 原配置和改动 |
|---|---|
| 0220 | 5006 的 M 方向只有一个 256 行 tile。每组的 16 个 N tile 直接定位，保留 NoSLC 主循环，复用已有 BF16 打包尾声，每次合并写 16 字节。 |
| 0619 | 6113 原先启动 256 个 128 列 tile。80 个 CU 处理完前 240 个后，最后 16 个各拆成两个 64 列 tile。每个尾块内四个 wave 分担 K 并归约，整次计算为一次发射、272 个 CTA。 |
| 0798 | 5019 的 128×128×32 流水计算 64 个有效 M 行。固定 128 个 K 段，为常见连续步长折叠地址计算。四个 wave 释放输入 LDS 后，由覆盖有效行的两个 wave 打包写回。带填充步长走描述符分支。 |
| 1126 | 7072 保留 5 行 × 16 列的遍历分带、跨组相位和 NoSLC。相邻分带交替正向、反向访问 N，使交界处优先使用相同的 B 列，再用 16 字节打包尾声写回。 |
| 1131 | 5008 继续使用单行计算内核，将同一 stream 上的专家分批从 48+48 改为 20+20+20+20+16。每次发射处理的独立权重面板更少，实测总耗时下降。 |

首轮对照覆盖现有 provider 及小范围专门改动。0220 只改 A 缓存、0619 只改直接写回、0798 只减掉无效行矩阵指令均未形成稳定收益。1126 的尾块拆分与若干其他遍历也未取得稳定收益。正式入口使用现有五个 provider，按架构、类型、布局及等长组 G/M/N/K 匹配离线实测配置。指定其他 CU 数、ragged/empty、邻近尺寸沿用相应路径。显式指定 1126 的 swizzle 时采用原实现。

## 测量与精度

1. 两把现有卡 3 锁串行执行。每个进程清理选核和试验开关，检查卡空闲、显存、服务及内核日志。正式跑分使用默认 selector 和 HIP 默认 stream。实际发射核名、网格宽度、block、LDS 由独立的非计时运行采集。
2. 先执行 CPU 参考抽样和输出红区检查。随后用正式 `tile_example_grouped_gemm_device_args_benchmark --backend=both --time=0 --correctness-repeats=3`，在三个输入轮次逐元素对比 CK 与 hipBLASLt。五条的失败数和测试输入上的最大绝对误差均为 0。校验时 hipBLASLt 每组顺序运算，仅用于结果参考。
3. 计时排除 GPU 描述符构建。每个进程预热 10 次，HIP event 记录 3 个样本，每个样本连续调用 20 次完整 Grouped GEMM。取 3 个样本的每次平均耗时的中位数。原版 A 与新版 B 按 ABBA、BAAB、ABBA 各测一轮，每轮同臂的两次进程结果取中值，三个轮值的中位数用于发布。1131 的 5 次 kernel 发射共同计作一次完整运算。
4. 五条在非默认 stream 上检查带填充的 A/B/C 步长和每行及分配区的哨兵。六个实际邻居 0219、0620、0797、1125、1132、1143 的选核和发射与原版逐项对照，均通过三次全输出。ragged/empty 用例保护的 24,576 个填充元素通过三轮检查。主机核对 1,191 条形状属性，仅五组启用新配置，共计 6,005 项检查。

试验中一个长 K 尾部预取候选在 21:20 触发 GPU3 虚拟内存保护故障。整批 `long_locality` 作废，候选淘汰。两次间隔 60 秒的空闲及日志检查通过后，以已验证的旧内核通过三次完整输出复核。表中两批计时、全部最终精度与边界均采于恢复之后。[故障批次记录](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/long_locality/invalidation.json) · [恢复记录](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/recovery_epoch1/status.json)

两批实际发射的五个 gfx936 计算内核，逐项比对设备指令的 SHA-256 均一致。1126 的两批共六轮都快于原 CK，其中五轮达到冻结比值 1.01。额外筛选的两个 CU 波次内块排列分别为 18.212284 和 34.467415 ms，同一批中已选遍历前后两次为 18.037352 和 17.989584 ms。两种排列均予以淘汰。 [候选逐次记录](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/array_locality_1126) · [设备指令指纹](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/shader_hashes.json)

1131 的 HIP Graph 在捕获期间记录到 960、960、960、960、768 个工作组的五次实际发射。运行时的节点查询返回两个类型值为 200 的节点。捕获结束后用哨兵重新填满输出，重放图后验证了全部 589,824 个输出及 3,104 个保护元素，失败数为零。0619 另用三组带符号和不同指数的随机 BF16 输入，全部 524,288 个输出逐一对照 FP64 参考。尾部归约每轮分别有 5、3、6 个 BF16 结果与直接舍入的参考值有差异，三轮均满足正式 benchmark 的 BF16 绝对及相对容差。公开接口查询、C11 头编译、80 项 selector 用例和累加契约检查均通过。 [图捕获及重放](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/bounds_release6/replayed_1131.log) · [随机输入 FP64 对照](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/reduction_accuracy)

## 在原机复现

目录中的重放程序每次创建一个新结果目录，复用已记录指纹的原版与终版可执行文件。以下命令会重新执行五条的精度、两臂三轮及边界检查。

```bash
cd /workspace/bf16_nn_steady_release/gpu3_target101_20261204
python3 -B -u replay.py --with-boundaries
```

只测其中一条可执行 `python3 -B -u replay.py 1126`。计时入口的参数组合为 `--dtype=bf16 --layout=NN --backend=ck --include-args-build=0 --validate=1 --output-redzone=1 --correctness-repeats=1 --time=1 --warmup=10 --samples=3 --launches-per-sample=20`，再传对应的 `--groups --m --n --k`。默认启用已调优配置。`CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_TUNED_SCHEDULES=1` 可重放原 provider 路径。

从源码重建时使用 Release、`/opt/dtk/bin/aicc`、`GPU_TARGETS=gfx936` 及现有 Grouped GEMM provider 构建目标。新配置随当前 provider 编译，使用 `cmake --build <build-dir> --target tile_example_grouped_gemm_device_args_benchmark tile_example_grouped_gemm_benchmark` 即可。配置表可从这里的测量结果重新生成，并逐字节核对。

```bash
cd /workspace/composable_kernel
python3 docs/data/bf16_nn_gpu3_five_20261204/emit_bf16_nn_schedules.py |
  diff - example_hcu/ck_tile/19_grouped_gemm/instances/w16a16_nn/grouped_gemm_bf16_nn_tuned_entries.inc
```

正式 benchmark 二进制 SHA-256 为 `4f014a9644d559d5278e9b85a1d2114f825d91eab593e187a71723920cdc7e8d`。逐进程命令、环境开关、计时、精度和门禁均随原始结果保留。[终版记录](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/prove_release6) · [接口回归](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/bounds_release6) · [构建与冻结数据指纹](/workspace/bf16_nn_steady_release/gpu3_target101_20261204/manifest.json)

[本轮更新后的工作簿](</workspace/bf16_nn_steady_release/gpu3_target101_20261204/groupgemm kernel perf summary_BF16NN_GPU3_5项.xlsx>) 以用户提供的汇总工作簿为底本，在 Bf16_NN 明细和 summary 汇总更新了这五条的 CK 数据，共 25 个单元格。五条的 GroupGEMM、Matmul、最大值与原卡 0 两份冻结 CSV 逐行一致。图中的 CK 值与原工作簿两页来自不同记录，因此原 CK 一列取同卡同批实测。

本轮于北京时间 20:41 开始，21:47:46 完成最后一次 GPU 门禁。两次资格测试使用相同 shader 和两套正式 release 二进制。完整校验和、计时设置及每批起止时间见 [manifest.json](manifest.json)。
