# BF16 NN 五条尺寸的 1.02 复核

在集成分支的本地版本 `f1bab84` 上继续调优。物理卡 3 运行 CK，物理卡 0 的两份冻结表提供 GroupGEMM 和 Matmul 基线。表中 R 为冻结最快 BLAS 耗时除以同一尺寸的新 CK 中位耗时。

| ID | G × M × N × K | 默认实例 | 同批旧 CK 中位 ms | 终版 CK 三轮 ms | 终版中位 ms | 对旧 CK 的吞吐增益 | 冻结最快 BLAS ms | R | 三轮 > 1.02 |
|---|---|---:|---:|---|---:|---:|---|---:|---:|
| 0220 | 48 × 256 × 4096 × 1536 | 5006 | 0.614360 | 0.602963 / 0.603539 / 0.603116 | 0.603116 | +1.86% | GroupGEMM 0.623680 | 1.034095 | 3/3 |
| 0619 | 32 × 16 × 1024 × 2048 | 6113 | — | 0.113216 / 0.112566 / 0.113258 | 0.113216 | 沿用 | GroupGEMM 0.119240 | 1.053204 | 3/3 |
| 0798 | 64 × 64 × 2048 × 4096 | 5019 | 0.815681 | 0.812881 / 0.810957 / 0.813329 | 0.812881 | +0.34% | GroupGEMM 0.832072 | 1.023608 | 3/3 |
| 1126 | 8 × 16384 × 4096 × 7168 | 7072 | 17.997459 | 18.023770 / 18.029881 / 17.995438 | 18.023770 | 沿用 | Matmul 18.228466 | 1.011357 | 0/3 |
| 1131 | 96 × 1 × 6144 × 7168 | 5008 | — | 6.234560 / 6.234043 / 6.236155 | 6.234560 | 沿用 | Matmul 6.463782 | 1.036766 | 3/3 |

0220 和 0798 的 A/B 两臂使用同一卡、同一公开 device-args 入口和默认 selector。每个进程预热 10 次，取 3 组、每组 20 次连续发射的平均耗时，再取三组中位数。三个独立轮次采用 ABBA、BAAB、ABBA，每臂两个进程的中位数作为轮值。表中的增益由同批新旧耗时中位数计算。0619 和 1131 各做三次独立新进程复核。1126 的两臂都走已采用的蛇形遍历，用于检查重编后的性能复现性。[完整结果与波动](results.csv) · [各轮原始进程值](rounds.csv)

## 两项采用的写回优化

- 0220 每个 CTA 负责 256×256 输出，保留四槽 LDS 和原 K16 流水。调换 BF16 MMAC 的两个片段操作数，同一个 wave 的相邻 lane 得到相邻输出列。完成 FP32 累加后按原规则舍入 BF16，直接从寄存器写输出，省去原先写 LDS、读回、重排和等待的尾声。K 归约顺序和公共布局一致。

- 0798 保留 128×128×32 流水和连续步长优化。四个 wave 完成输入阶段，覆盖有效 64 行的两个 wave 使用同样的寄存器直写。带填充的 A、B、C 步长使用原有描述符计算。四个 wave 全部分摊有效行的对照要 0.848–0.850 ms，比原分工慢。

两项配置沿用属性表匹配架构、类型、布局、provider 和 G/M/N/K。设置 `CK_TILE_GROUPED_GEMM_BF16_NN_USE_PREVIOUS_SCHEDULE=1` 可以回退到上一个正式版本的打包写回。更早版本的回退开关 `CK_TILE_GROUPED_GEMM_DISABLE_BF16_NN_TUNED_SCHEDULES=1` 仍可用。

## 1126 的筛选与取舍

保留 256×256×16、NoSLC、5 行 × 16 列分带、相邻分带逆序访问 N 和原 BF16 打包尾声。要让 CK 吞吐超过冻结 Matmul 的 1.02 倍，耗时须低于 17.871045 ms。改变 K 收尾、合并同步、重排 CTA 或 wave 负责的输出、改变缓存索引、持续驻留 CTA，以及两片同时写回。这些候选的计时均高于该门槛。将相邻两段 K 合用一个 CTA 屏障，同时改为每两段等待全部已发出的 VMEM 请求完成，实测 25.61–29.31 ms。保留原来允许访存在途的调度。关闭 A 硬件缓存地址轮转的单臂对照为 32.09 ms。

将 A 的四条 64 位 LDS 读合并为两条跨步双读，沿用原 B 读取。三轮同批旧 CK 为 17.998869 / 18.015526 / 18.226018 ms，候选为 18.095717 / 17.998466 / 18.115936 ms，候选赢 2/3 轮。中位耗时由 18.015526 变为 18.095717 ms。该候选仅保存在实验目录。[各候选初筛及同批对照](screening.csv)

### 1126 的硬件计数

| 版本 | 稳态发射的读取量 KiB | L2 命中率 | LDS 指令 | MMAC 指令 | XCompute 文件 |
|---|---:|---:|---:|---:|---|
| 当前正式 | 7996360.0 | 86.0% | 238026752 | 939524096 | [矩阵核 .perf](/workspace/bf16_nn_steady_release/gpu3_target102_20261204/profile_1126/current_sections/1581197_tile_example_grouped_gemm_device_args_benchmark.perf) |
| 合并 A 读取 | 7974713.0 | 86.0% | 179306496 | 939524096 | [矩阵核 .perf](/workspace/bf16_nn_steady_release/gpu3_target102_20261204/profile_1126/paired_a_read_sections/1581338_tile_example_grouped_gemm_device_args_benchmark.perf) |

在 XCompute 的 `instruction_statistics` 查看 `SQ_INSTS_LDS` 与 `SQ_INSTS_MMOP`。两份文件均定位到 dispatch 8，矩阵核名含 `DensePackedKernel`。两臂的 MMAC 数一致，合并 A 读取后 LDS 指令减少 24.67%，稳态显存读取量仅减少 0.27%，L2 命中均为 86%。读取量和 L2 命中来自另一次关闭 replay 的预热后最后一个 dispatch 19。正式耗时取自关闭 profiler 的交错测试。[计数、发射号和文件指纹](manifest.json)

## 精度、接口和可复现性

终版五条均按正式 benchmark 三次全输出逐元素比较 CK 与 BLAS，并检查两边输出红区。0220 和 0798 另测带填充的三种步长、非默认 stream、图捕获和公开契约。219、221、797、799 的默认实例及网格与上版相同，均通过三次全输出。CPU 逐条核对 1191 条属性路由，命中原有五组，80 项 selector 用例、累加契约及 C11 头检查通过。私有构建重编 Ninja 依赖图中受影响的 8 个翻译单元，并重建静态库、正式 benchmark 和边界校验程序。[构建、精度与门禁指纹](manifest.json)

本机重放时，先进入归档目录。下列命令会获取卡 3 的两把既有锁，核对 PCI 地址、空闲状态和内核日志，并将新结果写入独立目录。

```bash
cd /workspace/bf16_nn_steady_release/gpu3_target102_20261204
python3 -B -u replay102.py release_all 220 798 1126
```

如从源码新建 Release，可使用项目的 gfx936 构建配置生成 `tile_example_grouped_gemm_device_args_benchmark`。复用已有 GPU 3 门禁后，单次 1126 正式计时的参数如下。其它两条分别代入上表的 G、M、N 和 K。

```bash
./bin/tile_example_grouped_gemm_device_args_benchmark --dtype=bf16 --layout=NN --groups=8 --m=16384 --n=4096 --k=7168 --backend=ck --include-args-build=0 --validate=1 --output-redzone=1 --correctness-repeats=1 --time=1 --warmup=10 --samples=3 --launches-per-sample=20
```

本机 Excel 以上轮工作簿为底稿，更新 0220 和 0798 在 BF16 NN 明细及汇总中的十个 CK 单元格。冻结表及工作簿的其余单元格均通过逐项核对。1126 保留上次已采用的工作簿成绩，本报告另列此次复测。[更新工作簿](</workspace/bf16_nn_steady_release/gpu3_target102_20261204/groupgemm kernel perf summary_BF16NN_GPU3_1p02.xlsx>) · [原始 GPU 作业记录](/workspace/bf16_nn_steady_release/gpu3_target102_20261204)

本阶段北京时间 22:06:28 开始，最后一次 GPU 健康检查于 22:41:57 完成。本次连续任务的首次执行时间为 20:41:27。
