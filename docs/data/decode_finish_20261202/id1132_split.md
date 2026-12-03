# ID1132 的 96 组拆批对照

GPU3，gfx936，BF16 NN，G96、M2、N6144、K7168。对照是开发分支 `ca68246` 的正式 benchmark 和默认实例 6114。冻结 BLAS 是 Matmul 5794 的 6.535382271 ms。同一算法在本轮 GPU3 上重新测得 6.517928、6.537856、6.539151 ms，全输出及输入保护通过。正式比值使用冻结值。[BLAS 同卡复测](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/blas_time/report.json)

## 候选选择

- **6114 拆成 48+48，实验用。** 使用原 K16 内核，每批处理 1,152 个有效 tile，按 80 个 CU 向上取整到 1,200 个 CTA。三轮各省 17.53、15.60、18.23 µs，候选池化为 6.575520 ms，冻结比值 0.993896。[三轮原始结果](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/abba/report.json)
- **5008 拆成 48+48。** 同族 48 组 M2 的默认 5008 在三次独立进程中耗时 3.223471、3.214491、3.219334 ms。用完整的 96 组独立权重，将设备端参数表拆成相邻两段，在同一 stream 上先后运行原 64×128×32 内核。每批 2,304 个 CTA，发生错误时返回发射错误。隔离构建三轮实测 6.448911、6.445518、6.456040 ms。此改动只涉及 host 选核与 dispatch，原单批 6114 仍可通过归档的 `finish_benchmark` 复现。[48 组实测](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/half48/report.json) · [96 组实测](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/plain5008/abba/report.json)

## 访存与计算

以下数字均覆盖整个 96 组。读取量取 xprof 无重放计数。矩阵指令和等待计数取 `memory_workload,instruction_statistics` 的 kernel replay，各项按该实现的全部 dispatch 求和。首次直接用原始等待计数器名采样时 xprof 退出，门禁正常，该次无数据。表中的等待来自随后成功的 section 采样。不同实现的等待计数可以同时呈现相反趋势，不能据此将墙钟时间逐项分摊。

| 实现 | 发射次数 | 显存读 KiB | 矩阵指令数 | TCP 等待未完成请求周期 | DRAM 读 credit 等待周期 |
|---|---:|---:|---:|---:|---:|
| 6114 单批 | 1 | 8,261,531 | 132,120,576 | 610,879,269 | 7,833,929 |
| 6114 双批 | 2 | 8,261,055 | 132,120,576 | 595,162,154 | 4,418,584 |
| 5008 双批 | 2 | 8,261,079 | 66,060,288 | 556,112,639 | 70,708,824 |
| BLAS 5794 逐组 | 96 | 8,260,296 | 16,515,072 | 272,191,382 | 54,151,704 |

在 XCompute 中查看 CK 单批的 dispatch 8、双批的 dispatch 8 和 9，以及 BLAS 核名包含 `MT128x16x32_SE_K1_PGR6` 的全部 96 次发射。5008 两批均使用 32 KiB LDS、96 个 VGPR，无 scratch。隔离构建与正式构建的 ELF host `.text` 和 `.hip_fatbin` 校验一致。[6114 单批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/memory_sections/ck/466980_finish_benchmark.perf) · [6114 双批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/memory_sections/split/473423_candidate_benchmark.perf) · [5008 双批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/k32_sections/k32/13562_candidate_benchmark.perf) · [BLAS 5794 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/memory_sections/blas/467097_python3.10.perf)

## 正式构建的三轮结果

物理 GPU3，每个进程预热 10 次，三组样本各连续运行完整任务 20 次，取进程中位数。每轮交错顺序为旧、新、新、旧，表中每轮每臂取两个进程的中位数，汇总取每臂六个进程的中位数。

| ID1132 | 第 1 轮 ms | 第 2 轮 ms | 第 3 轮 ms | 汇总 ms | 冻结 BLAS / CK |
|---|---:|---:|---:|---:|---:|
| 6114，单次 96 组 | 6.594889 | 6.593612 | 6.592920 | 6.594181 | 0.991083 |
| 5008，两次各 48 组，正式采用 | 6.441591 | 6.453834 | 6.443955 | 6.444937 | 1.014033 |

新方案每次少用 149.24 µs，耗时下降 2.26%，吞吐提升 2.32%。新方案的三轮中位数极差为 12.24 µs。十个目标与边界组合各完成三次 CK/BLAS 全输出和红区校验，1132 每次核对 1,179,648 个元素，误差为零。默认选核测试返回 `DEVICE_ARGS_QUERY_PASS`。约 8.46 GB 的读流量几乎相同，按独立计时折算，5008 的有效读取带宽约 1.31 TB/s。矩阵指令数较 6114 减半，较小的 tile 和较少的等待共同发生，各自对耗时的贡献尚未单独测量。[正式验收](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/production_abba/report.json) · [GPU3 门禁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/production_abba/health.jsonl)

两条邻近计时对照继续选择既有 5008。1138 的汇总 R 为 1.006752，三轮都高于 1。1131 的新臂三轮 R 为 0.998661、1.001954、1.002669，汇总 1.000449。该 shape 仍有跨线波动。1131 新旧臂的汇总耗时分别为 6.460879 和 6.453729 ms。全部 102 次调用前后 GPU3 空闲、Normal，无新增 MKFD 或对应 PCI 设备故障。以上包括一次作废的 profiler 调用。[全流程汇总](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203/summary.json)

## 复现

默认选核使用 gfx936、BF16 NN、公共且无空组的稠密尺寸及 G/M/N/K 属性。下列命令比较归档的正式新旧构建，自动使用 GPU3 的锁和运行前后门禁。需要已有构建和原冻结库。每次重放使用新的输出目录。

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict1132_20261203
bash replay.sh replay_01
```
