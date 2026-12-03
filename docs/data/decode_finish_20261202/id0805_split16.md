# ID0805 的 16+16 拆批对照

后续逐发射计时定位到约 30 µs 的波动集中在一个 16 组网格。改变两半的发射顺序和交换权重 B 的两个存放位置都未消除慢半批。[逐半计时和同进程交换对照](id0805_half_timing.md)

**正式配置保留 5015 单批执行 32 组。** gfx936 BF16 NN Decode，G32、M64、N2048、K4096。四个拆批候选均通过完整输出、红区和相邻形状验证。最快的候选使用现有 5008 和 16 组默认寻址，在两次独立交错测试中分别有 1/3 和 2/3 轮超过冻结最快 BLAS。四个候选均归档为实验用。

## GPU3 计时

同批对照取自本地提交 `5d0ccea` 的正式 benchmark。每次处理完整的 32 组，各组使用各自的矩阵。拆批版沿同一 stream 先运行前 16 组，再运行后 16 组。每个进程用默认 selector，预热 10 次，再取三组各 20 次完整任务的均值，使用这三个均值的中位数。每轮同一配置有两个进程，表内列出两者的中位数。汇总覆盖该配置全部六个进程。表中耗时单位为 ms，耗时变化相对同批正式 CK。R 取冻结最快 BLAS 耗时除以 CK 耗时。该项 GroupGEMM 为 0.431671858 ms，Matmul 为 0.712559700 ms。[冻结 BLAS 来源](/workspace/myy-decode/bf16_nn/antigravity_validation/decode_full_analysis.json)

| 批次 | 配置 | 第一轮 | 第二轮 | 第三轮 | 汇总 | 耗时变化 | 汇总 R | 过线轮数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 固定每组 16 个 tile 直接寻址 | 正式 5015 单批 | 0.433664 | 0.432848 | 0.433182 | 0.433182 | 基线 | 0.996514 | 0/3 |
| 同批 | 5015 拆批 | 0.466383 | 0.466841 | 0.465972 | 0.466383 | +7.66% | 0.925575 | 0/3 |
| 同批 | 5008 拆批 | 0.491081 | 0.491525 | 0.483806 | 0.485161 | +12.00% | 0.889750 | 0/3 |
| 拆批候选按 16 组默认路径扫描描述表 | 正式 5015 单批 | 0.433446 | 0.433890 | 0.433640 | 0.433750 | 基线 | 0.995208 | 0/3 |
| 同批 | 5015 拆批 | 0.463641 | 0.463777 | 0.462832 | 0.462911 | +6.72% | 0.932515 | 0/3 |
| 同批 | 5008 拆批 | 0.423901 | 0.425000 | 0.437628 | 0.424629 | −2.10% | 1.016587 | 2/3 |
| 独立 ABBA | 正式 5015 单批 | 0.433037 | 0.433576 | 0.432834 | 0.433136 | 基线 | 0.996620 | 0/3 |
| 同批 | 5008 拆批，16 组默认寻址 | 0.425394 | 0.438782 | 0.439398 | 0.425394 | −1.79% | 1.014759 | 1/3 |

两批三配置的运行顺序轮换且前后对称。独立 ABBA 在单批正式版和 5008 拆批间交错。12 个 5008 小批默认寻址进程中，9 个落在 0.423354–0.425938 ms，另外 3 个分别为 0.450449、0.453057 和 0.454289 ms。三个慢进程中，每个进程的三个样本均超过冻结 BLAS。对照组三批各自的轮间极差均小于 1 µs。相同 M/N/K 的独立 G16 邻居 ID0812 在正式默认 5008 上六次计时的中位数为 0.212125 ms，两倍耗时与拆批候选的快进程接近。慢进程的原因尚待定位。[直接寻址原始测量](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/three_arm/report.json) · [16 组默认寻址原始测量](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/native_three_arm/report.json) · [独立 ABBA](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/neighbor_abba/report.json)

## 精度与发射

每个候选对完整 4,194,304 个输出逐元素比较三次，失败数为零，红区检查通过。候选也通过 ID0812、G31、G33、M63、M65 的边界检查，独立 ABBA 另含 ID0798。102 次查询、benchmark 和 profiler 调用均持有既有 GPU3 锁。每次调用前后 GPU3 均为空闲、Normal，内核日志无新增匹配故障。各候选仅重编主机分发代码，复用现有 GPU 内核，五个 benchmark 的 GPU 代码段 SHA256 一致。[精度、计数与逐轮 R](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/summary.json) · [构建指纹](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/elf_sections.json)

无回放计数显示，正式版发射一个 512 CTA 网格，拆批为同队列两个各 256 CTA 的网格。每个完整任务均累计 2,048 个 wave 和 4,194,304 条矩阵指令。最后一次预热后测量的 FetchSize，正式 5015 为 540,686 KiB，按 16 组默认寻址的 5008 拆批为 555,224 KiB。XCompute 的 memory_workload 和 instruction_statistics 中，正式版查看唯一计算发射，拆批版合计两个发射。计时来自单独的 benchmark。[无回放计数](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/traffic/summary.json) · [正式 5015 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/sections/old/191291_production_benchmark.perf) · [5015 拆批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/sections/native5015/191349_candidate_benchmark.perf) · [5008 拆批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/sections/neighbor5008/191414_candidate_benchmark.perf) · [独立 G16 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/sections/g16/191479_production_benchmark.perf)

## 复现

在能访问 GPU3 和内核日志的终端运行以下命令，使用新目录名保存结果。脚本核对正式二进制、四个候选、实验补丁和冻结数据的 SHA256，依次执行精度、边界、三配置交错及独立 ABBA。[复现脚本](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203/replay.sh)

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_split16_20261203
bash replay.sh replay_01
```
