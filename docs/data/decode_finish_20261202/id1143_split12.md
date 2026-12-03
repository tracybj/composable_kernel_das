# ID1143 单行 5008 的 12+12 拆批

gfx936 BF16 NN Decode，G24、M1、N6144、K7168。正式采用同一 stream 顺序执行的两个 12 组网格。每批使用原输入描述表的一半，各运行 576 个 CTA，两个网格覆盖同一任务的全部 24 组。默认 selector 仍返回 5008。两次发射复用调用方的设备指针和原内核，无需额外 workspace 或同步。原 G48 单批、G96 双批和其他属性的路由已做边界校验。[正式配置](/workspace/composable_kernel/example_hcu/ck_tile/19_grouped_gemm/instances/grouped_gemm_v7_bf16_nn_small_m_k32_device_args.cpp:32)

## GPU3 实测

GPU0 冻结 GroupGEMM 为 1.735183477 ms，Matmul 5794 为 1.609095335 ms，后者用于最快 BLAS 比值。每批都以同一份正式旧 benchmark 重新交错测量，预热 10 次，每个进程取三组各 20 次完整任务的均值再取中位数。每轮按旧、新、新、旧运行，同一臂两个进程取中位数。汇总为该臂六个进程的中位数。“耗时变化”以本批旧 CK 耗时为分母。[冻结来源](/workspace/myy-decode/bf16_nn/antigravity_validation/decode_full_analysis.json)

| 改动 | 第一轮旧 / 新 ms | 第二轮旧 / 新 ms | 第三轮旧 / 新 ms | 汇总旧 / 新 ms | 耗时变化 | 新 R |
|---|---:|---:|---:|---:|---:|---:|
| 固定组寻址，实验 | 1.615966 / 1.628192 | 1.614564 / 1.628429 | 1.614574 / 1.628211 | 1.615171 / 1.628429 | +0.82% | 0.988127 |
| 三槽 A 预取，实验 | 1.615255 / 1.740253 | 1.617934 / 1.739712 | 1.616832 / 1.739733 | 1.615825 / 1.739928 | +7.68% | 0.924806 |
| 12+12，隔离构建 | 1.613526 / 1.579730 | 1.619991 / 1.580210 | 1.618291 / 1.578902 | 1.616954 / 1.579445 | -2.32% | 1.018773 |
| 12+12，正式复验 | 1.615936 / 1.574258 | 1.616192 / 1.576368 | 1.614034 / 1.575336 | 1.615177 / 1.575303 | -2.47% | 1.021451 |

正式复验中对 GroupGEMM 的比值为 1.101492。隔离构建和正式构建的六轮拆批结果均快于同轮旧 CK 和冻结 Matmul。正式复验的三轮新耗时极差为 2.11 µs。三种候选均在完整输出和红区检查通过后才进入计时。正式复验中 1143 每次检查 147,456 个元素，三次最大绝对误差均为零。守卫覆盖 G23、G25、G48、G96 的单行配置，以及 G24 的 M2、M3 和 N6016。查询测试通过。82 次 benchmark、查询和 profiler 调用在既有 GPU3 锁下串行执行，前后空闲且 Normal，日志门禁没有新增匹配故障。[独立正式复验](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/confirmation/report.json) · [各轮对照、计数和构建指纹](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/summary.json)

## 候选取舍

- **采纳 12+12**。变更集中在主机发射函数，正式旧、新 benchmark 的 GPU 代码段哈希一致。GPU3 无回放采样显示，旧版一次 1,152 个 CTA，隔离候选同一队列两次各 576 个 CTA，两者均累计 4,608 个 wave。显存读取量分别为 2,064,816 和 2,064,809 KiB。收益来自拆分同一任务后的整体执行效果，现有计数无法单独确定哪个硬件等待贡献最多。[网格记录](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/traffic/split12/results.txt) · [二进制分段哈希](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/elf_sections.json)
- **固定每组 48 个块，实验用，不合入**。寻址变简单，目标核静态指令数从 1,328 降至 1,073，但三轮均变慢。[汇编对照](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_group48_20261203/isa_summary.json) · [计时](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_group48_20261203/abba/report.json)
- **三槽 A 预取，实验用，不合入**。单行 A 每槽由 4 KiB 压缩到 1 KiB，预取提前一拍，稳态全局读等待阈值由 2 改为 3。MMAC 指令数、屏障数和每块 32 KiB LDS 分配相同，三轮均退化。本对照包含地址布局、加载宽度和等待时序的联合变化。[CPU 地址与时序核对](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_stage3_20261203/audit_slots.py) · [汇编对照](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_stage3_20261203/isa_summary.json)

在 XCompute 的 memory_workload 和 instruction_statistics 中，正式旧版、三槽候选各看唯一计算发射。正式拆批版需合计同一队列的两个计算发射。耗时表使用独立正式 benchmark 计时。[旧版 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/sections/baseline/175543_production_benchmark.perf) · [正式拆批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/sections/split12/175720_production_benchmark.perf) · [三槽候选 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203/sections/stage3/175631_candidate_benchmark.perf)

## 复现

在可访问物理 GPU3 和内核日志的终端使用新的输出目录。脚本先核对正式新旧二进制和冻结数据的 SHA256，再走默认 selector 执行正确性、边界和三轮计时。

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_split12_20261203
bash replay.sh replay_01
```
