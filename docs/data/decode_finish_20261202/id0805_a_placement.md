# ID0805 的 A 存放位置与 5008 慢半批

gfx936 BF16 NN Decode，G32、M64、N2048、K4096。对 5008 的 16+16 候选只交换两半 A 的存放位置，32 个独立进程中有 4 个复现慢档；四次慢半批都随 A 的位置移到另一组，换回后也恢复原顺序。关闭 A 缓存地址重排的内核仍出现同样的慢档，作为实验保留。正式配置继续使用 5015 单批。[前序发射顺序与 B 地址对照](id0805_half_timing.md)

## 同一分配内交换 A

A 总计 16 MiB，每 16 组占 8 MiB。每个进程在同一块已分配显存上将 A 的前后 8 MiB 对调，并同步更新 A 指针。两种布局都重写全部 A，B、C、描述表的位置及前后发射顺序固定。正确性阶段回读 32 组描述符，核对实际 A、B、C 指针。每种布局均三次逐元素与 BLAS 比较，每次 4,194,304 个输出，失败数为零，输出红区通过。[交换布局精度日志](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/a_first/0003_accuracy_swapped.log) · [诊断补丁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/a_layout/benchmark.patch)

两批各 16 个进程，均在物理 GPU3 上走默认 selector。每个进程正反布局各测两次，按“原、换、换、原”或镜像顺序运行。每阶段预热 10 次，再测 3 个各含 20 个完整任务的样本。用 HIPOPS 时间线提取重建任务耗时居中的样本。沿用前一轮的 438 µs 快慢分界，以两半耗时差至少 15 µs 识别慢半批。下表为同一布局两个阶段的平均值，单位 µs。

| 批次 / 进程 | 原布局第 0–15 组 | 原布局第 16–31 组 | 换 A 后第 0–15 组 | 换 A 后第 16–31 组 |
|---|---:|---:|---:|---:|
| 第一批 p12 | 210.32 | **243.03** | **241.36** | 212.16 |
| 第一批 p14 | **239.39** | 211.45 | 211.24 | **242.73** |
| 独立复验 p08 | 213.01 | **242.91** | **241.57** | 212.13 |
| 独立复验 p13 | 211.75 | **241.80** | **242.65** | 211.50 |

其余 28 个进程的四个阶段均处于快档。上表四个慢进程换 A 后仍为慢档，代价转移到读取相同 A 存放区域的一半。该实验确定了慢半批对 A 存放位置的依赖，尚未区分缓存组、地址翻译或显存通道等机制。[全部逐进程和逐阶段结果](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/a_summary.csv) · [首批慢进程时间线](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/a_first/p12/dispatch.json) · [独立复验时间线](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/a_repeat/p13/dispatch.json)

## 关闭 A 的缓存地址重排

实验保持 5008 的两个 16 组网格、标量组寻址、B 加载方式、LDS 和 MMAC 排程，仅关闭 A 缓冲区描述符的 `CACHE_SWIZZLE` 位。原始输入按正式 benchmark 布局传入。目标和 ID0812、G31/G33、M63/M65 均通过三次全输出与红区校验。两种 5008 的 gfx936 汇编均使用 141 个 VGPR，静态 MMAC 和 CTA 屏障数分别为 768 和 56；实验构建中的原 5008 与归档候选的内核机器码 SHA256 相同。[候选补丁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/linear_a/candidate.patch) · [汇编摘要](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/linear_a/isa_summary.json)

下表使用独立于 profiler 的正式 benchmark 和默认选核。每进程预热 10 次，取三组各 20 次完整任务均值的中位数。三个配置轮流排第一，正反各测一次，共三轮，每轮取同一配置两个进程的中位数。汇总取六个进程的中位数。冻结 GPU0 GroupGEMM 为 431.671858 µs，是该 shape 的最快 BLAS。R 等于该冻结耗时除以 GPU3 CK 耗时。耗时单位 µs。

| 配置 | 第一轮 | 第二轮 | 第三轮 | 汇总 | 相对正式 CK 耗时 | 汇总 R | 超过冻结 BLAS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 正式 5015 单批 | 433.34 | 433.08 | 433.07 | 433.11 | 基线 | 0.996690 | 0/3 |
| 原 5008 拆批 | 424.80 | 424.49 | 424.26 | 424.53 | −1.98% | 1.016833 | 3/3 |
| 5008 拆批，关闭 A 缓存重排 | 442.66 | 427.39 | 427.96 | 428.34 | −1.10% | 1.007776 | 2/3 |

关闭重排相对同批原 5008 的汇总耗时增加 0.90%。原 5008 在该批三轮均过线，但在前两批独立资格测试共六轮中只有三轮过线。本次 A 交换实验期间，另外八个未跟踪的原 5008 对照进程也再次测到 452.43 µs。[三轮原始计时与边界精度](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/cache_bit/report.json) · [上次资格结果](id0805_split16.md)

另用 16 个进程在固定的同一份 A、B、C 上交替运行缓存重排开启和关闭的内核，每个进程比较两次开、两次关，GPU 时间线核对实际内核符号。13 个进程两种设置均快。另 3 个进程均在相同的半批变慢，开启 / 关闭重排的完整任务平均阶段耗时分别为 457.09 / 456.62、456.67 / 458.32 和 455.15 / 457.81 µs。关闭重排未能使其中任何一个进程回到快档。[同进程对照与验收汇总](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/cache_summary.json) · [两种内核的时间线](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/cache_pair/p09/dispatch.json)

## 复现

代码基线为本地 `b630c76`。增量构建使用独立目录。98 次查询、精度、计时和跟踪调用均持有既有 GPU3 锁，调用前后 GPU3 空闲且 Normal，内核日志均无新增匹配故障。以下命令校验二进制、脚本及冻结数据指纹，并在指定的新目录里保存复测结果。重新分配显存后，慢进程的编号与数量可能变化。[复现脚本](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203/replay.sh)

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_operand_20261203
bash replay.sh replay_01
```
