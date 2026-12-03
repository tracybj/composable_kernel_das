# ID0805 的慢测量集中在哪半批

后续对调 A 激活的存放位置，两个独立批次共抓到四个慢进程，慢半批四次均随 A 迁移。关闭 A 缓存地址重排的候选仍会进入慢档。[A 地址实验、逐轮计时与复现](id0805_a_placement.md)

BF16 NN Decode，G32、M64、N2048、K4096。5008 的 16+16 候选偶尔从约 424 µs 变为约 455 µs。GPU 时间线显示，出现慢测量时，约 30 µs 的差距集中在其中一个 16 组计算发射。不同进程可能是不同的半批变慢。正式配置继续使用 5015 单批，候选和诊断改动均为实验用。[原三轮性能资格测试](id0805_split16.md)

## 直接测两次发射

在物理 GPU3 上，交错运行原 5008 候选二进制及其 hipprof 时间线，另测正式 5015。每进程预热 10 次，再测三个样本，每个样本含 20 个完整任务。在每个跟踪进程的 GPU 时间线上，核对默认选核、唯一的 5008 计算符号、同一队列以及 140 个计算发射。去掉前 20 个预热发射后，对各样本逐次计算两半的核执行时间和间隔。取重建任务耗时居中的样本与 benchmark 的中位数对照。快慢分界取上次实验两档之间的 438 µs。各列均为每个完整任务的 µs。

| 5008 进程 | 第 0–15 组 | 第 16–31 组 | 时间线重建 | benchmark 计时 |
|---|---:|---:|---:|---:|
| 11 个快进程的均值 | 211.99 | 212.86 | 424.86 | 425.53 |
| 慢进程 b04 | 211.09 | 244.13 | 455.22 | 455.79 |
| 慢进程 b06 | 241.78 | 212.30 | 454.07 | 454.70 |

两个慢进程中，GPU 时间线重建与 benchmark 分别相差 0.57、0.62 µs，中间样本的两次发射间隔在跟踪精度下均为零。另有 13 个未开跟踪的同候选进程，其中 10 个为 423.15–425.62 µs，3 个为 455.02–456.86 µs。正式 5015 的 5 个对照进程为 433.08–434.41 µs；GPU0 冻结最快 GroupGEMM 为 431.672 µs。跟踪结果用于定位，正式策略依据前一轮交错资格测试。[逐进程分解](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/summary.csv) · [后半慢的原始时间线](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/series/b04_trace/dispatch.json) · [前半慢的原始时间线](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/series/b06_trace/dispatch.json)

## 在同一进程内交换顺序

GPU 内核和数据地址保持相同，仅在同一队列上交换两半的发射顺序。每个进程测四个阶段，交替使用正、反、反、正或其镜像。各阶段测三个样本，每个样本覆盖 20 个完整任务。32 个进程中，30 个四阶段均快，2 个四阶段均慢。

| 独立进程 | 改变发射顺序后持续较慢的组 | 四阶段该半批耗时 | 另一半耗时 |
|---|---|---:|---:|
| 第一批 p04 | 第 0–15 组 | 241.26–246.04 µs | 210.49–212.15 µs |
| 第二批 p11 | 第 16–31 组 | 239.61–245.97 µs | 210.85–212.05 µs |

在两次捕获的慢进程中，同一批组无论先发还是后发都会变慢。原候选和顺序诊断版的 GPU 代码段 SHA256 相同。[四阶段原始结果](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/order_summary.json) · [二进制分段哈希](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/elf_sections.json)

## 在同一进程内交换 B 存放位置

固定先发第 0–15 组，将 B 权重的两段 256 MiB 在同一个分配内交换位置，并同步调整每组的 B 指针，使每组仍使用原权重。A、C 和描述表的地址相同。两种布局均在计时外重写全部 B、重新生成描述符、预热 10 次，随后测三个样本各 20 个任务。每进程比较两次原布局和两次交换布局。

16 个进程中，13 个四阶段均快，3 个四阶段均慢。慢进程 p05、p08 的第 16–31 组全程较慢，p15 的第 0–15 组全程较慢。B 两半互换后，三个进程的慢组均没有随之移动。实验仅改变相差 256 MiB 的两个 B 存放位置，仍保留两半的低位地址对齐。A、C、描述表的地址及其组合关系尚未单独验证。[逐阶段数据](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/placement_summary.json) · [B 位置实验补丁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/b_layout/benchmark.patch)

正反发射、原布局和交换 B 布局均经过三次全输出与红区检查。每次比较 4,194,304 个输出，失败数为零。全部 92 次查询、benchmark 及跟踪调用均持有原 GPU3 锁，各调用前后 GPU3 空闲且 Normal，内核日志无新增匹配故障。两次实验构建仅使用独立目录。[交换 B 后的精度](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/placement/0003_accuracy_reverse_True.log) · [顺序诊断补丁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/split.patch)

## 复现

在可访问 GPU3 和内核日志的终端使用新目录名。重放会重新分配显存，慢进程的编号和数量可能变化。Chrome Trace 或 Perfetto 可打开上面的 dispatch.json，查看 HIPOPS 的 5008 计算发射。[复现脚本](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203/replay.sh)

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_halves_20261203
bash replay.sh replay_01
```
