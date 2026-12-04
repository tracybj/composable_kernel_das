# gfx936 BF16 NN Decode 收官验证

当前 BF16 NN 评估集共 1191 条，本页的十条属于其中 881 条 Decode。全量历史汇总、原始编号和缺 Matmul 时的比较规则见[验收清单说明](../bf16_nn_acceptance/README.md)。

12 月 3 日接续验证中，ID1132 从单批 6114 切到 5008 分两批执行。正式构建三轮均快过冻结 BLAS，汇总 R 为 1.014033。下文保留先前版本的验收数据。[ID1132 的三轮计时、性能报告与复现](id1132_split.md)

开发分支为 `opt/bf16_nn_decode`。本轮 CK 对照是第一刀提交 `99f1983` 的 `round1_prod_binary`。R 使用物理 GPU0 的冻结 BLAS 耗时除以 CK 耗时。六条 A/B 取 GroupGEMM，四条 C 取 Matmul 5794，全部与 `decode_full_analysis.json` 中的 `blas_best_ms` 一致。[冻结来源清单](/workspace/Grouped_Geem/blaslt_tuning_tools/results/bf16_nn_compare_20261027_191315/input_manifest.json)

## 默认选核

| 目标 | 实例 | 配置 |
|---:|---:|---|
| 0620 | 6117 | M32、N1024、K2048。八 wave、K32、四级预取，A/B 关闭 SLC，使用原协作写回。 |
| 0622 | 6116 | M128、N1024、K2048。完整波使用 128×128 tile，尾波沿 M 拆成两个 64×128 tile。该目标由 240 个完整 CTA 和 32 个尾 CTA 组成。 |
| 0662 | 5016 | M256、N1536、K2048。改用已有的 128×256 tile。 |

这三个默认分支只面向 gfx936 BF16 NN 的公共尺寸的 dense 分组，同时限制尾波规模。0620、0622 验证了 G=31/35，0662 验证了 G=27/33。六个范围端点全输出与红区校验通过，两轮 ABBA 提速为 0.98% 至 3.79%。[范围端点报告](/workspace/bf16_nn_steady_release/decode_finish_20261202/range_guard/report.json)

0805 的固定 TPG 候选三轮提速为 0.03%、−0.12%、0.37%，继续沿用第一刀的 5015。C 组尝试了寄存器 GEMV、协作合并读取、权重条带遍历、wave 私有 LDS、七槽流水与 A 片段合并读取，最终保留 6114 和 5008。C 组源码快照与测量留在实验目录。[实验记录](/workspace/bf16_nn_steady_release/decode_finish_20261202/README.md)

GPU3 上固定 Matmul 5794 的 1143 和 1132 耗时分别为 1.614024 ms 和 6.527040 ms，与 GPU0 冻结值的差异均小于 0.31%。1132 的正式核与瘦 M 候选都实际读取约 8.46 GB。瘦 M 候选从六槽减到四槽后，读地址等待周期从 2.12 亿降至 131 万，CK 仍慢于正式 6114。计数器与 `.perf` 用于诊断，R 沿用冻结数据。[同卡 Matmul 复测](/workspace/bf16_nn_steady_release/decode_finish_20261202/gpu3_reference_5794/report.json) · [6114、六槽 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/gpu3_c_profiles_sections/report.json) · [四槽 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/gpu3_c_profile_6121_sections/report.json)

续测了四 wave 的 128 列四槽版、访存与 MMAC 排程，以及 1143 的尾部拆分。1143 的 5008 移除每步 wave 优先级切换后，三轮 ABBA 中位数从 1.663849 ms 降至 1.643026 ms，提速 1.27%，冻结 R 为 0.97935。6114 的三个目标对该改动基本持平。单次混合发射和两次独立发射均验证了尾部 32 个 tile 拆成 64 个 tile，两种配置的 1143 均约为 1.675 ms。后续候选作为实验归档，四条 C 组正式路由沿用 6114 和 5008。[三轮 ABBA](/workspace/bf16_nn_steady_release/decode_finish_20261202/trial17_c_confirm/report.json) · [候选及复现](/workspace/bf16_nn_steady_release/decode_finish_20261202/README.md)

## 三轮 ABBA 复测

物理 GPU3，预热 10 次，每个性能样本连续发射 20 次并取均值，每次进程报告三个样本的中位数。表中耗时为各臂六个进程中位数的中位数。提速按第一刀耗时除以新耗时计算。

| ID | 实例 | 第一刀 ms | 正式 ms | 提速 | 冻结 BLAS ms | R |
|---:|---|---:|---:|---:|---:|---:|
| 0620 | 6113 → 6117 | 0.124692 | 0.121849 | +2.33% | 0.122144 | 1.00242 |
| 0621 | 5015 → 5015 | 0.127593 | 0.127356 | — | 0.126824 | 0.99582 |
| 0622 | 5019 → 6116 | 0.149423 | 0.144427 | +3.46% | 0.144448 | 1.00014 |
| 0639 | 5013 → 5013 | 0.054583 | 0.054680 | — | 0.054144 | 0.99019 |
| 0662 | 5006 → 5016 | 0.256108 | 0.250468 | +2.25% | 0.252456 | 1.00794 |
| 0805 | 5015 → 5015 | 0.434265 | 0.434545 | — | 0.431672 | 0.99339 |
| 1131 | 6114 → 6114 | 6.689434 | 6.625321 | — | 6.463782 | 0.97562 |
| 1132 | 6114 → 6114 | 6.669852 | 6.627370 | — | 6.535382 | 0.98612 |
| 1137 | 6114 → 6114 | 3.306632 | 3.306598 | — | 3.248047 | 0.98229 |
| 1143 | 5008 → 5008 | 1.665240 | 1.665792 | — | 1.609095 | 0.96596 |
| 0211 | 5006 → 5006 | 0.428805 | 0.429269 | — | 0.429816 | 1.00128 |

十条目标中六条达到 R≥0.99，三条达到 R≥1.00，其中 0622 位于测量波动内的临界位置。C 组四条仍低于绿线。正式构建的 43 组形状均通过三次全输出与红区校验，API 查询返回 `DEVICE_ARGS_QUERY_PASS`。176 次受门禁检查的调用均记录 GPU3 空闲、Normal 和零新增匹配内核消息。相同实例的计时波动，以及逐轮中位数和极差保存在明细中。[三轮明细](/workspace/bf16_nn_steady_release/decode_finish_20261202/release_results.csv) · [原始报告](/workspace/bf16_nn_steady_release/decode_finish_20261202/release_abba/report.json) · [GPU 门禁](/workspace/bf16_nn_steady_release/decode_finish_20261202/release_abba/health.jsonl)

## 复现

```bash
cmake --build /workspace/composable_kernel/build \
  --target tile_example_grouped_gemm_device_args_benchmark \
           tile_example_grouped_gemm_device_args_query_test -j 16

cd /workspace/bf16_nn_steady_release/decode_finish_20261202
sha256sum -c release_input_hashes.txt
bash replay_final.sh replay_01
```

复现脚本使用物理 GPU3、既有串行锁和正式 benchmark 对归档二进制复测。每次运行前后记录 GPU3 状态和 MKFD 内核消息，默认选核环境保持清空。[复现脚本](/workspace/bf16_nn_steady_release/decode_finish_20261202/replay_final.sh)

## 第二轮正式采用

| ID | gfx936 BF16 NN 条件 | 实例和改动 | 第一刀 ms | 当前 CK ms | 提速 | 冻结 R |
|---:|---|---|---:|---:|---:|---:|
| 0639 | G8、M256、N1024、K2048，规则组 | 5013 成对 BF16 写回，复用固定 K 尾段同步 | 0.054563 | 0.054272 | +0.54% | 0.99764 |
| 1132 | G96、M2、N6144、K7168，规则组 | 6114 两行 A 常驻 LDS，无效 A 片段在寄存器置零 | 6.629134 | 6.596025 | +0.50% | 0.99081 |

两个分支通过 GPU3 上 32 组全输出与红区校验和查询测试。两条各自的三轮 ABBA 均提速，邻近 638 和 1137 的计时变化在 0.06% 内。冻结 BLAS 数据的 SHA256 校验通过。十条目标目前有七条达到 R≥0.99，三条达到 R≥1.00。C 组的 1131、1137、1143 仍低于 0.99。[三轮时延和精度](/workspace/bf16_nn_steady_release/decode_finish_20261202/trial32_qualification/report.json) · [复现脚本](/workspace/bf16_nn_steady_release/decode_finish_20261202/replay_followup.sh)

成对写回的第一版在 0639 上触发 GPU 页错误。正式 5013 已在 GPU3 完成恢复核对。采用版使用有编译器调度约束的 LDS 等待，复测前确认了寄存器重排顺序。A 常驻版减少了 VMEM 和 LDS 指令，1132 的读取总量仍约 8.46 GB。[故障与修正记录](/workspace/bf16_nn_steady_release/decode_finish_20261202/README.md) · [实际发射计数](/workspace/bf16_nn_steady_release/decode_finish_20261202/gpu3_trial32_resident/report.json)

## 收官配置

| ID | 默认实例 | gfx936 BF16 NN 规则分组和配置 |
|---:|---:|---|
| 0639 | 5013 | G8、M256、N1024、K2048。两片成对 BF16 写回共享 LDS 等待。 |
| 0805 | 5015 | G32、M64、N2048、K4096。两片成对 BF16 写回使用已经释放的前两个 LDS 槽。 |
| 1131 | 5008 | G96、M1、N6144、K7168。省去无效 A 片段的 LDS 读取，保持四 wave 和原 MMAC 排程，分两批 48 组在同一 stream 发射。 |
| 1137 | 5008 | G48、M1、N6144、K7168。使用同一单行流水，单次发射。 |
| 1143 | 5008 | G24、M1、N6144、K7168。使用同一单行流水，单次发射。 |

0639 和 0805 相对上一正式构建的三轮池化中位数提速分别为 0.339% 和 0.240%，各轮提速分别为 0.309%、0.308%、0.362% 和 0.381%、0.325%、0.094%。机器码核对覆盖了最后一个输入槽的读取范围和 BF16 写回的 LDS 等待顺序。[同卡三轮对照](/workspace/bf16_nn_steady_release/decode_finish_20261202/finish_vs_previous/report.json) · [5013 汇编顺序](/workspace/bf16_nn_steady_release/decode_finish_20261202/trial37_isa_order.txt) · [5015 汇编顺序](/workspace/bf16_nn_steady_release/decode_finish_20261202/trial42_isa_order.txt)

1131 将同一份 96 组输入从单次 K32 发射改为两次后，筛选耗时由 6.636211 ms 降至 6.450805 ms。1137、1143 的单次发射在各自分组规模下通过筛选。单行 A 常驻 6114、1143 的 A 分段预取、5015 的尾波拆分及 0621 的成对写回保留为实验用。0621 使用原 5015，1132 使用第二轮验收的两行 A 常驻 6114。[完整候选记录](/workspace/bf16_nn_steady_release/decode_finish_20261202/README.md) · [96 组拆批对照](/workspace/bf16_nn_steady_release/decode_finish_20261202/trial39_c/report.json)

## 收官三轮 ABBA

对照为第一刀的 `round1_prod_binary`。使用物理 GPU3、默认选核、预热 10 次、`3×20` 样本中位数。耗时为各臂六个进程中位数的池化中位数。R 使用原冻结 BLAS 耗时，冻结文件通过 SHA256 校验。逐轮旧、新臂中位数、极差和最大样本 CV 保存在 CSV 中。[逐轮时延和波动](/workspace/bf16_nn_steady_release/decode_finish_20261202/finish_results.csv) · [完整报告](/workspace/bf16_nn_steady_release/decode_finish_20261202/finish_qualification/report.json)

| ID | 第一刀 → 最终实例 | 第一刀 ms | 最终 ms | 提速 | 冻结 BLAS ms | R |
|---:|---|---:|---:|---:|---:|---:|
| 0620 | 6113 → 6117 | 0.124843 | 0.121208 | +2.999% | 0.122144 | 1.007722 |
| 0621 | 5015 → 5015 | 0.127741 | 0.127709 | +0.025% | 0.126824 | 0.993073 |
| 0622 | 5019 → 6116 | 0.149447 | 0.144622 | +3.337% | 0.144448 | 0.998799 |
| 0639 | 5013 → 5013 | 0.054739 | 0.054207 | +0.982% | 0.054144 | 0.998837 |
| 0662 | 5006 → 5016 | 0.256537 | 0.250208 | +2.530% | 0.252456 | 1.008984 |
| 0805 | 5015 → 5015 | 0.434108 | 0.433066 | +0.241% | 0.431672 | 0.996781 |
| 1131 | 6114 → 5008 | 6.623826 | 6.447678 | +2.732% | 6.463782 | 1.002498 |
| 1132 | 6114 → 6114 | 6.628147 | 6.594384 | +0.512% | 6.535382 | 0.991053 |
| 1137 | 6114 → 5008 | 3.306238 | 3.211096 | +2.963% | 3.248047 | 1.011507 |
| 1143 | 5008 → 5008 | 1.662710 | 1.617562 | +2.791% | 1.609095 | 0.994766 |
| 0211 | 5006 → 5006 | 0.427822 | 0.427809 | +0.003% | 0.429816 | 1.004692 |

十条目标在每轮的候选臂中位数均达到 0.99，四条的池化中位数达到 1.00。0622 的各轮新臂中位数跨过了 1.00，表中记录合并结果。0621 和 0211 的耗时差处在测量波动内。0211 作为附加对照单列。43 组全输出和红区均通过三次校验，选核测试返回 `DEVICE_ARGS_QUERY_PASS`。主验收的 176 次调用前后 GPU3 均为空闲、Normal，且无新增匹配的内核日志。[精度日志](/workspace/bf16_nn_steady_release/decode_finish_20261202/finish_qualification/report.json) · [GPU 门禁](/workspace/bf16_nn_steady_release/decode_finish_20261202/finish_qualification/health.jsonl)

1131 的实际发射记录在同一队列显示 dispatch 8 和 9。两个网格各 589,824 线程、2,304 个 CTA、9,216 个 wave，均使用 32 KiB LDS。用于定位的 `.perf` 对应第一批 dispatch 8，计时验收来自正式 benchmark。[两个网格和计数](/workspace/bf16_nn_steady_release/decode_finish_20261202/gpu3_finish_split_counts/finish_benchmark/results.txt) · [第一批 .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/gpu3_finish_split_perf/finish_benchmark/431262_finish_benchmark.perf)

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202
bash replay_completion.sh completion_replay
```

复现脚本先核对第一刀、冻结数据与最终构建的 SHA256，然后持有既有 GPU3 锁执行全部验收。[复现脚本](/workspace/bf16_nn_steady_release/decode_finish_20261202/replay_completion.sh) · [最终构建摘要](/workspace/bf16_nn_steady_release/decode_finish_20261202/finish_sha256.txt)

ID1131 同为 48+48 的单行特化版与普通 5008 经过三轮交错，普通版耗时增加 3.56%，保留单行特化版。[12 月 3 日 ID1131 对照](id1131_k32.md)

ID0622 的固定八 tile 寻址在两批独立计时中均连续三轮超过冻结 BLAS，正式采用。[计时、汇编和复现](id0622_fixed_tiles.md)

0621、0805、0639、1143 的同步和写回候选均未通过严格性能线，保持实验状态。[三轮结果与复现](four_decode_candidates.md)

ID1143 的正式单行 5008 按 12+12 发射。相对原 24 组单批，正式复验耗时下降 2.47%，冻结最快 BLAS 比值为 1.021451。两批独立对照共六轮均过 1。[三轮耗时、精度、性能报告和复现](id1143_split12.md)

ID0805 保留 5015 单批。5008 采用 16+16 和小批默认组寻址后，两批交错测试共六轮有三轮超过冻结 GroupGEMM，其余三轮出现同一实例的慢进程。[四种拆批对照、逐轮数据和复现](id0805_split16.md)

ID0805 的单批 5015 现采用 B 字节偏移寻址，在稳态主循环的 MMAC 前等待并同步。正式构建从 432.834 降至 429.253 µs，冻结比值为 1.005635，同卡重放 GroupedGEMM 的比值为 1.002434。[九轮交错、现场 BLAS 和复现命令](id0805_byte_offset.md)

ID0621 的八 tile 5015 复用字节偏移寻址与 MMAC 前同步。正式耗时 126.378 µs，较上一版下降 0.86%，九轮均快于冻结 GroupedGEMM。[逐轮计时、现场重放与复现](id0621_byte_offset.md)

ID0639 的 5013 采用 32×128 wave、转置 MMAC 和连续列写回。正式耗时由 54.191 降至 53.780 µs，冻结比值 1.006760。十条目标在同一构建上的三轮中位数有 9/10 条高于冻结最快 BLAS。[0639 九轮验收、现场 BLAS、十条复核与复现](id0639_transposed.md)

ID0621 的八 tile 5015 采用转置 MMAC 和连续列写回，正式耗时为 125.301 µs，冻结比值 1.012158。最新同版复核中 10/10 条的三轮中位数超过各自冻结最快 BLAS。[正式验收与全部十条的逐轮结果](id0621_transposed.md)
