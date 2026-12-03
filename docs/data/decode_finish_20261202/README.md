# gfx936 BF16 NN Decode 收官验证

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
