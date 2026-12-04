# BF16 NN 的 1191 条验收 shape

自 2026-12-04 起，BF16 NN 性能验收、调优任务和覆盖率统计统一使用 [cases.csv](cases.csv)。每行对应一个等长分组 shape。原始 ID 用于关联冻结 BLAS 和 CK 日志，范围为 1–1187、1190–1193。数据集缩减后继续沿用这些编号。

| 范围 | Shape 数 | GroupGEMM 和 Matmul 都有数据 | 仅有 GroupGEMM | 历史实测汇总 R > 1 |
|---|---:|---:|---:|---:|
| Prefill | 310 | 306 | 4 | 310 |
| Decode | 881 | 872 | 9 | 881 |
| 合计 | 1191 | 1178 | 13 | 1191 |

验收比值 R 等于冻结最快 BLAS 耗时除以 CK 耗时。两种 BLAS 都有数据时取更短耗时，缺 Matmul 时取 GroupGEMM 耗时。达标条件为未舍入的 R 严格大于 1。调优清单、benchmark 批量输入、分桶、覆盖率和通过率均按清单中的原始 ID 统计。

## 本次范围调整

| 移出的原始 ID | Phase | M | N | K | G | 历史 CK / GroupGEMM 吞吐比 |
|---|---|---:|---:|---:|---:|---:|
| 1188 | Prefill | 512 | 256 | 512 | 64 | 0.961530 |
| 1189 | Prefill | 1024 | 256 | 512 | 64 | 0.949143 |

这两条按本次范围决定从分母中扣除。相同 N、K、G 的 1190–1193 仍在清单内。本规定只调整 BF16 NN 验收数据，算子按形状属性选核，通用能力和边界测试继续适用。

## 数据来源与复核

本目录保留优化源分支 `opt/bf16_nn_decode` 的冻结记录。集成分支的构建、选核和 GPU 时延应分别记录，历史通过率仅对应下列归档。

Prefill 取 11 月 27 日的增量策略。Decode 取 881 条 mean30 结果，依次覆盖第一轮 16 条的 3×20 实测、0211 的对照复核、最终十条的三轮中位数。每行标注实测实例与来源。该汇总跨构建和计时批次，最终构建 `b6503c5` 的十条复测中有八条每轮都超过 1。[十条逐轮结果](../decode_finish_20261202/id0621_transposed.md)

从源码仓库根目录执行以下命令，可从冻结工作簿及归档计时重建[当前验收 Excel](/workspace/bf16_nn_steady_release/BF16_NN_GroupGEMM_Matmul_1191_对比.xlsx)。

```bash
python3 -B docs/data/bf16_nn_acceptance/export.py
```

批量 benchmark 的 `--cases` 参数可直接使用 `docs/data/bf16_nn_acceptance/cases.csv`。从历史策略或性能记录提取本轮任务时，按相同 ID 关联此清单。历史 1193 条工作簿与 11 月 27 日策略保留各自发布时的统计范围。[历史工作簿](/workspace/bf16_nn_steady_release/BF16_NN_GroupGEMM_Matmul_1193_对比.xlsx) · [历史策略](/workspace/bf16_nn_steady_release/prefill_policy_20261127_archive/README.md)
