# ID1143 单行 5008 裁减越界行矩阵乘实验

2026-12-03，在物理 GPU3 测试 BF16 NN Decode，G24、M1、N6144、K7168。正式 benchmark 对应本地提交 `49f2903`。候选仅在隔离构建中为现有单行路由的 G24 删除第二个 16 行片段的矩阵乘。相同的输入、访存、同步和写回逻辑经过默认 selector 进入实例 5008。候选三轮均慢，归档为实验用，不合入。[实验补丁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203/candidate.patch)

| 配置 | 第一轮 ms | 第二轮 ms | 第三轮 ms | 六个进程的中位数 ms | 冻结最快 BLAS / CK |
|---|---:|---:|---:|---:|---:|
| 正式 5008 | 1.618011 | 1.616253 | 1.615954 | 1.616703 | 0.995294 |
| 仅计算第一个行片段 | 1.665865 | 1.663486 | 1.664109 | 1.664109 | 0.966941 |

每轮按旧、新、新、旧交错，同一配置取两个进程的中位数。每个进程预热 10 次，随后取三组各 20 次完整任务的均值，再取中位数。候选汇总耗时增加 2.93%。GPU0 冻结 Matmul 5794 为 1.609095 ms，GroupGEMM 为 1.735183 ms。只对比 GroupGEMM 时，正式 5008 的比值为 1.073285。[冻结来源](/workspace/myy-decode/bf16_nn/antigravity_validation/decode_full_analysis.json) · [逐轮实测](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203/abba/report.json)

目标 147,456 个输出逐元素核对三次，最大绝对误差为零。G23/M1、G25/M1、G48/M1、G24/M2 均通过三次全输出与红区检查，查询测试通过。全程 24 次调用的 GPU3 前后状态均为空闲且 Normal，内核日志门禁均通过。[校验与测量摘要](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203/summary.json)

## 指令与流量

| GPU3 指标，覆盖完整 24 组 | 正式 5008 | 候选 5008 | Matmul 5794 |
|---|---:|---:|---:|
| 发射次数 | 1 | 1 | 24 |
| 无回放 FetchSize，KiB | 2,064,834 | 2,064,832 | 2,064,753 |
| 实际矩阵指令数 | 16,515,072 | 8,257,536 | 4,128,768 |
| 实际 LDS 指令数 | 5,160,960 | 5,160,960 | 3,096,576 |

在 XCompute 打开相应文件。CK 查看唯一的计算发射，BLAS 将 24 次 Matmul 发射求和。两个 CK 版本的显存读取量仅差 2 KiB，矩阵指令减半后端到端耗时仍增加。计数指向下一步应比较 B 的预取和 LDS 读取与计算重叠的时序，尚不能将耗时差归因于某一条等待。计时与 profiler 分开采集。[正式 CK .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203/sections/old/135752_production_benchmark.perf) · [候选 CK .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203/sections/candidate/135841_candidate_benchmark.perf) · [BLAS .perf](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203/sections/blas/136043_python3.10.perf)

## 复现

在有物理 GPU3 和内核日志访问权限的环境中执行，`--out` 使用新目录。验证脚本持有既有 GPU3 锁、执行健康检查并清除选核实验开关。

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict1143_mmac_20261203
python3 -B -u ../verify.py --out replay_01 \
  --old ../strict0622_20261203/production_benchmark --new candidate_benchmark \
  --query candidate_query_test --id 1143 --guard-id 1137 1144 \
  --boundary 23 1 6144 7168 --boundary 25 1 6144 7168 --rounds 3
```
