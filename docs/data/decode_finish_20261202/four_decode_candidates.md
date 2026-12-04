# 四条 Decode 的同步与写回实验

0622 通过独立正式复验后，以本地提交 `49f2903` 的正式 benchmark 为对照。四个目标的候选在独立目录增量编译，均走默认 selector。所有候选均保留为实验用。每个候选的三轮中位数均高于各自的冻结 BLAS 耗时。

| ID / 实例 | 候选改动 | 旧 CK 汇总 ms | 候选三轮 ms | 候选汇总 ms | 候选相对旧 CK 耗时 | 冻结 BLAS ms | 候选 R |
|---|---|---:|---|---:|---:|---:|---:|
| 0621 / 5015 | 固定 K 启动少一次 CTA 同步 | 0.128120 | 0.128371 / 0.127373 / 0.127315 | 0.127451 | −0.52% | 0.126824 | 0.995080 |
| 0805 / 5015 | 同上，沿用正式版成对写回 | 0.433344 | 0.432996 / 0.432642 / 0.433190 | 0.432922 | −0.10% | 0.431672 | 0.997112 |
| 0639 / 5013 | 四片输出共用一对 LDS 等待 | 0.054308 | 0.054920 / 0.055120 / 0.054871 | 0.054936 | +1.16% | 0.054144 | 0.985578 |
| 1143 / 5008 | 单行输出省去写回入口的额外同步 | 1.616783 | 1.615000 / 1.613150 / 1.613792 | 1.614625 | −0.13% | 1.609095 | 0.996575 |

同卡 GPU3，每个进程预热 10 次后取三个连续 20 次完整任务样本的中位数，每轮按旧、新、新、旧交错。汇总取每臂六个进程的中位数。四条目标和九条边界、守卫均通过三次全输出与红区检查，查询通过 `DEVICE_ARGS_QUERY_PASS`。全部 62 次调用前后 GPU3 空闲、Normal，内核日志无新增匹配故障。[逐轮新旧原始数据、验证及门禁](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict_remaining_20261203/abba/report.json) · [汇总](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict_remaining_20261203/summary.json)

## 汇编和归因

0621 与 0805 均仅去掉固定阶段启动处相邻的第二个屏障，保留 wave 优先级策略。两边 VGPR 均为 93。0621 和 0805 各自仅有两轮比对照快。0639 将四片无填充布局放入 32 KiB LDS，CPU 逐字节验证读写视图均覆盖全部 32,768 字节且各自恰好一次。ISA 中，最后的操作数读取与首次写回之间保留了 CTA 屏障，输出重排保留 LDS 完成等待。性能回退的三个轮次方向一致。1143 使用单行直接写回，尾部仍有全局加载完成等待和 CTA 同步，额外的写回入口屏障去掉一个。它的候选比旧 CK 每轮均快，离冻结 BLAS 仍差约 5.53 µs。各项检查与 gfx936 完整汇编位于实验目录。[汇编与 CPU 地址检查](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict_remaining_20261203/audit_isa.py) · [汇编摘要](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict_remaining_20261203/isa_summary.json)

## 复现

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict_remaining_20261203
python3 -B audit_isa.py
python3 -B -u ../verify.py --out replay_01 --old ../strict0622_20261203/production_benchmark \
  --new candidate_benchmark --query candidate_query_test --id 621 805 639 1143 \
  --guard-id 620 622 638 1137 1144 --boundary 31 64 1024 2048 --boundary 33 64 2048 4096 \
  --boundary 9 256 1024 2048 --boundary 25 1 6144 7168 --rounds 3
```
