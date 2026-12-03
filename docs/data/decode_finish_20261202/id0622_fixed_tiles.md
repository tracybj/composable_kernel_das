# ID0622 的固定八 tile 寻址

正式采用。gfx936 BF16 NN 的 6116 保留原有 128×128 主块与 64×128 尾块。每组八个 N tile 时将除数编译为常量，其余组内 tile 数保留运行时分支。旧、新专用核的静态指令数分别为 1754、1729。动态倒数指令由一条减为零，VGPR 均为 154。冻结 GroupGEMM 用时 0.1444479972 ms。

| GPU3 三轮交错，ms | 第一轮旧 / 新 | 第二轮旧 / 新 | 第三轮旧 / 新 | 汇总旧 / 新 | 新 R |
|---|---|---|---|---|---:|
| 隔离构建 | 0.144434 / 0.144177 | 0.144653 / 0.143837 | 0.144603 / 0.144118 | 0.144603 / 0.144177 | 1.001880 |
| 正式复验 | 0.144847 / 0.143908 | 0.144501 / 0.143900 | 0.144500 / 0.144182 | 0.144584 / 0.143900 | 1.003808 |

每个进程预热 10 次，三个样本各连续发射 20 次，取中位数。每轮旧、新、新、旧交错。汇总取每臂六个进程的中位数。正式复验的耗时下降 0.47%，最慢一轮比冻结值快 0.266 µs。每批七个目标及边界各通过三次全输出和红区检查，G31、G35 同路径边界两批共六轮各自均快于旧版。G30、G36 检查了选核范围外侧。两批共 88 次 GPU3 门禁通过。[汇总及校验和](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0622_20261203/summary.json) · [动态寻址汇编](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0622_20261203/isa/old_dyn.s) · [固定寻址汇编](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0622_20261203/isa/new_8.s)

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict0622_20261203
python3 -B -u ../verify.py --out replay_01 --old ../strict1132_20261203/production_benchmark \
    --new production_benchmark --query production_query_test --id 622 --guard-id 620 621 \
    --boundary-timing 31 128 1024 2048 --boundary-timing 35 128 1024 2048 \
    --boundary 30 128 1024 2048 --boundary 36 128 1024 2048 --rounds 3
```
