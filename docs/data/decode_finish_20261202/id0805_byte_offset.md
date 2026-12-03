# ID0805 的 5015 访存与同步优化

gfx936 的 BF16 NN Decode 在 G32、M64、N2048、K4096 上沿用 5015 单次发射和 64×128×32 tile。正式验收中每次发射节省 3.581 µs，耗时下降 0.83%。以冻结 GroupedGEMM 431.672 µs 为基准，吞吐比从 0.997316 升至 1.005635。冻结 Matmul 为 712.560 µs。

## 改动

最快的 GroupedGEMM 算法 11279 在主循环用单个字节偏移读取 B，并在矩阵指令前执行显存等待和工作组同步。5015 的现有完整 tile 分支采用这两处设置。四级 LDS 预取、A 的寻址、K 累加顺序和成对写回沿用原实现。主循环每四个 K32 阶段有八条按字节偏移读取 B 的指令、四条按行索引读取 A 的指令和 64 条 MMAC，使用 93 个 VGPR，零 scratch。启用条件由原有架构、分组数、tile 数和 K 属性决定。[旧版汇编](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203/isa/old.s) · [新版汇编](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203/isa/production.s)

单独更换 B 寻址，两批交错对照的汇总耗时分别下降 1.654 和 0.711 µs。在此基础上将稳态循环的等待和同步移到本轮 MMAC 前，三个配对轮次又分别省下 1.847、1.360 和 1.904 µs。

## 计时与精度

单位为 µs。每个进程预热 10 次，取三组各 20 次连续发射的平均耗时，再取中位数。每轮运行四个独立进程，每臂取两个进程的中位数。每批汇总取该臂全部六个进程的中位数。所有 CK 计时均使用正式 benchmark、默认 selector，无实例强制开关。

| 构建与顺序 | 轮次 | 原 5015 | 新 5015 | 冻结 BLAS / 新 CK |
|---|---:|---:|---:|---:|
| 隔离构建，旧新新旧 | 1 | 433.088 | 428.970 | 1.006299 |
| | 2 | 433.617 | 429.945 | 1.004016 |
| | 3 | 433.622 | 429.485 | 1.005093 |
| 独立复测，新旧旧新 | 1 | 433.252 | 430.472 | 1.002787 |
| | 2 | 432.848 | 429.052 | 1.006106 |
| | 3 | 433.310 | 430.305 | 1.003177 |
| 仓库正式构建，旧新新旧 | 1 | 433.357 | 428.957 | 1.006328 |
| | 2 | 432.918 | 429.681 | 1.004634 |
| | 3 | 432.353 | 429.433 | 1.005214 |
| 正式构建汇总 | | **432.834** | **429.253** | **1.005635** |

GPU3 同卡重放归档的 GroupedGEMM 算法 11279，三轮 CK / BLAS 耗时依次为 429.402 / 431.128、430.936 / 432.152、430.616 / 431.664 µs。按两边各自的三轮中位数计算，现场吞吐比为 1.002434。[现场对照](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203/live/report.json)

ID0805 连续三次逐一比较全部 4,194,304 个输出，最大绝对误差为零。ID0621、ID0812 及六个边界也通过三次全输出和红区检查。边界分别改动 G 至 31、33，M 至 63、65，N 至 1920，K 至 4032。设备参数查询通过。逐项核对 gfx936 和 gfx938 各 1,004 个设备入口的机器码，每个架构仅目标内核发生变化。GPU 实测限于物理卡 3，三批新旧 CK 对照和现场 BLAS 对照的 65 次调用前后均通过健康门禁。[正式验收日志](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203/official/report.json) · [机器码范围](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203/isolation.json) · [数据汇总](/workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203/summary.json)

## 复现

在归档目录执行以下命令，使用新的输出目录名。脚本校验基线和正式程序的 SHA256，并沿用 Decode 的物理 GPU3 锁和内核日志检查。

```bash
cd /workspace/bf16_nn_steady_release/decode_finish_20261202/strict0805_byte_offset_20261203
bash replay.sh replay_01
python3 -B -u live_pair.py run --out live_01
```
