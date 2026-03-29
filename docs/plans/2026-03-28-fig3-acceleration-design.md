# Fig.3 基线仿真加速设计记录

## 目标
在不改变 CPU 同 seed 语义结果的前提下，加速 `scripts/reproduce_fig3_baseline.py`。

这里的“不改变语义”具体指：
- BER 结果不变
- `total_blocks`、`post_fec_errors`、`stop_reason` 等统计字段不变
- 新 checkpoint 的恢复语义不变

## 本次改动概述
- 将 encoder/decoder 内部的 tuple-key 字典状态改为 dense NumPy 存储。
- 将 decoder 的整窗上移改为逻辑头指针移动，避免每次都重建整张窗口。
- 引入版本化 checkpoint 格式，适配新的 dense 状态导出/恢复。
- 为脚本加入 `--device`，支持 `cpu/cuda` 两种路径。
- 引入 BCH 后端抽象：
  - `syndrome_lut`：默认快速后端
  - `galois`：参考后端，用于交叉验证

## 为什么之前慢
本轮实现前后的 profile 结果表明，真正的主瓶颈并不在 AWGN 或绘图，而在 BCH/iBDD 解码路径：
- `galois.BCH.decode()` 是最重的热点
- H 较大时，每个 block 需要执行大量 component BCH 解码
- 原始实现里 decoder 窗口还存在 Python 层状态搬移成本

因此，本次提速分成两层：
1. 先把 Python 层状态结构改成 dense/ring-buffer 形式
2. 再把 BCH 后端从通用 `galois` 调用切换为针对 `BCH(255,239,t=2)` 的快速 syndrome lookup 实现

## 正确性策略
- 保留 `galois` 后端作为参考实现，不把快速后端当成唯一真值来源。
- 为 `simulate_snr_point()` 和 `run_sweep()` 固定小规模 golden reference。
- 对 `syndrome_lut` 和 `galois` 跑同 seed 等价测试，要求结构化结果字段一致。
- timing 字段允许变化，但语义字段必须一致。

## 实际提速结果
参考旧数据：
- `results/fig3_baseline/20260322_0240_h2_1385_1430/fig3_baseline.json`

对齐配置：
- `--snr-min 13.7 --snr-max 14.3 --snr-step 0.1`
- `--h 10 --min-post-errors 2000 --max-blocks 30000`
- `--batch-blocks 16 --seed 42 --device cpu`

关键对比：
- `13.7 dB`
  - `decode_sec`：`129.9950s -> 1.5764s`
  - 约提升 `82.5x`
  - `elapsed_sec`：`143.3825s -> 7.1885s`
  - 约提升 `19.9x`
- `13.8 dB`
  - `decode_sec`：`259.6085s -> 4.8157s`
  - 约提升 `53.9x`
  - `elapsed_sec`：`275.4728s -> 5.5828s`
  - 约提升 `49.3x`

同时，关键语义字段保持一致：
- `total_blocks` 一致
- `post_fec_errors` 一致
- `pre_fec_ber/post_fec_ber` 一致
- `stop_reason` 一致

## 实现要点
### 1. Encoder/Decoder 状态重构
- encoder 只保留最近需要访问的有限行窗口，而不是无限增长的 Python 字典。
- decoder 使用固定窗口数组加逻辑头指针，`_shift_window_up_by_two_rows()` 变成常数级状态推进。

### 2. BCH 快速后端
- 新增 `syndrome_lut` 后端，针对 `BCH(255,239,t=2)` 预构建有限距离 syndrome 查找表。
- 默认运行走 `syndrome_lut`，但保留 `galois` 后端做正确性对照。
- 这样做不需要引入新的原生编译依赖，仍然保持环境可移植。

### 3. 脚本接口升级
- 新增 `--device {cpu,cuda}`
- 新增 `--bch-backend {syndrome_lut,galois}`
- checkpoint 升级为 `version = 2`

## 已完成验证
- 运行：
  - `python -m pytest tests/test_encoder.py tests/test_decoder.py tests/test_fig3_baseline.py -q`
- 结果：
  - `28 passed, 1 skipped`

验证覆盖包括：
- encoder/decoder 基本正确性
- Fig.3 小规模 golden reference
- 新 checkpoint 格式 round-trip
- `syndrome_lut` 与 `galois` 后端的同 seed 一致性

## 目前仍可继续优化的方向
下面这些方向都还有进一步提速空间。

### 1. 降低首次启动成本
当前第一次新建 BCH 快速后端时，仍然有一次性建表成本，主要体现在 `codec_init_sec`。

可改进方式：
- 将 syndrome LUT 持久化到本地缓存文件，避免每次新 Python 进程都重建
- 在脚本启动时提前构建一次，避免首个 SNR 点单独承担全部初始化开销

### 2. 继续压缩 decoder 的 Python 控制流
虽然 BCH 已经大幅提速，但 H 很大时，decoder 的逐 stage、逐 row 调度仍有 Python 循环成本。

可改进方式：
- 将部分 stage 调度逻辑继续向 NumPy/Numba 下沉
- 预打平更多 front/back 坐标，减少重复索引计算

### 3. 真正利用 GPU
目前 `--device cuda` 只覆盖信道和硬判决中的可向量化部分，BCH/iBDD 主体仍在 CPU。

可改进方式：
- 将 component codeword 的批量装配迁移到 GPU tensor
- 尝试把 BCH syndrome 计算和查表改成 GPU 友好的批处理形式
- 如果后续使用 PyTorch/CUDA kernel 或 Triton，可以进一步减少 CPU-GPU 往返

### 4. 多 SNR / 多 seed 并行
当前脚本仍是单进程顺序扫点。

可改进方式：
- 不同 SNR 点并行
- 多 seed 并行后再聚合结果
- 对长 sweep，墙钟时间还能继续明显下降

### 5. 更激进的 BCH 后端
当前 `syndrome_lut` 已经足够快，但还不是理论极限。

可改进方式：
- 评估 C++/AFF3CT 风格后端并通过 Python 绑定接入
- 评估是否把现有 LUT/纠错逻辑进一步改写为 Cython/Numba/JIT 版本
- 对照你提供的 `Hard_Decision` 参考实现，确认是否能复用其中更底层的高性能实现

### 6. 更适合实验流程的停止策略
当前仍保持原有停止规则，优先保证语义一致。

可改进方式：
- 在不破坏论文口径的前提下，考虑更合理的批量停止条件
- 例如按置信区间或动态误码数阈值停止，以减少高 SNR 区域的无效仿真时间

## 当前建议
如果你现在主要目标是尽快跑完长 sweep，建议优先使用：

```bash
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.7 --snr-max 14.3 --snr-step 0.1 --h 10 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 16 --seed 42 --no-plot --device cpu --bch-backend syndrome_lut
```

如果要做结果交叉核对，再改成：

```bash
--bch-backend galois
```

## 延伸阅读
如果你想进一步理解 `syndrome_lut` 的原理、三张表的结构，以及它为什么能把 BCH 解码变成查表问题，可以看：

- `docs/syndrome_lut_bch_technical_note.md`

## 2026-03-28 第二阶段实施记录
基于后续确认“encoder 单块 32 行、decoder 单 stage 32 行允许并行”，本设计已经继续推进到第二阶段实现，具体决策如下：

### 本轮已落地的实现决策
- 默认参考路径继续保留 `serial`
- 新增 `parallel-mode=snr`
  - 用多进程按 SNR 点分发任务
  - 保持 `seed + idx`
  - 汇总时按原始 SNR 顺序写回结果
- 新增 `parallel-mode=batched`
  - 单点 sweep 仍是单进程
  - 但 encoder/decoder 内部改走 batched codec 路径
- 新增 `codec-mode={serial,batched}`
  - 用于支持 `snr + batched` 组合

### 本轮已落地的接口
- `EBCH256_239.encode_many()`
- `EBCH256_239.decode_many()`
- `BCHBackend.encode_many()`
- `BCHBackend.decode_many()`
- `DenseEncoderWindow.assemble_front_bits_batch()`
- `DenseEncoderWindow.write_back_bits_batch()`
- `DenseDecoderWindow.assemble_component_codewords_batch()`
- `DenseDecoderWindow.write_component_codewords_batch()`

### 当前实现边界
- GPU 仍只保留为后续扩展方向，这一轮没有把 codec 主体迁到 CUDA
- `parallel-mode=snr` 已实现并可验证调度语义
- batched codec 代码路径已接通并通过静态编译，但由于当前 shell 中真实 eBCH 初始化异常缓慢，本轮尚未完成重型实测 benchmark

### 下一步建议
- 在可正常初始化 `EBCH256_239` 的环境里优先补完：
  - batched BCH 单测
  - batched encoder/decoder 等价性测试
  - `13.9/14.0 dB` 的 serial vs batched vs snr+batched benchmark
