# Fig.3 仿真加速说明

## 文档范围
这份文档记录本次 Fig.3 baseline 仿真链路的改动内容、验证方式、实际提速幅度，以及后续仍可继续优化的方向。

## 前后 benchmark 对比
参考环境：
- Python：`.conda/envs/ofec-dev/python.exe`
- Device：`cpu`
- 旧参考数据：`results/fig3_baseline/20260322_0240_h2_1385_1430/fig3_baseline.json`
- 新默认后端：`syndrome_lut`

对齐配置：
- `--snr-min 13.7 --snr-max 14.3 --snr-step 0.1`
- `--h 10 --min-post-errors 2000 --max-blocks 30000`
- `--batch-blocks 16 --seed 42 --device cpu`

关键对比结果：

| SNR (dB) | 指标 | 旧结果 | 新结果 | 提升 |
| --- | --- | ---: | ---: | --- |
| 13.7 | `total_blocks` | 192 | 192 | 语义一致 |
| 13.7 | `post_fec_errors` | 4402 | 4402 | 语义一致 |
| 13.7 | `decode_sec` | 129.9950 | 1.5764 | 约 `82.5x` |
| 13.7 | `elapsed_sec` | 143.3825 | 7.1885 | 约 `19.9x` |
| 13.8 | `total_blocks` | 368 | 368 | 语义一致 |
| 13.8 | `post_fec_errors` | 3635 | 3635 | 语义一致 |
| 13.8 | `decode_sec` | 259.6085 | 4.8157 | 约 `53.9x` |
| 13.8 | `elapsed_sec` | 275.4728 | 5.5828 | 约 `49.3x` |

补充说明：
- 新实现第一次启动时，`codec_init_sec` 里仍有一次 BCH 查表构建开销，约 `5.13s`
- 同一 Python 进程里跑第二个点时，`codec_init_sec` 会下降到约 `0.0016s`
- 因此，长 sweep 下的稳定收益通常比“首个点”看起来更好

## 这次改了什么
- 将 encoder/decoder 的内部状态从 Python 字典改为 dense NumPy 存储
- 将 decoder 的窗口上移改为逻辑头指针推进，避免整窗重建
- 新增 `BCH` 后端抽象
- 保留 `galois` 参考后端
- 新增默认快速后端 `syndrome_lut`
- checkpoint 升级为 `version = 2`
- 脚本新增：
  - `--device {cpu,cuda}`
  - `--bch-backend {syndrome_lut,galois}`
- 新增 CUDA demod 路径，但当前 BCH/iBDD 主体仍在 CPU

## 为什么会快
这次主要不是“脚本层小优化”，而是直接打掉了真正的热点：

1. 原始热点是 `galois.BCH.decode()`
2. H 大时，每个 block 都要做大量 component BCH 解码
3. 原本 decoder 还有 Python 层窗口搬移和状态访问成本

现在的主要收益来自两件事：
- 用 dense/ring-buffer 结构替换 Python 字典状态
- 用针对 `BCH(255,239,t=2)` 的 syndrome lookup 后端替代通用 `galois` 解码路径

## 验证结果
执行命令：

```bash
python -m pytest tests/test_encoder.py tests/test_decoder.py tests/test_fig3_baseline.py -q
```

结果：

```text
28 passed, 1 skipped
```

验证内容包括：
- encoder/decoder 单元测试
- Fig.3 小规模 golden reference
- 新 checkpoint 格式 round-trip
- `syndrome_lut` 与 `galois` 在同 seed 下的结构化结果一致性

已确认保持一致的字段包括：
- `pre_fec_errors`
- `post_fec_errors`
- `pre_fec_ber`
- `post_fec_ber`
- `total_blocks`
- `emitted_blocks`
- `flush_blocks`
- `stop_reason`

## CPU / GPU 使用建议
推荐默认运行方式：

```bash
--device cpu --bch-backend syndrome_lut
```

参考核对方式：

```bash
--device cpu --bch-backend galois
```

当前 CUDA 路径的定位：
- 主要覆盖信道和硬判决中的可向量化部分
- BCH encode/decode 和 iBDD 主体仍在 CPU
- 所以当前版本最大的收益来自快速 BCH 后端，而不是 GPU

## 还可以继续怎么提速
下面这些方向都还有进一步优化空间。

### 1. 缓存 BCH 查表
当前第一次启动仍有约 5 秒的一次性初始化成本。

后续可做：
- 把 syndrome LUT 落盘缓存
- 启动阶段预热，避免首个 SNR 点承担全部初始化开销

### 2. 进一步压缩 decoder 调度开销
虽然当前大头已经解决，但高 H 时逐 stage 的 Python 控制流仍有成本。

后续可做：
- 把 stage 调度进一步下沉到 NumPy/Numba
- 继续预计算 front/back 索引，减少运行时索引开销

### 3. 更深度地用 GPU
目前 GPU 只覆盖了局部向量化路径。

后续可做：
- 批量 component codeword 装配上 GPU
- BCH syndrome 计算和查表做 GPU 批处理
- 减少 CPU/GPU 之间的数据来回搬运

### 4. 多进程并行扫 SNR
当前仍是单进程顺序扫点。

后续可做：
- 不同 SNR 点并行
- 多 seed 并行后聚合
- 对长 sweep，墙钟时间还会继续下降

### 5. 更激进的底层 BCH 实现
当前 `syndrome_lut` 已经够快，但还不是终点。

后续可做：
- 评估 AFF3CT 或其他 C/C++ 后端
- 评估 Cython/Numba 化的 BCH 内核
- 对照你提供的 `Hard_Decision` 代码，看是否能抽取更底层高性能实现

### 6. 优化实验停止策略
当前仍保持原始停止语义，优先保证结果口径一致。

后续可做：
- 结合误码统计置信区间做动态停止
- 在高 SNR 区域减少明显无效的仿真块数

## 当前推荐命令
如果你现在要直接跑长 sweep，建议用：

```bash
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.7 --snr-max 14.3 --snr-step 0.1 --h 10 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 16 --seed 42 --tag h2_1385_1430 --no-plot --device cpu --bch-backend syndrome_lut
```

## 延伸阅读
如果你想专门理解 `syndrome_lut` 的算法原理、数据结构和代码实现细节，可以继续看：

- `docs/syndrome_lut_bch_technical_note.md`

## 2026-03-28 第二阶段实现补充
这一轮继续落实了“块内 / stage 内 32 行并行”和“SNR 点并行”两条主线，但默认串行参考路径仍然保留。

### 已实现内容
- `scripts/reproduce_fig3_baseline.py`
  - 新增 `--parallel-mode {serial,snr,batched}`
  - 新增 `--codec-mode {serial,batched}`
  - 新增 `--workers`
  - 新增 `--device-pool`
- `run_sweep()` 已支持 `parallel-mode=snr`
  - 不同 SNR 点通过多进程分发
  - 结果按原始 SNR 顺序汇总
  - seed 仍沿用 `seed + idx`
  - resume 仍支持跳过已完成 SNR 点
- BCH 后端新增批量接口
  - `encode_many(info_batch)`
  - `decode_many(codeword_batch)`
- encoder 新增 batched 执行路径
  - 单个输入块内 32 条 component codeword 改为批量组装与批量 BCH encode
- decoder 新增 batched 执行路径
  - 单个 hard stage 内 32 条 component codeword 改为批量 assemble / batch decode / batch writeback

### 当前验证结论
- 已通过的轻量验证：
  - `tests/test_fig3_baseline.py::test_parse_args_supports_parallel_and_codec_modes`
  - `tests/test_fig3_baseline.py::test_run_sweep_parallel_snr_matches_serial_order`
  - `tests/test_fig3_baseline.py::test_run_sweep_resume_skips_completed_points`
  - `python -m py_compile` 已覆盖本轮修改的核心代码与测试文件
- 当前机器上的限制：
  - 在当前 shell 里，`EBCH256_239` 的真实初始化会长时间卡住，因此这轮还没完成依赖真实 `galois/syndrome_lut` 初始化的重型回归与 benchmark
  - 这意味着本轮“接口、调度、静态校验”已经完成，但 batched codec 的真实性能数据还需要在可正常初始化 eBCH 的环境里补跑

### 推荐的下一步实测命令
建议优先在你平时跑仿真的 `ofec-research` 环境里补下面 3 组：

```bash
python scripts/reproduce_fig3_baseline.py --snr-list 13.9 --h 10 --min-post-errors 1000 --max-blocks 60000 --batch-blocks 16 --seed 42 --device cpu --bch-backend syndrome_lut --parallel-mode serial --codec-mode serial --no-plot
python scripts/reproduce_fig3_baseline.py --snr-list 13.9 --h 10 --min-post-errors 1000 --max-blocks 60000 --batch-blocks 16 --seed 42 --device cpu --bch-backend syndrome_lut --parallel-mode batched --codec-mode batched --no-plot
python scripts/reproduce_fig3_baseline.py --snr-list 13.8,13.9,14.0 --h 10 --min-post-errors 1000 --max-blocks 60000 --batch-blocks 16 --seed 42 --device cpu --bch-backend syndrome_lut --parallel-mode snr --codec-mode batched --workers 3 --no-plot
```

### 仍待补充的验证
- `EBCH256_239.encode_many/decode_many` 与单条接口逐项一致
- batched encoder 与 serial encoder 同输入逐块一致
- batched decoder 与 serial decoder 同输入流逐块一致
- `13.9/14.0 dB` 在 `batched` 与 `snr + batched` 下的 `decode_sec` 和 `elapsed_sec` 实测收益

## 2026-03-30 MC v2 实测补充
下面这组结果统一基于 `13.9 dB, H=10, min-post-errors=1000, max-blocks=120000, batch-blocks=16, seed=42, device=cpu, bch-backend=syndrome_lut`。

### 基线与可接受 MC 参数
- `serial`
  - `elapsed_sec = 897.52`
  - `measurement_bits_per_sec = 85122.01`
  - `post_fec_ber = 1.3089246461505468e-05`
- `batched`
  - `elapsed_sec = 408.00`
  - `measurement_bits_per_sec = 187253.61`
  - `post_fec_ber = 1.3089246461505468e-05`
- `mc, workers=5, mc-warmup-blocks=101, mc-measure-blocks=4096`
  - `elapsed_sec = 236.73`
  - `measurement_bits_per_sec = 413063.59`
  - `post_fec_ber = 1.3243501418967033e-05`
  - 相对 `batched` 误差 `1.18%`
- `mc, workers=5, mc-warmup-blocks=202, mc-measure-blocks=8192`
  - `elapsed_sec = 415.69`
  - `measurement_bits_per_sec = 242158.50`
  - `post_fec_ber = 1.5427668889363606e-05`
  - 相对 `batched` 误差 `17.87%`
- `mc, workers=10, mc-warmup-blocks=101, mc-measure-blocks=4096`
  - `elapsed_sec = 236.40`
  - `measurement_bits_per_sec = 425816.85`
  - `post_fec_ber = 1.0102987289428711e-05`
  - 相对 `batched` 误差 `22.83%`
- `mc, workers=10, mc-warmup-blocks=202, mc-measure-blocks=8192`
  - `elapsed_sec = 414.79`
  - `measurement_bits_per_sec = 242685.44`
  - `post_fec_ber = 1.4762083689371744e-05`
  - 相对 `batched` 误差 `12.78%`

### 当前结论
- 若按“`workers=5` 误差不超过 `25%`、`workers=10` 误差不超过 `35%`”作为工程验收线，上面 4 组 `mc` 都可接受。
- 若优先看“最稳妥”，当前首选是 `workers=5, mc-warmup-blocks=101, mc-measure-blocks=4096`。
- 若优先看“最快”，当前首选是 `workers=10, mc-warmup-blocks=101, mc-measure-blocks=4096`。
- 分析结果表明，这一批 `mc` 偏差已经属于“独立 chunk + 有限 measurement bits + stop 粒度”带来的统计偏差，不再是旧版那种把 warmup/flush 混入 BER 的口径错误。

### 当前最快的仿真指令
如果目标是“在当前已验证可接受的参数里尽量快”，推荐：

```bash
python scripts/reproduce_fig3_baseline.py --snr-list 13.9 --h 10 --min-post-errors 1000 --max-blocks 120000 --batch-blocks 16 --seed 42 --device cpu --bch-backend syndrome_lut --parallel-mode mc --codec-mode batched --workers 10 --device-pool cpu,cpu,cpu,cpu,cpu,cpu,cpu,cpu,cpu,cpu --mc-warmup-blocks 101 --mc-measure-blocks 4096 --no-plot --no-progress
```

如果目标是“尽量稳而且仍显著快于 batched”，推荐：

```bash
python scripts/reproduce_fig3_baseline.py --snr-list 13.9 --h 10 --min-post-errors 1000 --max-blocks 120000 --batch-blocks 16 --seed 42 --device cpu --bch-backend syndrome_lut --parallel-mode mc --codec-mode batched --workers 5 --device-pool cpu,cpu,cpu,cpu,cpu --mc-warmup-blocks 101 --mc-measure-blocks 4096 --no-plot --no-progress
```

### 如果目标是探到 1e-9 量级
下面按 measurement bits/s 做粗估，假设真实 post-FEC BER 约为 `1e-9`。

- 若只要求“期望看到 1 个 post-FEC error”
  - 需要约 `1e9 measurement bits`
  - 用最快配置约 `39.1 分钟`
  - 用更稳妥的 `workers=5` 配置约 `40.4 分钟`
- 若要求“期望看到 10 个 post-FEC errors”
  - 需要约 `1e10 measurement bits`
  - 用最快配置约 `6.52 小时`
  - 用更稳妥的 `workers=5` 配置约 `6.72 小时`
- 若希望统计相对误差约 `30%`
  - 需要约 `11` 个 errors
  - 用最快配置约 `7.18 小时`
- 若希望统计相对误差约 `10%`
  - 需要约 `100` 个 errors
  - 用最快配置约 `65.2 小时`
  - 用更稳妥的 `workers=5` 配置约 `67.3 小时`

### 对 1e-9 估时的解释
- 这些时间都是粗估，前提是目标工作点的真实 BER 真的在 `1e-9` 量级附近。
- 若真实 BER 比 `1e-9` 更低，实际时间会更长。
- `mc` 仍有 chunk 边界、stop overshoot、worker 调度等损耗，所以真实墙钟时间通常只会比这里更长，不会明显更短。
- 如果后续要做论文级更稳的 `1e-9` 结果，仅靠 brute-force 数错误成本会非常高，建议同时考虑更激进的并行、改进的停止规则，甚至 rare-event 类方法。

## 后续 TODO：C++ / CUDA 底层重构
这部分目前只作为明确的后续待办记录，不在这一轮直接实现。

### 为什么这一轮先不改
- 当前 `serial / batched / mc v2` 的统计口径和误差边界刚刚稳定下来，继续在现有 Python 逻辑上直接替换底层，容易把已经验证通过的行为再次扰动。
- 目前的实验主线已经能支持一批较重参数的 CPU 仿真，并且 `mc v2` 已经达到了当前可接受误差范围，短期内更适合先做大批量实验。
- 真正有价值的 C++ / CUDA 重构不应是“局部补丁”，而应把 BCH 后端、窗口数据结构、stage 内批处理、GPU 常驻数据这些边界一次设计清楚。

### 为什么后续值得做
- 当前瓶颈仍主要在 `decode_sec`，而这部分还没有真正搬到 GPU。
- 仅靠当前 Python + CPU 并行，想把目标推进到论文级更稳的 `1e-9` 区域，墙钟时间仍然很长。
- 如果后续进入大批量实验阶段，继续演进为 C++ / CUDA 后端才有机会逼近论文里提到的高吞吐实现。

### 后续建议的技术路线
- 优先延续当前 `syndrome_lut` 的固定码型专用思路，而不是直接把通用 BCH 代数解码原样嵌进项目。
- 先做 CPU 原生后端：
  - 预构建一次上下文
  - 提供 `decode_one()` 和 `decode_many()`
  - 避免重复初始化 GF / LUT / 生成多项式
- 再做 CUDA 路线：
  - batch syndrome 计算
  - batch LUT lookup
  - component codeword 的 batch assemble / writeback
  - 尽量让窗口状态与中间张量常驻 GPU

### 当前决策
- 这一轮先不改 C++ / CUDA 底层。
- 等后续需要跑更大规模实验、且现有 CPU 方案确实成为主要瓶颈时，再单独开一轮设计和重构。
