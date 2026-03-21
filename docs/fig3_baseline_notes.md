# 图 3 基线复现说明

## 当前密集测试结果

- 密集采样结果目录：
  `results/fig3_baseline/20260321_1646_dense_13p5_15p0_step0p1/`
- 图片文件：
  `results/fig3_baseline/20260321_1646_dense_13p5_15p0_step0p1/fig3_baseline.png`
- 数据文件：
  `results/fig3_baseline/20260321_1646_dense_13p5_15p0_step0p1/fig3_baseline.csv`

## 为什么当前的 pre-FEC 曲线看起来还不像论文里的曲线

当前这条 `pre-FEC` 曲线的大方向是对的，但它还不是一条足够稳定、可以直接拿来和论文图对照的“论文级”曲线。主要原因有下面几点。

### 1. 现在每个 SNR 点的样本量还比较小

当前每个 SNR 点只统计了：

- `total_blocks = 12`
- `total_bits = 49152`

当 BER 量级还在 `1e-2` 左右时，这样的样本量会带来比较明显的统计波动，所以曲线上下抖动是正常现象。

例如：

- `13.8 dB`: `1.0518e-02`
- `13.9 dB`: `1.0661e-02`
- `14.0 dB`: `8.9315e-03`
- `14.1 dB`: `9.1553e-03`

真正的理论 AWGN 曲线应当是平滑且单调下降的。现在这些局部“回升”更像是采样不足造成的随机抖动，而不一定意味着实现有问题。

### 2. 当前停止条件更适合快速 CPU 检查，不适合画平滑的未编码参考曲线

脚本现在的停止逻辑，是当某个 SNR 点累计到足够多的 `post-FEC` 错误后就停止。这个逻辑对快速检查 FEC 侧趋势是有用的，但它并不能保证 `pre-FEC` 那一侧已经累计了足够多的总比特数，因此画不出特别平滑的参考曲线。

换句话说，当前配置：

- 适合快速看趋势
- 还不够适合画论文风格的 `pre-FEC`

### 3. 论文里使用的 SNR 定义可能和当前脚本不完全一致

即使当前 AWGN 仿真本身没有问题，论文横轴上的 `SNR[dB]` 也不一定和当前脚本使用的是同一种定义。

常见的差异包括：

- `Es/N0` 和 `Eb/N0`
- 符号 SNR 和比特 SNR
- 通信系统里的接收端等效 SNR 定义
- 光通信论文里常见的 OSNR 或带宽归一化定义

如果 SNR 定义不一致，那么即便曲线形状是对的，`pre-FEC` 曲线也会整体向左或向右平移，因此看起来就和论文不一致。

### 4. 当前脚本使用的是理想 16QAM 硬判决链路

当前 `pre-FEC` 是按照下面这条理想链路统计出来的：

- 理想 Gray 映射 `16QAM`
- `AWGN`
- 最近邻硬判决解调

如果论文里的实验前端还包含额外的实现效应、滤波假设或不同的功率归一化方式，那么最终得到的 `pre-FEC` 曲线就不会和这里完全重合。

## 基于这 16 个密集点，我目前的判断

从这次 16 个点的密集测试结果来看：

- `pre-FEC` 总体上会随着 SNR 提高而下降。
- `No SPR` 始终低于 `pre-FEC`，说明 FEC 链路整体行为是合理的。
- `pre-FEC` 里仍然存在一些局部不单调的小波动，这更像是统计量不够，而不像 AWGN 链路本身坏掉了。

所以目前的证据更偏向于说明：

- 每个点的统计比特数还不够多
- 同时也可能存在和论文横轴定义不一致的问题

而不是说明：

- 未编码 BER 的计算公式或实现本身有根本性错误

## 如果想得到更像论文的 pre-FEC 曲线，下一步建议

如果目标是更公平地把未编码曲线和论文放在一起比较，下一轮建议这样做：

- 明显增大 `max_blocks`
- 提高停止统计所需的错误数
- 额外叠加一条纯理论 `16QAM/AWGN` 的参考曲线

这样就能更快判断当前差异主要来自：

- Monte Carlo 统计噪声
- 还是 SNR 定义不一致

## 测试与运行命令

当前这套图 3 基线复现代码，可以使用下面这些命令进行验证和复现。

运行测试：

```powershell
python -m pytest tests/test_fig3_baseline.py -q
```

检查脚本语法：

```powershell
python -m py_compile scripts\reproduce_fig3_baseline.py
```

运行当前的密集采样示例：

```powershell
.conda\envs\ofec-dev\python.exe scripts\reproduce_fig3_baseline.py --h 1 --snr-min 13.5 --snr-max 15.0 --snr-step 0.1 --target-post-ber 1e-5 --min-post-errors 20 --max-blocks 22 --batch-blocks 4 --seed 42 --tag dense_13p5_15p0_step0p1 --no-plot
```

基于已有 JSON 重新生成图片：

```powershell
@'
import json
from pathlib import Path
from scripts.reproduce_fig3_baseline import write_plot
base = Path('results/fig3_baseline/20260321_1646_dense_13p5_15p0_step0p1')
payload = json.loads((base / 'fig3_baseline.json').read_text(encoding='utf-8'))
write_plot(payload['results'], base / 'fig3_baseline.png')
'@ | python -
```

断点续跑示例：

```powershell
.conda\envs\ofec-dev\python.exe scripts\reproduce_fig3_baseline.py --h 1 --snr-min 13.5 --snr-max 15.0 --snr-step 0.1 --target-post-ber 1e-5 --min-post-errors 200 --max-blocks 5000 --batch-blocks 4 --seed 42 --tag dense_err200_max5000 --no-plot
```

如果运行中断，可用结果目录继续：

```powershell
.conda\envs\ofec-dev\python.exe scripts\reproduce_fig3_baseline.py --h 1 --snr-min 13.5 --snr-max 15.0 --snr-step 0.1 --target-post-ber 1e-5 --min-post-errors 200 --max-blocks 5000 --batch-blocks 4 --seed 42 --resume --resume-dir results\fig3_baseline\20260321_1724_dense_err200_max5000 --no-plot
```
