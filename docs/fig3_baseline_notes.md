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

## 脚本参数说明

`scripts/reproduce_fig3_baseline.py` 当前支持下面这些可选参数。

### SNR 扫描相关

- `--snr-list`
  直接指定一组要跑的 SNR 点，格式是逗号分隔的字符串，例如 `13.5,13.8,14.0`。如果传了这个参数，脚本会优先使用这组离散点，不再使用 `--snr-min/--snr-max/--snr-step` 生成范围。

- `--snr-min`
  SNR 扫描起点，单位是 `dB`。当 `--snr-list` 为空时，脚本会从这个值开始生成扫描点。

- `--snr-max`
  SNR 扫描终点，单位是 `dB`。当 `--snr-list` 为空时，脚本会一直生成到这个值为止。

- `--snr-step`
  相邻两个 SNR 点之间的步长，单位是 `dB`。例如 `--snr-min 13.5 --snr-max 15.0 --snr-step 0.1` 会生成 `13.5, 13.6, ..., 15.0`。

### 解码与实验条件相关

- `--h`
  iBDD 的硬判决迭代次数 `H`。这个参数会直接影响窗口大小、译码深度和运行时间。当前你复现论文 `No SPR` 基线时，最常用的是 `H=1`；如果设成 `H=5`，窗口更长、warm-up 更慢，但纠错能力也可能更强。

- `--target-post-ber`
  目标 `post-FEC BER` 阈值。当前脚本里这个参数主要作为实验目标记录保存在结果文件中，便于后续回看命令设置。
  现在脚本已经不再使用它触发提前停止。也就是说，单个 SNR 点是否停止，当前只由以下两类条件决定：
  1. 是否已经累计到足够多的 `post-FEC` 错误，即 `min_post_errors`
  2. 是否已经达到块数上限，即 `max_blocks`

- `--min-post-errors`
  每个 SNR 点至少希望累计到多少个 `post-FEC` 错误。这个参数决定了 BER 估计的统计精度。
  数值越大，统计越稳，但运行越慢。
  例如：
  - `20` 只适合快速看趋势
  - `200` 已经比前者稳定很多
  - `500` 或 `2000` 更适合认真看曲线形状

- `--max-blocks`
  每个 SNR 点最多处理多少个输入块。这里一个输入块是 `3552 bit` 信息块，对应一个 `4096 bit` 编码输出块。
  这个参数是一个“兜底上限”，防止某些点跑太久。如果在达到 `min_post_errors` 之前就先到达这个上限，脚本会因为块数上限而停止。

- `--batch-blocks`
  每一轮内部循环里一次处理多少个输入块。这个参数只影响“分几批处理”，不改变同一个 SNR 点内 encoder/decoder 的连续流式状态。
  一般来说：
  - 设小一点，更适合频繁写 checkpoint
  - 设大一点，循环次数更少，控制开销更低

- `--seed`
  随机种子。脚本会用它初始化随机数生成器，从而尽量保证重复运行时结果可复现。不同 SNR 点内部会在这个基础上再做简单偏移，所以每个点不会完全复用同一组随机序列。

### 输出与目录相关

- `--output-dir`
  正常新开一轮实验时，结果根目录写到哪里。默认是 `results/fig3_baseline`。脚本会在这个目录下再自动创建带时间戳和标签的子目录。

- `--tag`
  给本次运行结果目录加一个可读标签，方便区分不同实验。例如传 `--tag dense_err200_max5000`，最终目录会变成类似 `results/fig3_baseline/20260321_1724_dense_err200_max5000/`。

### 断点续跑相关

- `--resume`
  启用断点续跑模式。启用后，脚本不会新建时间标签目录，而是直接读取已有目录中的 `checkpoint.json` 和已完成结果，继续后面的扫描。

- `--resume-dir`
  指定要续跑的已有结果目录。这个目录里通常应该已经有：
  - `checkpoint.json`
  - 已完成的 `fig3_baseline.csv/json`
  如果参数与 checkpoint 里记录的实验参数不一致，脚本会直接报错，避免把两组不同实验混在一起。

### 绘图相关

- `--plot`
  运行结束后自动生成 `fig3_baseline.png`。这是默认行为。

- `--no-plot`
  运行结束后不画图，只保留 `CSV/JSON` 数据。这个选项适合：
  - 本地先快速出数据
  - 仿真环境里没有 `matplotlib`
  - 想等数据全部跑完后再单独补图

## 参数之间的常见关系

- 如果你传了 `--snr-list`，那么 `--snr-min/--snr-max/--snr-step` 基本就不再起作用。
- `--min-post-errors` 越大，统计越稳，但每个点会更慢。
- `--max-blocks` 只是上限，不代表一定会跑到这么多块。
- 当前脚本已经禁用了 `target_post_ber` 相关的提前停止逻辑，因此它不会再直接影响停止时机。
- `--h` 变大后，窗口更深，早期边界效应更明显，所以停止条件需要更谨慎设置。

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

python reproduce_fig3_baseline.py --snr-list 13.5,14.0,14.3 --h 2 --target-post-ber 1e-8 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 64 --seed 42 --tag h2_err2000_max30000_sparse_13p5_14p0_14p3 --no-plot

## 直接可运行的常用命令

如果你当前工作目录是 `D:\PKU\OFEC\project\ofec-0.1.0`，把已有 JSON 画成图：

```powershell
python scripts\plot_fig3_baseline_json.py results\fig3_baseline\20260322_0134_h2_err2000_max30000_dense_13p5_14p3_step0p05\fig3_baseline.json
```

如果你当前工作目录是 `D:\PKU\OFEC\project`，把已有 JSON 画成图：

```powershell
python ofec-0.1.0\scripts\plot_fig3_baseline_json.py ofec-0.1.0\results\fig3_baseline\20260322_0134_h2_err2000_max30000_dense_13p5_14p3_step0p05\fig3_baseline.json
```

如果你当前工作目录是 `D:\PKU\OFEC\project\ofec-0.1.0`，直接运行仿真脚本：

```powershell
python scripts\reproduce_fig3_baseline.py --snr-min 13.5 --snr-max 14.3 --snr-step 0.05 --h 2 --target-post-ber 1e-8 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 64 --seed 42 --tag h2_err2000_max30000_dense_13p5_14p3_step0p05 --no-plot
```

如果你当前工作目录是 `D:\PKU\OFEC\project`，直接运行仿真脚本：

```powershell
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.5 --snr-max 14.3 --snr-step 0.05 --h 2 --target-post-ber 1e-8 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 64 --seed 42 --tag h2_err2000_max30000_dense_13p5_14p3_step0p05 --no-plot
```

### 带 `cd` 的完整命令

先切到 `D:\PKU\OFEC\project\ofec-0.1.0`，再把已有 JSON 画成图：

```powershell
cd D:\PKU\OFEC\project\ofec-0.1.0
python scripts\plot_fig3_baseline_json.py results\fig3_baseline\20260322_0134_h2_err2000_max30000_dense_13p5_14p3_step0p05\fig3_baseline.json
```

先切到 `D:\PKU\OFEC\project`，再把已有 JSON 画成图：

```powershell
cd D:\PKU\OFEC\project
python ofec-0.1.0\scripts\plot_fig3_baseline_json.py ofec-0.1.0\results\fig3_baseline\20260322_0134_h2_err2000_max30000_dense_13p5_14p3_step0p05\fig3_baseline.json
```

先切到 `D:\PKU\OFEC\project\ofec-0.1.0`，再直接运行仿真脚本：

```powershell
cd D:\PKU\OFEC\project\ofec-0.1.0
python scripts\reproduce_fig3_baseline.py --snr-min 13.5 --snr-max 14.3 --snr-step 0.05 --h 2 --target-post-ber 1e-8 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 64 --seed 42 --tag h2_err2000_max30000_dense_13p5_14p3_step0p05 --no-plot
```

先切到 `D:\PKU\OFEC\project`，再直接运行仿真脚本：

```powershell
cd D:\PKU\OFEC\project
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.7 --snr-max 14.3 --snr-step 0.05 --h 5 --target-post-ber 1e-8 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 64 --seed 42 --tag h2_err2000_max30000_dense_13p5_14p3_step0p05 --no-plot

python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.8 --snr-max 14.3 --snr-step 0.1 --h 10 --min-post-errors 1000 --max-blocks 30000 --batch-blocks 16 --seed 42 --tag h2_1--385_1430 --no-plot --output-dir ofec-0.1.0\results\fig3_baseline
```

## 输出目录说明

- `--output-dir` 默认值是 `results/fig3_baseline`。
- 这个路径是相对“当前工作目录”解析的，不是相对脚本文件 `reproduce_fig3_baseline.py` 解析的。
- 因此，同一条脚本命令，如果你从不同目录启动，结果会写到不同位置。

例 1：当前目录是 `D:\PKU\OFEC\project\ofec-0.1.0`

```powershell
python scripts\reproduce_fig3_baseline.py --tag demo --no-plot
```

默认输出目录会是：

```text
D:\PKU\OFEC\project\ofec-0.1.0\results\fig3_baseline\时间标签_demo\
```

例 2：当前目录是 `D:\PKU\OFEC\project`

```powershell
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --tag demo --no-plot
```

默认输出目录会是：

```text
D:\PKU\OFEC\project\results\fig3_baseline\时间标签_demo\
```

如果你希望无论从哪里启动，都统一写到 `ofec-0.1.0\results\fig3_baseline`，建议显式传入：

```powershell
--output-dir ofec-0.1.0\results\fig3_baseline
```

例如从 `D:\PKU\OFEC\project` 启动：

```powershell
cd D:\PKU\OFEC\project
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.7 --snr-max 14.3 --snr-step 0.1 --h 10 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 16 --seed 42 --tag h10_1370_1430 --no-plot --output-dir ofec-0.1.0\results\fig3_baseline
```

这时结果会写到：

```text
D:\PKU\OFEC\project\ofec-0.1.0\results\fig3_baseline\时间标签_h10_1370_1430\
```
