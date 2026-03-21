# OFEC Codec

OFEC (Optical FEC) 编解码研究实现，基于 eBCH(256,239) + 窗口式 HIHO iBDD 流水线解码器，集成 CNN Refiner 后处理模块，支持 16QAM 调制 / AWGN 信道端到端仿真与离线训练。

## 项目架构

```
ofec/
├── __init__.py                  # 包入口
├── codec/
│   ├── __init__.py              # 导出所有 codec 公共类（OFECConfig, EBCH256_239, ...）
│   ├── config.py                # OFECConfig 数据类（N=128, B=16, G=2, K=239, N_component=256）
│   ├── ebch.py                  # eBCH(256,239) 编解码器：BCH(255,239,t=2) + 整体奇偶位
│   ├── encoder.py               # OFECSingleEncoder 单路编码器（3552→4096 bit）
│   │                            # OFECFourLaneEncoder 四路编码器（1-bit round-robin）
│   └── decoder.py               # OFECSingleWindowedHIHODecoder 窗口式 iBDD 解码器
│                                # 支持两种模式：纯 iBDD / iBDD + CNN Refiner
│                                # 含 FIFO 队列对齐 rx_hard_bits 与 output block
│                                # 含 collect_train_sample() 训练样本导出
├── channel/
│   ├── __init__.py
│   └── qam.py                   # 16QAM Gray 码调制（modulate_16qam）
│                                # AWGN 信道（awgn_channel）
│                                # 硬判决解调（demodulate_16qam_hard）
└── models/
    ├── __init__.py              # 导出所有 models 公共类
    ├── cnn_refiner.py           # OFECCNNRefinerModel：小型 2D 全卷积残差网络（~47K 参数）
    │                            # 输入 [B,4,32,128] → 输出 [B,1,32,128] logits
    ├── refiner.py               # 4 通道特征构造（build_input_features）
    │                            # failure_map 构造（build_failure_map / build_failure_map_from_all_stages）
    │                            # BlockRefiner 协议接口
    │                            # CNNRefinerInference 推理封装
    └── dataset.py               # RefinerDataset：PyTorch Dataset，从 .npz 加载训练数据
                                 # 支持多文件拼接、pos_weight 自动计算

scripts/
├── snr_sweep.py                 # SNR 扫描统计工具：扫描 10~17 dB，统计残余错误分布
│                                # 用于确定 CNN Refiner 训练数据的最佳 SNR 区间
├── generate_dataset.py          # 离线训练数据生成：encoder → 16QAM+AWGN → iBDD → 收集样本 → .npz
│                                # 支持 failure_map 聚合模式（last/any/sum）
└── train_refiner.py             # CNN Refiner 训练脚本
                                 # BCEWithLogitsLoss + pos_weight、AdamW、CosineAnnealingLR

tests/
├── __init__.py
├── test_bch.py                  # eBCH 编解码单元测试（8 tests）
│                                # 0/1/2/3 错误、奇偶位翻转、随机往返、边界情况
├── test_encoder.py              # 编码器单元测试（4 tests）
│                                # 全零输入、随机分量码字验证、block_index 自增
├── test_decoder.py              # 解码器单元测试（4 tests）
│                                # 无错通路、错误注入纠正、flush 输出数、window_ready 计数
├── test_channel_pipeline.py     # 端到端信道测试 + BER 表（5 tests）
│                                # 16QAM 无噪声、高 SNR BER、全链路无噪声、低 SNR 增益、BER 扫描表
├── test_cnn_refiner.py          # CNN Refiner 全面测试（17 tests）
│                                # 模型 shape、decoder 两模式、特征构造、failure_map、
│                                # 推理器、中间量导出、Dataset 加载、all_stage_failure_flags
└── test_e2e_sanity.py           # 端到端通路快速验证（1 test）
                                 # 打印关键指标，一目了然判断全通路是否正确
                                 # 运行：pytest tests/test_e2e_sanity.py -v -s

docs/
├── ebch.md                      # eBCH 模块 API 文档
├── encoder.md                   # 编码器 API 文档
├── decoder.md                   # 解码器 API 文档（含 refiner 接入、训练样本导出）
├── qam.md                       # 16QAM / AWGN 模块文档
└── tests.md                     # 全部测试说明文档
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 以开发模式安装项目
pip install -e .

# 3. 运行全部测试（43 tests）
pytest tests/ -v

# 4. 端到端快速验证（打印详细检查信息）
pytest tests/test_e2e_sanity.py -v -s

# 5. 查看 BER 对比表
pytest tests/test_channel_pipeline.py::test_ofec_pipeline_ber_table -v -s
```

## 依赖安装

项目依赖通过 `requirements.txt` 管理，包含运行时和测试依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容：

```
numpy
galois
torch
pytest
```

也可通过 `pyproject.toml` 安装：

```bash
# 安装运行时依赖
pip install -e .

# 安装运行时 + 测试依赖
pip install -e ".[test]"
```

## Fig. 3 基线复现

当前仓库已经提供了一个专门的脚本，用于复现论文图 3 中与 `CNN` 无关的两条基线曲线：

- `pre-FEC`
- `No SPR`

对应脚本：

```bash
scripts/reproduce_fig3_baseline.py
```

这个脚本当前支持：

- 固定 `H` 的窗口式硬判决 iBDD 仿真
- `SNR` 范围扫描或显式列表扫描
- 每个 `SNR` 点按 `min_post_errors` / `max_blocks` 停止
- batch 级 checkpoint
- `--resume` 断点续跑
- 外层 `SNR` 进度条与内层单点进度条
- 每个 `SNR` 点单独落盘 `csv/json`
- 运行结束后输出总表 `fig3_baseline.csv/json`

### 直接运行

如果当前目录是项目根目录 `ofec-0.1.0`：

```powershell
python scripts\reproduce_fig3_baseline.py --snr-min 13.7 --snr-max 14.3 --snr-step 0.1 --h 10 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 16 --seed 42 --tag h10_1370_1430 --no-plot
```

如果当前目录是上一层 `project`：

```powershell
python ofec-0.1.0\scripts\reproduce_fig3_baseline.py --snr-min 13.7 --snr-max 14.3 --snr-step 0.1 --h 10 --min-post-errors 2000 --max-blocks 30000 --batch-blocks 16 --seed 42 --tag h10_1370_1430 --no-plot --output-dir ofec-0.1.0\results\fig3_baseline
```

### 输出文件

每次运行会在输出目录下创建一个带时间标签的子目录，典型文件包括：

- `checkpoint.json`
- `checkpoint.state.pkl`
- `fig3_baseline.csv`
- `fig3_baseline.json`
- `fig3_baseline.png`
- `per_snr/snr_*.csv`
- `per_snr/snr_*.json`

其中：

- `checkpoint.state.pkl` 是中间状态文件，仅用于断点续跑
- 该文件体积可能很大，不应提交到 Git
- 仓库当前已经通过 `.gitignore` 忽略 `*.pkl`

### 从已有 JSON 重新画图

如果只想基于已有结果重新生成图片，可以使用：

```powershell
python scripts\plot_fig3_baseline_json.py results\fig3_baseline\20260322_0134_h2_err2000_max30000_dense_13p5_14p3_step0p05\fig3_baseline.json
```

### 输出目录注意事项

`--output-dir` 的路径是相对“当前工作目录”解析的，不是相对脚本文件解析的。

例如：

- 在 `D:\PKU\OFEC\project\ofec-0.1.0` 下运行  
  默认输出到 `D:\PKU\OFEC\project\ofec-0.1.0\results\fig3_baseline\...`

- 在 `D:\PKU\OFEC\project` 下运行  
  默认输出到 `D:\PKU\OFEC\project\results\fig3_baseline\...`

如果希望统一写入项目目录下的结果，建议显式传入：

```powershell
--output-dir ofec-0.1.0\results\fig3_baseline
```

## 核心概念

### OFEC 编码结构

- **component codeword**：256 bit，前 128 bit（front）来自历史 V，后 128 bit（back）为 fresh 111 bit + 17 parity bit
- **V 矩阵**：4D 坐标存储 `(R, C, r, c)`；front 坐标按公式(1)，back 坐标按公式(2)
- **输入块**：3552 bit = 32 × 111；**输出块**：4096 bit = 32 × 128

### 窗口式 iBDD 解码器

- **缓冲区**：`20H + 2` 行（H = 硬译码迭代次数），对应 `10H + 1` 个输出块
- **每周期**：新块 push 后，从最新到最旧依次执行 H 次 BCH 硬译码（Gauss-Seidel 回写）
- **输出**：每周期 emit 窗口顶部 2 行，flush 阶段只移窗不译码
- **两种模式**：
  - 纯 iBDD 模式（`refiner=None`，默认）：`output_block = ibdd_out_bits`
  - iBDD + CNN 模式（传入 refiner 对象）：`output_block = refiner.refine(features, ibdd_out_bits)`
- **训练样本对齐**：FIFO 队列确保 `rx_hard_bits` 与 output block 正确匹配
- **failure 信息**：`all_stage_failure_flags` 记录所有 H 个 stage 的 failure 标记

### 16QAM 调制

- **星座**：Gray 码映射，电平 {±1, ±3}，归一化至平均功率 = 1（除以 √10）
- **比特映射**：每符号 4 bit，`[b0 b1 b2 b3]`，`b0b1` → I 轴，`b2b3` → Q 轴
- **硬判决**：最近邻判决

## CNN Refiner

### 设计目标

iBDD 对 stall pattern（低 failure count 但有残余 error 的 block）纠错能力有限。CNN Refiner 作为后处理器，预测 iBDD 输出中残余的 error mask，通过 XOR 翻转进一步降低 BER。

### 模型架构

```
输入: [B, 4, 32, 128]    ← 4 通道特征图
  ↓
stem: Conv3x3-BN-ReLU    ← 4 → 32 通道
  ↓
body: 5 × ResidualBlock   ← Conv3x3-BN-ReLU-Conv3x3-BN + skip
  ↓
head: Conv1x1             ← 32 → 1 通道
  ↓
输出: [B, 1, 32, 128]    ← 每 bit 翻转 logits（未经 sigmoid）
```

参数量约 47K，CPU/GPU 均可运行。

### 4 通道特征定义

| 通道 | 名称 | 含义 | 值域 |
|------|------|------|------|
| ch0 | ibdd_out_bits | iBDD 最终输出硬比特 | {0, 1} |
| ch1 | rx_hard_bits | 信道硬判决输入比特 | {0, 1} |
| ch2 | xor_diff | ibdd_out_bits XOR rx_hard_bits | {0, 1} |
| ch3 | failure_map | component codeword failure 投影到 bit 平面 | [0, 1] |

### failure_map 聚合模式

`build_failure_map_from_all_stages(all_stage_failure_flags, mode)` 支持：
- `"last"`：只用最后一个 stage 的 failure_flags
- `"any"`：任何 stage failure 过就标 1（OR 聚合，推荐默认）
- `"sum"`：多 stage failure 次数累加后归一化到 [0, 1]

## 离线训练流程

CNN Refiner 训练分三步：SNR 扫描 → 数据生成 → 训练。

### Step 1: SNR 扫描确定训练甜蜜区

```bash
python scripts/snr_sweep.py --snr-min 10 --snr-max 17 --snr-step 1 --num-blocks 100
```

输出每个 SNR 点的残余错误统计（residual block ratio、平均 error count、miscorrection 比例），帮助确定训练数据应集中在哪些 SNR 区间。

### Step 2: 生成离线训练数据

```bash
python scripts/generate_dataset.py --snr 13,14,15,16 --num-blocks 200 --out-dir data/
```

参数说明：
- `--snr`：逗号分隔的 SNR 列表
- `--num-blocks`：每个 SNR 点的 block 数
- `--H`：iBDD 硬译码迭代次数（默认 2）
- `--neg-keep-ratio`：负样本保留比例（默认 0.1）
- `--failure-map-mode`：failure_map 聚合模式（默认 `any`，可选 `last`/`sum`）
- `--out-dir`：输出目录

每个 SNR 点生成一个 `.npz` 文件，包含：
- `features`: (N, 4, 32, 128) float32
- `labels`: (N, 1, 32, 128) float32
- `is_miscorrection`: (N,) bool
- `snr_db`: (1,) float64

### Step 3: 训练 CNN Refiner

```bash
python scripts/train_refiner.py --data data/ --epochs 50 --batch-size 64
```

参数说明：
- `--data`：.npz 数据目录
- `--epochs`：训练轮数（默认 50）
- `--batch-size`：批大小（默认 64）
- `--lr`：学习率（默认 1e-3）
- `--weight-decay`：权重衰减（默认 1e-4）
- `--val-ratio`：验证集比例（默认 0.15）
- `--checkpoint-dir`：模型保存目录（默认 `checkpoints/`）
- `--device`：训练设备（默认 `cpu`，可选 `cuda`）

训练输出：
- `checkpoints/best_refiner.pt`：最佳验证 loss 模型
- `checkpoints/final_refiner.pt`：最终模型
- `checkpoints/train_history.json`：训练历史

## BER 参考（单路，H=2，60 个输出块）

| SNR (dB) | 16QAM 原始 BER | OFEC 编码后 BER | 增益 |
|----------|---------------|----------------|------|
| 13.0     | 1.7e-02       | 1.8e-02        | ~1x（阈值以下）|
| 14.0     | 9.4e-03       | 3.7e-03        | 2.6x |
| 15.0     | 4.5e-03       | 5.2e-04        | 8.7x |
| 17.0     | 5.2e-04       | 3.7e-05        | 14x  |

## 测试说明

全部 43 个测试，分 6 个文件：

| 文件 | 测试数 | 测试对象 | 近似耗时 |
|------|--------|---------|---------|
| test_bch.py | 8 | eBCH(256,239) 编解码器 | ~2s |
| test_encoder.py | 4 | OFEC 单路编码器 | ~3s |
| test_decoder.py | 4 | 窗口式 iBDD 解码器 | ~20s |
| test_channel_pipeline.py | 5 | 端到端信道流水线 + BER 表 | ~70s |
| test_cnn_refiner.py | 17 | CNN Refiner 模型/特征/接入/Dataset | ~20s |
| test_e2e_sanity.py | 5 | 端到端通路快速验证 | ~60s |

```bash
# 运行全部测试
pytest tests/ -v

# 端到端快速验证（带详细打印）
pytest tests/test_e2e_sanity.py -v -s
```

详细测试说明见 [docs/tests.md](docs/tests.md)。

## 项目打包

```bash
# 安装 build 工具
pip install build

# 生成源码包
python -m build --sdist

# 产物位于 dist/ofec-0.1.0.tar.gz
```
