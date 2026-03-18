# qam.py — 16QAM 调制 / AWGN 信道 / 硬判决解调

## 概述

Gray 码映射 16QAM，星座点坐标 ∈ {±1/√10 × 1, ±3/√10 × 3}（√10 归一化，平均符号功率 = 1）。
4 bit 标签 `[b0 b1 b2 b3]`：`b0b1` 映射 I 轴，`b2b3` 映射 Q 轴。
Gray 码电平对应：`00→-3, 01→-1, 11→+1, 10→+3`（电平归一化前）。

---

## 模块常量

| 常量 | 说明 |
|------|------|
| `_LEVELS` | 归一化前的 4 个 I/Q 电平 {-3,-1,1,3} |
| `_GRAY2IDX` | Gray 码 → 电平下标映射 |
| `_IDX2GRAY` | 电平下标 → Gray 码映射 |
| `_NORM` | 归一化因子 √10 |
| `_CONSTELLATION` | dict，bit label (int 0..15) → complex 符号 |
| `_SYMBOLS` | ndarray(16,) complex，供最近邻判决使用 |

---

## 函数

### `modulate_16qam(bits) → ndarray(k,) complex128`
- 将二进制序列 Gray 码映射为归一化 16QAM 复数符号。
- 输入：`bits` shape `(4k,)` int32 {0,1}，长度须为 4 的倍数
- 输出：`symbols` shape `(k,)` complex128，平均功率 = 1

### `awgn_channel(symbols, snr_db, rng=None) → ndarray(k,) complex128`
- 向复数符号序列叠加加性高斯白噪声（按每符号 SNR 设定噪声方差）。
- 输入：`symbols` shape `(k,)` complex128；`snr_db` float（符号 SNR dB）；`rng` 可选随机数生成器
- 输出：`rx_symbols` shape `(k,)` complex128

### `demodulate_16qam_hard(rx_symbols) → ndarray(4k,) int32`
- 对接收符号做最近邻硬判决，输出对应 bit 序列。
- 输入：`rx_symbols` shape `(k,)` complex128
- 输出：`bits` shape `(4k,)` int32 {0,1}

---

## SNR 与噪声方差关系

符号功率归一化为 1，噪声每维方差 σ² = 1 / (2 × SNR_linear)，
其中 SNR_linear = 10^(snr_db/10)。
