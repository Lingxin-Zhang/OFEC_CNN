from __future__ import annotations

import numpy as np


# 16QAM Gray-coded constellation
# 星座点归一化：平均功率 = 1  (除以 sqrt(10))
# I/Q 各取 4 个电平：-3, -1, +1, +3
# Gray 码从左到右(I): 00→-3, 01→-1, 11→+1, 10→+3
# Gray 码从下到上(Q): 00→-3, 01→-1, 11→+1, 10→+3
# 4bit label = [b0 b1 b2 b3]，b0b1 -> I 轴，b2b3 -> Q 轴

_LEVELS = np.array([-3, -1, 1, 3], dtype=float)  # raw levels
_GRAY2IDX = {0b00: 0, 0b01: 1, 0b11: 2, 0b10: 3}  # Gray code -> level index
_IDX2GRAY = [0b00, 0b01, 0b11, 0b10]              # level index -> Gray code

# Normalization: E[|s|^2] = 1  =>  sqrt(mean of {9,1,1,9} * 2) = sqrt(10)
_NORM = np.sqrt(10.0)

# Precompute full 16-point map: bit-label (int 0..15) -> complex symbol
_CONSTELLATION: dict[int, complex] = {}
for _b in range(16):
    _b_I = (_b >> 2) & 0x3  # bits b0b1
    _b_Q = _b & 0x3          # bits b2b3
    _I = _LEVELS[_GRAY2IDX[_b_I]] / _NORM
    _Q = _LEVELS[_GRAY2IDX[_b_Q]] / _NORM
    _CONSTELLATION[_b] = complex(_I, _Q)

# Reverse map: nearest-neighbor from normalized symbol -> 4 bits
_SYMBOLS = np.array([_CONSTELLATION[b] for b in range(16)])  # shape (16,)


def modulate_16qam(bits: np.ndarray) -> np.ndarray:
    """Gray 码 16QAM 调制，输出归一化复数符号序列。输入长度须为 4 的倍数。

    输入: bits  shape (4k,), dtype int32, 取值 {0,1}
    输出: symbols  shape (k,), dtype complex128
    """
    bits = np.asarray(bits, dtype=np.int32).reshape(-1)
    if bits.size % 4 != 0:
        raise ValueError(f"bits length {bits.size} is not a multiple of 4")
    k = bits.size // 4
    labels = bits.reshape(k, 4)
    # pack 4 bits to int: b0*8 + b1*4 + b2*2 + b3
    indices = (labels[:, 0] << 3) | (labels[:, 1] << 2) | (labels[:, 2] << 1) | labels[:, 3]
    return np.array([_CONSTELLATION[int(i)] for i in indices], dtype=np.complex128)


def awgn_channel(symbols: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """向复数符号序列叠加 AWGN 噪声（符号功率归一化为 1）。

    输入: symbols shape (k,) complex128; snr_db 每符号 SNR (dB)
    输出: rx_symbols shape (k,) complex128 (加噪后接收符号)
    """
    if rng is None:
        rng = np.random.default_rng()
    snr_linear = 10.0 ** (snr_db / 10.0)
    # noise variance per dimension: σ² = 1 / (2 * SNR)
    sigma = np.sqrt(1.0 / (2.0 * snr_linear))
    noise = sigma * (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape))
    return symbols + noise


def demodulate_16qam_hard(rx_symbols: np.ndarray) -> np.ndarray:
    """16QAM 硬判决解调（最近邻判决），输出 bit 序列。

    输入: rx_symbols shape (k,) complex128
    输出: bits shape (4k,) int32, 取值 {0,1}
    """
    rx = np.asarray(rx_symbols).reshape(-1)
    k = rx.size
    # broadcast: (k,1) vs (1,16) -> (k,16) 距离矩阵
    dist = np.abs(rx[:, None] - _SYMBOLS[None, :])
    nearest = np.argmin(dist, axis=1)  # shape (k,)
    bits_out = np.zeros(k * 4, dtype=np.int32)
    for i, label in enumerate(nearest):
        bits_out[4 * i]     = (label >> 3) & 1
        bits_out[4 * i + 1] = (label >> 2) & 1
        bits_out[4 * i + 2] = (label >> 1) & 1
        bits_out[4 * i + 3] =  label       & 1
    return bits_out


def demodulate_16qam_hard_torch(rx_symbols, device: str = "cuda") -> np.ndarray:
    """Torch-based hard demodulation for optional GPU execution."""
    import torch

    rx = torch.as_tensor(rx_symbols, dtype=torch.complex128, device=device).reshape(-1)
    constellation = torch.as_tensor(_SYMBOLS, dtype=torch.complex128, device=device)
    dist = torch.abs(rx[:, None] - constellation[None, :])
    nearest = torch.argmin(dist, dim=1).to(dtype=torch.int64)
    bits = torch.empty(nearest.numel() * 4, dtype=torch.int32, device=device)
    bits[0::4] = (nearest >> 3) & 1
    bits[1::4] = (nearest >> 2) & 1
    bits[2::4] = (nearest >> 1) & 1
    bits[3::4] = nearest & 1
    return bits.cpu().numpy()
