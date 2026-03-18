"""
ofec/models/refiner.py

CNN Refiner 的特征构造、推理接口和训练样本导出辅助。

输出 block 尺寸说明：
  单路 OFEC 每次 steady-state 输出 4096 bit = 2 × B × N = 2 × 16 × 128
  reshape 为 (32, 128)：行维度 = 2 行 × 16 个 r 值 = 32，列维度 = N = 128

4 通道特征定义（每通道 32×128）：
  ch0: ibdd_out_bits  — iBDD 最终输出硬比特，值域 {0, 1}
  ch1: rx_hard_bits   — 信道硬判决输入比特，值域 {0, 1}
  ch2: xor_diff       — ibdd_out_bits XOR rx_hard_bits，值域 {0, 1}
  ch3: failure_map    — component-codeword failure 投影到 bit 平面，见下文

failure_map 映射规则：
  OFEC 中每个 bit 属于两个 component codewords（back 路 + front 路）。
  output block 的序列化顺序按 _emit_top_block / _load_block_to_bottom 定义：
    for C in range(N//B):     # C = 0..7
      for R in [0, 1]:        # 顶部 2 行
        for r in range(B):    # r = 0..15
          for c in range(B):  # c = 0..15
  第 (R, C, r, c) 位的 bit 同时属于：
    - back codeword (R, r)：该 bit 是 back_coord(R, r, j) 的一部分，
      其中 j = C * B + (c ^ r)
    - front codeword：该 bit 同时是某个 front_coord(R', r', k) 的一部分。
      按 back_coord 的逆映射，前半 codeword 归属需要查 front_coord 公式。
      简化处理：我们只统计 back 路 failure 数量。
      由于 front 路的 codeword 来自窗口中更早的行（已经被充分迭代），
      其 failure 信息相对不那么关键。第一版只统计 back codeword failure：
        failure_map[row, col] = 1 if back codeword (R, r) failed else 0
      其中 row = R * B + r, col = C * B + c。
      后续版本可扩展为 {0,1,2} 含 front 路。

  注意：上述简化是 v1 的设计选择。如果需要完整的双路 failure 投影，
  需要在 decoder 中同时记录 front 路 codeword 的 failure 信息，
  这需要更深入的窗口坐标反算。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np
import torch

from ofec.models.cnn_refiner import OFECCNNRefinerModel


# ──────────────────────────────────────────────
# 输出 block 的形状常量
# ──────────────────────────────────────────────

BLOCK_ROWS = 32   # 2 × B = 2 × 16
BLOCK_COLS = 128  # N = 128
BLOCK_BITS = BLOCK_ROWS * BLOCK_COLS  # 4096


# ──────────────────────────────────────────────
# 训练样本的中间量容器（无 PyTorch 依赖）
# ──────────────────────────────────────────────

@dataclass
class RefinerSample:
    """
    一个 output block 的全部中间量，用于离线生成训练样本。

    ibdd_out_bits : ndarray(4096,) int32  — iBDD 输出硬比特
    rx_hard_bits  : ndarray(4096,) int32  — 信道硬判决输入（iBDD 之前的 rx block）
    xor_diff      : ndarray(4096,) int32  — ibdd_out_bits XOR rx_hard_bits
    failure_map   : ndarray(32,128) int32 — 每个 bit 对应的 back codeword failure 标记 (0/1)
    error_mask    : ndarray(4096,) int32 | None — ibdd_out_bits XOR tx_truth_bits（仅当提供 tx_truth 时）
    """
    ibdd_out_bits: np.ndarray
    rx_hard_bits: np.ndarray
    xor_diff: np.ndarray
    failure_map: np.ndarray
    error_mask: Optional[np.ndarray] = None


# ──────────────────────────────────────────────
# failure_map 构造
# ──────────────────────────────────────────────

def build_failure_map(
    failure_flags: np.ndarray,
    B: int = 16,
    N: int = 128,
) -> np.ndarray:
    """
    将 component codeword 粒度的 failure 标记投影到 (32, 128) 的 bit 平面。

    映射规则（v1，仅统计 back 路 failure）：
      输出 block 的序列化布局为 (C, R, r, c) 顺序，
      第 (R, C, r, c) 位属于 back codeword (R, r)。
      failure_flags[p] 表示 component codeword p 是否 failure：
        p = R * B + r，R ∈ {0,1}, r ∈ {0..B-1}
      映射到 2D：
        failure_map[R*B + r, C*B + c] = failure_flags[R*B + r]
      即同一个 codeword (R,r) 的所有 back bits 都标记为相同值。

    Args:
        failure_flags: (32,) int 数组, failure_flags[p] = 1 表示 failure
        B: sub-rows per row-half (default 16)
        N: columns (default 128)

    Returns:
        failure_map: (32, 128) int32，值域 {0, 1}
    """
    flags = np.asarray(failure_flags, dtype=np.int32).reshape(2 * B)
    fmap = np.zeros((2 * B, N), dtype=np.int32)

    for p in range(2 * B):
        if flags[p]:
            fmap[p, :] = 1  # 该 codeword 的所有 bit 行标记为 failure

    return fmap


def build_failure_map_from_all_stages(
    all_stage_failure_flags: list[np.ndarray],
    mode: str = "any",
    B: int = 16,
    N: int = 128,
) -> np.ndarray:
    """
    从所有 stage 的 failure 标记聚合构造 (32, 128) failure_map。

    聚合模式：
      "last" — 只用最后一个 stage 的 failure_flags（等价于 build_failure_map）
      "any"  — 任何 stage 出现 failure 则标 1（OR 聚合，推荐默认）
      "sum"  — 多 stage failure 次数累加后归一化到 [0, 1]

    Args:
        all_stage_failure_flags: list of (32,) int32，每个 stage 一个
        mode: 聚合模式，"last" / "any" / "sum"
        B: sub-rows per row-half (default 16)
        N: columns (default 128)

    Returns:
        failure_map: (32, 128) float32
          "last"/"any" 模式值域 {0.0, 1.0}
          "sum" 模式值域 [0.0, 1.0]
    """
    H = len(all_stage_failure_flags)
    if H == 0:
        return np.zeros((2 * B, N), dtype=np.float32)

    if mode == "last":
        fmap_int = build_failure_map(all_stage_failure_flags[-1], B=B, N=N)
        return fmap_int.astype(np.float32)

    elif mode == "any":
        # OR 聚合：任何 stage failure 过就标 1
        merged = np.zeros(2 * B, dtype=np.int32)
        for flags in all_stage_failure_flags:
            merged |= np.asarray(flags, dtype=np.int32)
        fmap_int = build_failure_map(merged, B=B, N=N)
        return fmap_int.astype(np.float32)

    elif mode == "sum":
        # 累加后归一化：failure 越多的 codeword 值越大
        accumulated = np.zeros(2 * B, dtype=np.float32)
        for flags in all_stage_failure_flags:
            accumulated += np.asarray(flags, dtype=np.float32)
        # 归一化到 [0, 1]
        if H > 0:
            accumulated /= H
        fmap = np.zeros((2 * B, N), dtype=np.float32)
        for p in range(2 * B):
            fmap[p, :] = accumulated[p]
        return fmap

    else:
        raise ValueError(f"Unknown aggregation mode: {mode!r}. Use 'last', 'any', or 'sum'.")


# ──────────────────────────────────────────────
# 特征图构造（4 通道）
# ──────────────────────────────────────────────

def build_input_features(
    ibdd_out_bits: np.ndarray,
    rx_hard_bits: np.ndarray,
    failure_map: np.ndarray,
) -> np.ndarray:
    """
    构造 CNN 输入特征图，shape (4, 32, 128)，float32。

    通道定义：
      ch0: ibdd_out_bits  — 值域 {0.0, 1.0}
      ch1: rx_hard_bits   — 值域 {0.0, 1.0}
      ch2: xor_diff       — 值域 {0.0, 1.0}
      ch3: failure_map    — 值域 {0.0, 1.0}

    Args:
        ibdd_out_bits: (4096,) int32
        rx_hard_bits:  (4096,) int32
        failure_map:   (32, 128) int32

    Returns:
        (4, 32, 128) float32
    """
    ibdd_2d = ibdd_out_bits.reshape(BLOCK_ROWS, BLOCK_COLS).astype(np.float32)
    rx_2d = rx_hard_bits.reshape(BLOCK_ROWS, BLOCK_COLS).astype(np.float32)
    xor_2d = (ibdd_out_bits ^ rx_hard_bits).reshape(BLOCK_ROWS, BLOCK_COLS).astype(np.float32)
    fmap_2d = failure_map.astype(np.float32)

    return np.stack([ibdd_2d, rx_2d, xor_2d, fmap_2d], axis=0)


# ──────────────────────────────────────────────
# 训练样本收集
# ──────────────────────────────────────────────

def collect_refiner_sample(
    ibdd_out_bits: np.ndarray,
    rx_hard_bits: np.ndarray,
    failure_flags: np.ndarray,
    tx_truth_bits: Optional[np.ndarray] = None,
) -> RefinerSample:
    """
    收集一个完整的 refiner 训练/推理样本。

    Args:
        ibdd_out_bits: (4096,) int32 — iBDD 输出
        rx_hard_bits:  (4096,) int32 — 信道硬判决比特
        failure_flags: (32,) int32   — 每个 component codeword 的 failure 标记
        tx_truth_bits: (4096,) int32 | None — 提供则构造 error_mask label

    Returns:
        RefinerSample
    """
    ibdd = np.asarray(ibdd_out_bits, dtype=np.int32).copy()
    rx = np.asarray(rx_hard_bits, dtype=np.int32).copy()
    xor_diff = ibdd ^ rx
    fmap = build_failure_map(failure_flags)
    error_mask = (ibdd ^ np.asarray(tx_truth_bits, dtype=np.int32)) if tx_truth_bits is not None else None

    return RefinerSample(
        ibdd_out_bits=ibdd,
        rx_hard_bits=rx,
        xor_diff=xor_diff,
        failure_map=fmap,
        error_mask=error_mask,
    )


# ──────────────────────────────────────────────
# BlockRefiner 协议（接口）
# ──────────────────────────────────────────────

@runtime_checkable
class BlockRefiner(Protocol):
    """
    后处理补刀器接口。decoder 仅依赖此 Protocol，与具体模型解耦。

    "纯 iBDD"模式：decoder 不设置 refiner（refiner=None），直接输出 iBDD 结果。
    "iBDD + CNN"模式：decoder 设置 refiner，每个 output block 经 refine() 后输出。
    """

    def refine(
        self,
        features: np.ndarray,
        ibdd_out_bits: np.ndarray,
    ) -> np.ndarray:
        """
        Args:
            features:      (4, 32, 128) float32 — build_input_features 的输出
            ibdd_out_bits: (4096,) int32
        Returns:
            final_bits:    (4096,) int32 — 补刀后的硬比特
        """
        ...


# ──────────────────────────────────────────────
# CNN 推理器
# ──────────────────────────────────────────────

class CNNRefinerInference:
    """
    CNN 补刀推理器，实现 BlockRefiner 协议。

    推理规则：
      logits = model(features)                     # [1, 1, 32, 128]
      predicted_mask = sigmoid(logits) > threshold  # elementwise
      final_bits = ibdd_out_bits XOR predicted_mask

    Args:
        model:     已加载权重的 OFECCNNRefinerModel 实例
        threshold: sigmoid 阈值，默认 0.5
        device:    推理设备，默认 "cpu"
    """

    def __init__(
        self,
        model: OFECCNNRefinerModel,
        threshold: float = 0.5,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.threshold = threshold
        self.device = torch.device(device)

    def refine(
        self,
        features: np.ndarray,
        ibdd_out_bits: np.ndarray,
    ) -> np.ndarray:
        """
        推理一个 block 的 error mask 并 XOR 翻转。

        Args:
            features:      (4, 32, 128) float32
            ibdd_out_bits: (4096,) int32
        Returns:
            final_bits:    (4096,) int32
        """
        feat_t = torch.from_numpy(features).unsqueeze(0).to(self.device)  # (1, 4, 32, 128)

        with torch.no_grad():
            logits = self.model(feat_t)  # (1, 1, 32, 128)

        prob = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()  # (32, 128)
        predicted_mask = (prob > self.threshold).astype(np.int32).reshape(-1)  # (4096,)
        return (ibdd_out_bits ^ predicted_mask).astype(np.int32)
