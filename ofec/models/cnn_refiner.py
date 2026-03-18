"""
ofec/models/cnn_refiner.py

小型 2D 全卷积残差网络，用于预测 iBDD 输出的残余 error mask。

输入 : [B, 4, 32, 128]  — 4 通道特征图
输出 : [B, 1, 32, 128]  — 每个 bit 的 flip logit（未经 sigmoid）

32×128 来源：
  单路 OFEC 每次 steady-state 输出 1 个 output block = 4096 bit
  = 2 rows × 16 sub-rows(B) × 128 columns(N)
  reshape 为 32 行 × 128 列。

网络结构：
  stem : 4 → hidden_channels，3×3 conv + BN + ReLU（通道对齐）
  body : num_res_blocks 个 ResidualBlock（保持空间尺寸）
  head : hidden_channels → 1，1×1 conv（输出 logit）

参数量控制在约 50K 以内，CPU/GPU 均可运行。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """轻量 2D 残差块：Conv3x3-BN-ReLU-Conv3x3-BN + skip，空间尺寸不变。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.body(x))


class OFECCNNRefinerModel(nn.Module):
    """
    小型 2D 全卷积残差网络，预测 iBDD 残余 error mask。

    Args:
        in_channels:     输入通道数，默认 4
        hidden_channels: 残差块隐藏通道数，默认 32
        num_res_blocks:  残差块数量，默认 5（推荐 4~6）
    """

    def __init__(
        self,
        in_channels: int = 4,
        hidden_channels: int = 32,
        num_res_blocks: int = 5,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(
            *[ResidualBlock(hidden_channels) for _ in range(num_res_blocks)]
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        Args:
            x: [B, C, 32, 128] 输入特征图
        Returns:
            logits: [B, 1, 32, 128] 每 bit 翻转 logits（未经 sigmoid）
        """
        return self.head(self.body(self.stem(x)))
