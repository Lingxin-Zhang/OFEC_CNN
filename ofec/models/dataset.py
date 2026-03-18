"""
ofec/models/dataset.py

PyTorch Dataset for CNN Refiner training data.

从 generate_dataset.py 生成的 .npz 文件加载训练样本。
支持多个 .npz 文件拼接（多 SNR 混合训练）。

每个 .npz 文件包含：
  features:         (N, 4, 32, 128) float32
  labels:           (N, 1, 32, 128) float32
  is_miscorrection: (N,) bool
  snr_db:           (1,) float64
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class RefinerDataset(Dataset):
    """从 .npz 文件加载 CNN Refiner 训练样本。

    Args:
        npz_paths: .npz 文件路径列表
        include_miscorrection: 是否包含 miscorrection 样本（默认 True）

    Returns per __getitem__:
        features: (4, 32, 128) float32 tensor
        label:    (1, 32, 128) float32 tensor
    """

    def __init__(
        self,
        npz_paths: Sequence[str | Path],
        include_miscorrection: bool = True,
    ) -> None:
        all_features: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        for path in npz_paths:
            data = np.load(path)
            feats = data["features"]   # (N, 4, 32, 128)
            labs = data["labels"]      # (N, 1, 32, 128)

            if not include_miscorrection and "is_miscorrection" in data:
                mask = ~data["is_miscorrection"]
                feats = feats[mask]
                labs = labs[mask]

            if feats.shape[0] > 0:
                all_features.append(feats)
                all_labels.append(labs)

        if all_features:
            self.features = np.concatenate(all_features, axis=0)
            self.labels = np.concatenate(all_labels, axis=0)
        else:
            self.features = np.zeros((0, 4, 32, 128), dtype=np.float32)
            self.labels = np.zeros((0, 1, 32, 128), dtype=np.float32)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        feat = torch.from_numpy(self.features[idx])   # (4, 32, 128)
        label = torch.from_numpy(self.labels[idx])     # (1, 32, 128)
        return feat, label

    @property
    def pos_weight(self) -> float:
        """根据 label 正负比例计算 BCEWithLogitsLoss 的 pos_weight。

        pos_weight = num_negative_pixels / num_positive_pixels
        当正样本极少时，给正样本更大权重。
        """
        total = self.labels.size
        pos = float(np.sum(self.labels > 0))
        if pos == 0:
            return 1.0
        neg = total - pos
        return neg / pos
