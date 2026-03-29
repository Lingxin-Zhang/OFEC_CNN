from __future__ import annotations

"""Decoder 相关的轻量类型定义。

把 dataclass 单独放在这个模块里，主 decoder 文件就可以专注在流程控制。
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class HardStageStats:
    """单个 hard stage 的统计信息。"""

    stage_index: int
    front_row_range: tuple[int, int]
    back_row_range: tuple[int, int]
    component_calls: int
    valid_count: int
    corrected_count: int
    failure_count: int
    bit_flips: int


@dataclass
class DecodeCycleResult:
    """每次 push 一个接收块后的解码周期结果。"""

    window_ready: bool
    output_block: Optional[np.ndarray]
    stage_stats: list[HardStageStats]
    ibdd_out_bits: Optional[np.ndarray] = None
    rx_hard_bits: Optional[np.ndarray] = None
    failure_flags: Optional[np.ndarray] = None
    all_stage_failure_flags: Optional[list[np.ndarray]] = None
