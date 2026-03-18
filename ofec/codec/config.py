from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OFECConfig:
    """单路 OFEC encoder / decoder 共用配置参数（N, B, G, K_component, N_component）。"""
    N: int = 128
    B: int = 16
    G: int = 2
    K_component: int = 239
    N_component: int = 256
