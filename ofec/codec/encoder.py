from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig


class OFECSingleEncoder:
    """单路 OFEC encoder：将 3552 bit（32×111 fresh info）编码为 4096 bit（32×128）输出块。"""

    def __init__(self, ebch: EBCH256_239, config: OFECConfig | None = None):
        self.ebch = ebch
        self.cfg = config if config is not None else OFECConfig()
        self.N = self.cfg.N
        self.B = self.cfg.B
        self.G = self.cfg.G
        self.k_component = self.cfg.K_component
        self.n_component = self.cfg.N_component
        self.fresh_info_len = self.k_component - self.N
        self.parity_len = self.n_component - self.k_component
        self.input_block_bits = 2 * self.B * self.fresh_info_len
        self.output_block_bits = 2 * self.B * self.N
        self.V: dict[tuple[int, int, int, int], int] = {}
        self.block_index = 0

    @staticmethod
    def _as_binary_vector(bits, expected_len: int) -> np.ndarray:
        """校验并转换为 int32 二进制向量。输入任意 array-like + 期望长度，输出 ndarray(expected_len,)。"""
        arr = np.asarray(bits, dtype=np.int32).reshape(-1)
        if arr.size != expected_len:
            raise ValueError(f"Expected length {expected_len}, got {arr.size}")
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("Input must be a binary vector of 0/1.")
        return arr

    def _get_v(self, R: int, C: int, r: int, c: int) -> int:
        """读取 V[R,C,r,c]，未定义返回 0。输入 4 坐标，输出 0 或 1。"""
        return self.V.get((R, C, r, c), 0)

    def _set_v(self, R: int, C: int, r: int, c: int, value: int) -> None:
        """写入 V[R,C,r,c]，值截断为 1 bit。输入 4 坐标 + value，无输出。"""
        self.V[(R, C, r, c)] = int(value) & 1

    def _front_coord(self, R: int, r: int, k: int) -> tuple[int, int, int, int]:
        """按公式(1)计算 component codeword 前半第 k bit 的 V 坐标。输入 R,r,k(0..127)，输出坐标 tuple。"""
        C = k // self.B
        return (
            (R ^ 1) - 2 * self.G - 2 * (self.N // self.B) + 2 * C,
            C,
            (k % self.B) ^ r,
            r,
        )

    def _back_coord(self, R: int, r: int, j: int) -> tuple[int, int, int, int]:
        """按公式(2)计算 component codeword 后半第 j bit 的 V 坐标。输入 R,r,j(0..127)，输出坐标 tuple。"""
        return (
            R,
            j // self.B,
            r,
            (j % self.B) ^ r,
        )

    def _local_input_index(self, p: int, k: int) -> int:
        """将输入块内行号 p 和 fresh info 位索引 k 映射为输入块的线性下标。输入 p(0..31), k(0..110)，输出 int。"""
        return p * (16 - (k // 96)) + (k // 16) * 512 + (k % 16)

    def _build_component_info_bits(self, u_block: np.ndarray, R: int, r: int) -> np.ndarray:
        """为 component codeword (R,r) 组装 239 bit 信息 = [front 128 | fresh 111]。输入块 ndarray(3552,) + R,r，输出 ndarray(239,)。"""
        front = np.zeros(self.N, dtype=np.int32)
        for k in range(self.N):
            coord = self._front_coord(R, r, k)
            front[k] = self._get_v(*coord)
        p = (R % 2) * self.B + r
        fresh = np.zeros(self.fresh_info_len, dtype=np.int32)
        for k in range(self.fresh_info_len):
            local_idx = self._local_input_index(p, k)
            fresh[k] = u_block[local_idx]
        return np.concatenate([front, fresh])

    def _emit_output_block(self, P: int) -> np.ndarray:
        """将 V 中第 P 块（行 2P, 2P+1）按标准顺序序列化为 4096 bit。输入块索引 P，输出 ndarray(4096,)。"""
        out = np.zeros(self.output_block_bits, dtype=np.int32)
        idx = 0
        for C in range(self.N // self.B):
            for half in range(2):
                R = 2 * P + half
                for r in range(self.B):
                    for c in range(self.B):
                        out[idx] = self._get_v(R, C, r, c)
                        idx += 1
        return out

    def encode_input_block(self, u_block_bits) -> np.ndarray:
        """编码一个 3552 bit 输入块，block_index 自增，返回 4096 bit 输出块。输入 ndarray(3552,)，输出 ndarray(4096,)。"""
        u_block = self._as_binary_vector(u_block_bits, self.input_block_bits)
        P = self.block_index
        for half in range(2):
            R = 2 * P + half
            for r in range(self.B):
                info239 = self._build_component_info_bits(u_block, R, r)
                codeword256 = self.ebch.encode(info239)
                back128 = codeword256[self.N:]
                for j in range(self.N):
                    coord = self._back_coord(R, r, j)
                    self._set_v(*coord, int(back128[j]))
        out_block = self._emit_output_block(P)
        self.block_index += 1
        return out_block

    def get_component_codeword(self, R: int, r: int) -> np.ndarray:
        """从 V 中拼出已编码 component codeword (R,r) 的 256 bit（供调试）。输入 R,r，输出 ndarray(256,)。"""
        x = np.zeros(256, dtype=np.int32)
        for k in range(128):
            x[k] = self._get_v(*self._front_coord(R, r, k))
        for j in range(128):
            x[128 + j] = self._get_v(*self._back_coord(R, r, j))
        return x


class OFECFourLaneEncoder:
    """四路 OFEC encoder：将 14208 bit coder block 按 1-bit round-robin 分发给 4 个单路 encoder。"""

    def __init__(self):
        self.encoders = [
            OFECSingleEncoder(EBCH256_239()),
            OFECSingleEncoder(EBCH256_239()),
            OFECSingleEncoder(EBCH256_239()),
            OFECSingleEncoder(EBCH256_239()),
        ]

    @staticmethod
    def _as_binary_vector(bits: Sequence[int] | np.ndarray, expected_len: int) -> np.ndarray:
        """校验并转换为 int32 二进制向量。输入任意 array-like + 期望长度，输出 ndarray(expected_len,)。"""
        arr = np.asarray(bits, dtype=np.int32).reshape(-1)
        if arr.size != expected_len:
            raise ValueError(f"Expected length {expected_len}, got {arr.size}")
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("Input must be a binary vector of 0/1.")
        return arr

    def split_coder_block(self, coder_block_bits: Sequence[int] | np.ndarray) -> list[np.ndarray]:
        """将 14208 bit coder block 按 1-bit round-robin 拆为 4 路 3552 bit。输入 ndarray(14208,)，输出 list[ndarray(3552,)]。"""
        x = self._as_binary_vector(coder_block_bits, 14208)
        return [x[i::4].copy() for i in range(4)]

    def encode_coder_block(self, coder_block_bits: Sequence[int] | np.ndarray) -> list[np.ndarray]:
        """编码一个 14208 bit coder block，返回 4 路各 4096 bit 输出。输入 ndarray(14208,)，输出 list[ndarray(4096,)]。"""
        lanes = self.split_coder_block(coder_block_bits)
        return [self.encoders[i].encode_input_block(lanes[i]) for i in range(4)]
