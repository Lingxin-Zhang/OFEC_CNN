from __future__ import annotations

"""单路/四路 OFEC encoder 对外入口。

主文件只保留编码流程和公共接口，窗口访问、front/back 坐标映射等细节
已经下沉到 `_encoder_window.py`，与 decoder 的组织方式保持一致。
"""

from collections.abc import Sequence

import numpy as np

from ofec.codec._encoder_window import DenseEncoderWindow, as_binary_vector
from ofec.codec.config import OFECConfig
from ofec.codec.ebch import EBCH256_239


class OFECSingleEncoder:
    """单路 OFEC encoder。

    这个类保留对外可见的编码接口，内部窗口存储和坐标关系细节下沉到
    `DenseEncoderWindow`，让主流程更集中在：
    - 生成每个 component codeword 的信息位
    - 调用 BCH 编码
    - 将 parity 写回窗口
    - 发射当前 block
    """

    def __init__(
        self,
        ebch: EBCH256_239,
        config: OFECConfig | None = None,
        execution_mode: str = "serial",
    ):
        self.ebch = ebch
        self.cfg = config if config is not None else OFECConfig()
        if execution_mode not in {"serial", "batched"}:
            raise ValueError(f"Unsupported execution_mode {execution_mode!r}")
        self.execution_mode = execution_mode
        self.N = self.cfg.N
        self.B = self.cfg.B
        self.G = self.cfg.G
        self.k_component = self.cfg.K_component
        self.n_component = self.cfg.N_component
        self.fresh_info_len = self.k_component - self.N
        self.parity_len = self.n_component - self.k_component
        self.input_block_bits = 2 * self.B * self.fresh_info_len
        self.output_block_bits = 2 * self.B * self.N
        self.block_index = 0
        self._window = DenseEncoderWindow(
            N=self.N,
            B=self.B,
            G=self.G,
            n_component=self.n_component,
        )
        self._fresh_input_indices = np.vstack(
            [
                np.array(
                    [self._local_input_index(p, k) for k in range(self.fresh_info_len)],
                    dtype=np.int32,
                )
                for p in range(2 * self.B)
            ]
        )

    @staticmethod
    def _as_binary_vector(bits, expected_len: int) -> np.ndarray:
        return as_binary_vector(bits, expected_len)

    def _local_input_index(self, p: int, k: int) -> int:
        """把 `(lane_row, fresh_bit_idx)` 映射成输入块的一维下标。"""
        return p * (16 - (k // 96)) + (k // 16) * 512 + (k % 16)

    def _build_component_info_bits(self, u_block: np.ndarray, R: int, r: int) -> np.ndarray:
        """组装一个 component codeword 的 239 bit 信息位。

        结构为：
        - 前 128 bit：来自历史窗口的 front 部分
        - 后 111 bit：来自当前输入块的 fresh 信息
        """
        front = self._window.assemble_front_bits(R, r)
        p = (R % 2) * self.B + r
        fresh = u_block[self._fresh_input_indices[p]]
        return np.concatenate([front, fresh])

    def _build_component_info_bits_batch(self, u_block: np.ndarray, P: int) -> np.ndarray:
        rows = np.repeat(np.array([2 * P, 2 * P + 1], dtype=np.int32), self.B)
        local_rows = np.tile(np.arange(self.B, dtype=np.int32), 2)
        front = self._window.assemble_front_bits_batch(rows, local_rows)
        p_index = ((rows & 1) * self.B + local_rows).astype(np.int32)
        fresh = u_block[self._fresh_input_indices[p_index]]
        return np.concatenate([front, fresh], axis=1)

    def encode_input_block(self, u_block_bits) -> np.ndarray:
        """编码一个 3552 bit 输入块，返回对应的 4096 bit 输出块。"""
        u_block = self._as_binary_vector(u_block_bits, self.input_block_bits)
        P = self.block_index
        self._window.ensure_row_visible(2 * P + 1)

        for half in range(2):
            R = 2 * P + half
            if self._window.logical_to_physical(R) is None:
                raise RuntimeError(f"Row {R} is not visible in encoder state.")
            self._window.row_view(R).fill(0)

        if self.execution_mode == "batched":
            rows = np.repeat(np.array([2 * P, 2 * P + 1], dtype=np.int32), self.B)
            local_rows = np.tile(np.arange(self.B, dtype=np.int32), 2)
            info239_batch = self._build_component_info_bits_batch(u_block, P)
            codeword256_batch = self.ebch.encode_many(info239_batch)
            self._window.write_back_bits_batch(rows, local_rows, codeword256_batch[:, self.N :])
        else:
            for half in range(2):
                R = 2 * P + half
                for r in range(self.B):
                    info239 = self._build_component_info_bits(u_block, R, r)
                    codeword256 = self.ebch.encode(info239)
                    self._window.write_back_bits(R, r, codeword256[self.N :])

        out_block = self._window.emit_output_block(P)
        self.block_index += 1
        return out_block

    def get_component_codeword(self, R: int, r: int) -> np.ndarray:
        """返回窗口中 `(R, r)` 对应的完整 256 bit component codeword。"""
        return self._window.get_component_codeword(R, r)

    def export_state(self) -> dict[str, object]:
        """导出用于 checkpoint / resume 的 encoder 状态。"""
        window_state = self._window.export_state()
        return {
            "block_index": int(self.block_index),
            "row_base": int(window_state["row_base"]),
            "head": int(window_state["head"]),
            "state": window_state["state"],
        }

    def import_state(self, state: dict[str, object]) -> None:
        """恢复由 `export_state()` 保存的 encoder 状态。"""
        self.block_index = int(state["block_index"])
        self._window.import_state(
            {
                "row_base": state["row_base"],
                "head": state["head"],
                "state": state["state"],
            }
        )


class OFECFourLaneEncoder:
    """四路包装 encoder，把 14208 bit coder block 拆成 4 路 3552 bit 并分别编码。"""

    def __init__(self):
        self.encoders = [
            OFECSingleEncoder(EBCH256_239()),
            OFECSingleEncoder(EBCH256_239()),
            OFECSingleEncoder(EBCH256_239()),
            OFECSingleEncoder(EBCH256_239()),
        ]

    @staticmethod
    def _as_binary_vector(bits: Sequence[int] | np.ndarray, expected_len: int) -> np.ndarray:
        return as_binary_vector(bits, expected_len)

    def split_coder_block(self, coder_block_bits: Sequence[int] | np.ndarray) -> list[np.ndarray]:
        """按 1-bit round-robin 把 14208 bit coder block 拆成 4 路输入。"""
        x = self._as_binary_vector(coder_block_bits, 14208)
        return [x[i::4].copy() for i in range(4)]

    def encode_coder_block(self, coder_block_bits: Sequence[int] | np.ndarray) -> list[np.ndarray]:
        """编码一个 14208 bit coder block，返回 4 路 4096 bit 输出。"""
        lanes = self.split_coder_block(coder_block_bits)
        return [self.encoders[i].encode_input_block(lanes[i]) for i in range(4)]
