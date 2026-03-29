from __future__ import annotations

import numpy as np


def as_binary_vector(bits, expected_len: int) -> np.ndarray:
    """校验并转换为一维 0/1 `int32` 向量。"""
    arr = np.asarray(bits, dtype=np.int32).reshape(-1)
    if arr.size != expected_len:
        raise ValueError(f"Expected length {expected_len}, got {arr.size}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("Input must be a binary vector of 0/1.")
    return arr


class DenseEncoderWindow:
    """单路 OFEC encoder 的有界历史窗口。

    这个窗口只保存当前编码仍可能访问到的最近若干行：
    - `row_base` 表示当前缓冲区所覆盖的最小逻辑行号
    - `head` 表示环形数组中逻辑第 0 行的物理位置

    由于新 block 的 front 依赖范围是固定的，所以不需要无限增长的字典状态。
    """

    def __init__(
        self,
        *,
        N: int,
        B: int,
        G: int,
        n_component: int,
    ):
        self.N = N
        self.B = B
        self.G = G
        self.n_component = n_component
        self.num_column_groups = self.N // self.B
        self.row_capacity = 2 * self.G + 2 * self.num_column_groups + 2
        self._state = np.zeros((self.row_capacity, self.B, self.N), dtype=np.int8)
        self._row_base = 0
        self._head = 0

        k_idx = np.arange(self.N, dtype=np.int32)
        column_groups = k_idx // self.B
        self._front_row_deltas = np.stack(
            [
                -2 * self.G - 2 * self.num_column_groups + 2 * column_groups + 1,
                -2 * self.G - 2 * self.num_column_groups + 2 * column_groups - 1,
            ],
            axis=0,
        )
        self._front_bit_rows = np.vstack(
            [((k_idx % self.B) ^ r).astype(np.int32) for r in range(self.B)]
        )
        self._front_bit_cols = np.vstack(
            [((column_groups * self.B) + r).astype(np.int32) for r in range(self.B)]
        )
        self._back_bit_cols = np.vstack(
            [
                ((column_groups * self.B) + ((k_idx % self.B) ^ r)).astype(np.int32)
                for r in range(self.B)
            ]
        )

    @property
    def row_base(self) -> int:
        return self._row_base

    @property
    def head(self) -> int:
        return self._head

    def export_state(self) -> dict[str, object]:
        return {
            "row_base": int(self._row_base),
            "head": int(self._head),
            "state": self._state.copy(),
        }

    def import_state(self, state: dict[str, object]) -> None:
        self._row_base = int(state["row_base"])
        self._head = int(state["head"])
        self._state = np.asarray(state["state"], dtype=np.int8).copy()

    def logical_to_physical(self, row: int) -> int | None:
        """把逻辑行号映射到环形数组中的物理下标。"""
        if row < self._row_base or row >= self._row_base + self.row_capacity:
            return None
        return (self._head + (row - self._row_base)) % self.row_capacity

    def advance_window_by_two_rows(self) -> None:
        """窗口整体上移两行，并清空被复用的两个物理槽位。"""
        stale0 = self._head
        stale1 = (self._head + 1) % self.row_capacity
        self._head = (self._head + 2) % self.row_capacity
        self._row_base += 2
        self._state[stale0].fill(0)
        self._state[stale1].fill(0)

    def ensure_row_visible(self, row: int) -> None:
        """确保指定逻辑行已经落在当前缓冲窗口覆盖范围内。"""
        while row >= self._row_base + self.row_capacity:
            self.advance_window_by_two_rows()

    def row_view(self, row: int) -> np.ndarray:
        physical = self.logical_to_physical(row)
        if physical is None:
            return np.zeros((self.B, self.N), dtype=np.int8)
        return self._state[physical]

    def assemble_front_bits(self, R: int, r: int) -> np.ndarray:
        """按 OFEC 结构关系收集 component codeword 的前 128 bit。"""
        src_rows = R + self._front_row_deltas[R & 1]
        valid = (src_rows >= self._row_base) & (src_rows < self._row_base + self.row_capacity)
        front = np.zeros(self.N, dtype=np.int32)
        if not np.any(valid):
            return front

        src_rows_valid = src_rows[valid]
        physical_rows = (self._head + (src_rows_valid - self._row_base)) % self.row_capacity
        front[valid] = self._state[
            physical_rows,
            self._front_bit_rows[r, valid],
            self._front_bit_cols[r, valid],
        ].astype(np.int32)
        return front

    def assemble_front_bits_batch(self, R_batch: np.ndarray, r_batch: np.ndarray) -> np.ndarray:
        """批量组装多个 component codeword 的 front 128 bit。"""
        rows = np.asarray(R_batch, dtype=np.int32).reshape(-1)
        local_rows = np.asarray(r_batch, dtype=np.int32).reshape(-1)
        front = np.zeros((rows.size, self.N), dtype=np.int32)
        if rows.size == 0:
            return front

        src_rows = rows[:, None] + self._front_row_deltas[rows & 1]
        valid = (src_rows >= self._row_base) & (src_rows < self._row_base + self.row_capacity)
        if not np.any(valid):
            return front

        physical_rows = (self._head + (src_rows[valid] - self._row_base)) % self.row_capacity
        target_rows = self._front_bit_rows[local_rows][:, :][valid]
        target_cols = self._front_bit_cols[local_rows][:, :][valid]
        front[valid] = self._state[physical_rows, target_rows, target_cols].astype(np.int32)
        return front

    def write_back_bits(self, R: int, r: int, bits: np.ndarray) -> None:
        """把 component codeword 的后 128 bit 写回当前行。"""
        physical = self.logical_to_physical(R)
        if physical is None:
            raise RuntimeError(f"Row {R} is not visible in encoder state.")
        self._state[physical, r, self._back_bit_cols[r]] = np.asarray(bits, dtype=np.int8)

    def write_back_bits_batch(self, R_batch: np.ndarray, r_batch: np.ndarray, bits_batch: np.ndarray) -> None:
        """批量把多个 component codeword 的 back 128 bit 写回窗口。"""
        rows = np.asarray(R_batch, dtype=np.int32).reshape(-1)
        local_rows = np.asarray(r_batch, dtype=np.int32).reshape(-1)
        back_bits = np.asarray(bits_batch, dtype=np.int8)
        if back_bits.ndim != 2 or back_bits.shape[0] != rows.size:
            raise ValueError("bits_batch shape must be (batch, N)")

        physical = np.array([self.logical_to_physical(int(row)) for row in rows], dtype=np.int32)
        if np.any(physical < 0):
            missing = rows[physical < 0][0]
            raise RuntimeError(f"Row {missing} is not visible in encoder state.")

        cols = self._back_bit_cols[local_rows]
        self._state[physical[:, None], local_rows[:, None], cols] = back_bits

    def emit_output_block(self, block_index: int) -> np.ndarray:
        """把第 `block_index` 个 OFEC 输出块按标准顺序序列化成 4096 bit。"""
        row0 = self.row_view(2 * block_index)
        row1 = self.row_view(2 * block_index + 1)
        parts: list[np.ndarray] = []
        for C in range(self.num_column_groups):
            sl = slice(C * self.B, (C + 1) * self.B)
            parts.append(row0[:, sl].reshape(-1))
            parts.append(row1[:, sl].reshape(-1))
        return np.concatenate(parts).astype(np.int32)

    def get_component_codeword(self, R: int, r: int) -> np.ndarray:
        """从当前窗口中重组一个完整的 256 bit component codeword。"""
        x = np.zeros(self.n_component, dtype=np.int32)
        x[: self.N] = self.assemble_front_bits(R, r)
        physical = self.logical_to_physical(R)
        if physical is not None:
            x[self.N :] = self._state[physical, r, self._back_bit_cols[r]].astype(np.int32)
        return x
