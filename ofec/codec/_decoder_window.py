from __future__ import annotations

"""Dense decoder window.

这个模块专门管理 decoder 的窗口状态、坐标映射和 component codeword 的组装/写回。
主 decoder 只需要关心：
- 什么时候把新块压入窗口
- 什么时候跑 hard stage
- 什么时候发射输出块
"""

import numpy as np


def as_binary_vector(bits, expected_len: int) -> np.ndarray:
    """校验并转换为一维 0/1 `int32` 向量。"""
    arr = np.asarray(bits, dtype=np.int32).reshape(-1)
    if arr.size != expected_len:
        raise ValueError(f"Expected length {expected_len}, got {arr.size}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("Input must be a binary vector of 0/1")
    return arr


class DenseDecoderWindow:
    """HIHO decoder 的环形窗口状态。"""

    def __init__(
        self,
        *,
        N: int,
        B: int,
        G: int,
        n_component: int,
        hard_iterations: int,
    ):
        self.N = N
        self.B = B
        self.G = G
        self.n_component = n_component
        self.output_block_bits = 2 * self.B * self.N
        self.window_rows = 20 * hard_iterations + 2
        self.window_blocks = self.window_rows // 2
        self._state = np.zeros((self.window_rows, self.B, self.N), dtype=np.int8)
        self._head = 0

        k_idx = np.arange(self.N, dtype=np.int32)
        column_groups = k_idx // self.B
        self._front_row_deltas = np.stack(
            [
                -2 * self.G - 2 * (self.N // self.B) + 2 * column_groups + 1,
                -2 * self.G - 2 * (self.N // self.B) + 2 * column_groups - 1,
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

    def reset(self) -> None:
        self._state.fill(0)
        self._head = 0

    def export_state(self) -> dict[str, object]:
        return {
            "head": int(self._head),
            "state": self._state.copy(),
        }

    def import_state(self, state: dict[str, object]) -> None:
        self._head = int(state["head"])
        self._state = np.asarray(state["state"], dtype=np.int8).copy()

    def logical_to_physical(self, row: int) -> int | None:
        """把逻辑行号映射到环形缓冲的物理位置。"""
        if row < 0 or row >= self.window_rows:
            return None
        return (self._head + row) % self.window_rows

    def shift_up_by_two_rows(self) -> None:
        """窗口整体上移两行，并清空两个被复用的槽位。"""
        stale0 = self._head
        stale1 = (self._head + 1) % self.window_rows
        self._head = (self._head + 2) % self.window_rows
        self._state[stale0].fill(0)
        self._state[stale1].fill(0)

    def row_view(self, logical_row: int) -> np.ndarray:
        """读取指定逻辑行的二维视图；越界时返回全零视图。"""
        physical = self.logical_to_physical(logical_row)
        if physical is None:
            return np.zeros((self.B, self.N), dtype=np.int8)
        return self._state[physical]

    def load_block_to_bottom(self, y_block_bits) -> None:
        """把一个 4096 bit 接收块写入窗口底部两行。"""
        y = as_binary_vector(y_block_bits, self.output_block_bits)
        idx = 0
        bottom_rows = [self.window_rows - 2, self.window_rows - 1]
        for C in range(self.N // self.B):
            sl = slice(C * self.B, (C + 1) * self.B)
            for logical_row in bottom_rows:
                physical = self.logical_to_physical(logical_row)
                if physical is None:
                    raise RuntimeError("Bottom row is not visible in decoder state.")
                self._state[physical, :, sl] = y[idx : idx + self.B * self.B].reshape(self.B, self.B)
                idx += self.B * self.B

    def emit_top_block(self) -> np.ndarray:
        """把窗口顶部两行按标准顺序序列化成一个输出块。"""
        parts: list[np.ndarray] = []
        row0 = self.row_view(0)
        row1 = self.row_view(1)
        for C in range(self.N // self.B):
            sl = slice(C * self.B, (C + 1) * self.B)
            parts.append(row0[:, sl].reshape(-1))
            parts.append(row1[:, sl].reshape(-1))
        return np.concatenate(parts).astype(np.int32)

    def assemble_component_codeword(self, R: int, r: int) -> np.ndarray:
        """重组 `(R, r)` 对应的完整 256 bit component codeword。"""
        x = np.zeros(self.n_component, dtype=np.int32)
        src_rows = R + self._front_row_deltas[R & 1]
        valid = (src_rows >= 0) & (src_rows < self.window_rows)
        if np.any(valid):
            physical_rows = (self._head + src_rows[valid]) % self.window_rows
            x[: self.N][valid] = self._state[
                physical_rows,
                self._front_bit_rows[r, valid],
                self._front_bit_cols[r, valid],
            ].astype(np.int32)

        physical = self.logical_to_physical(R)
        if physical is not None:
            x[self.N :] = self._state[physical, r, self._back_bit_cols[r]].astype(np.int32)
        return x

    def assemble_component_codewords_batch(self, R_batch: np.ndarray, r_batch: np.ndarray) -> np.ndarray:
        """批量组装多个 component codeword。"""
        rows = np.asarray(R_batch, dtype=np.int32).reshape(-1)
        local_rows = np.asarray(r_batch, dtype=np.int32).reshape(-1)
        words = np.zeros((rows.size, self.n_component), dtype=np.int32)
        if rows.size == 0:
            return words

        src_rows = rows[:, None] + self._front_row_deltas[rows & 1]
        valid = (src_rows >= 0) & (src_rows < self.window_rows)
        if np.any(valid):
            physical_rows = (self._head + src_rows[valid]) % self.window_rows
            front_rows = self._front_bit_rows[local_rows][valid]
            front_cols = self._front_bit_cols[local_rows][valid]
            words[:, : self.N][valid] = self._state[physical_rows, front_rows, front_cols].astype(np.int32)

        physical = np.array([self.logical_to_physical(int(row)) for row in rows], dtype=np.int32)
        visible = physical >= 0
        if np.any(visible):
            back_cols = self._back_bit_cols[local_rows[visible]]
            words[visible, self.N :] = self._state[
                physical[visible][:, None],
                local_rows[visible][:, None],
                back_cols,
            ].astype(np.int32)
        return words

    def write_component_codeword(self, R: int, r: int, decoded_word: np.ndarray) -> int:
        """把 component codeword 的译码结果写回窗口，返回翻转 bit 数。"""
        decoded = as_binary_vector(decoded_word, self.n_component)
        flips = 0

        src_rows = R + self._front_row_deltas[R & 1]
        valid = (src_rows >= 0) & (src_rows < self.window_rows)
        if np.any(valid):
            physical_rows = (self._head + src_rows[valid]) % self.window_rows
            target_rows = self._front_bit_rows[r, valid]
            target_cols = self._front_bit_cols[r, valid]
            old_values = self._state[physical_rows, target_rows, target_cols].astype(np.int32)
            new_values = decoded[: self.N][valid]
            flips += int(np.count_nonzero(old_values != new_values))
            self._state[physical_rows, target_rows, target_cols] = new_values.astype(np.int8)

        physical = self.logical_to_physical(R)
        if physical is None:
            return flips

        old_back = self._state[physical, r, self._back_bit_cols[r]].astype(np.int32)
        new_back = decoded[self.N :]
        flips += int(np.count_nonzero(old_back != new_back))
        self._state[physical, r, self._back_bit_cols[r]] = new_back.astype(np.int8)
        return flips

    def write_component_codewords_batch(
        self,
        R_batch: np.ndarray,
        r_batch: np.ndarray,
        decoded_batch: np.ndarray,
    ) -> int:
        """批量写回多个 component codeword，并返回总 bit flips。"""
        rows = np.asarray(R_batch, dtype=np.int32).reshape(-1)
        local_rows = np.asarray(r_batch, dtype=np.int32).reshape(-1)
        decoded = np.asarray(decoded_batch, dtype=np.int32)
        if decoded.ndim != 2 or decoded.shape != (rows.size, self.n_component):
            raise ValueError(
                f"Expected shape ({rows.size}, {self.n_component}), got {decoded.shape}"
            )

        flips = 0
        src_rows = rows[:, None] + self._front_row_deltas[rows & 1]
        valid = (src_rows >= 0) & (src_rows < self.window_rows)
        if np.any(valid):
            physical_rows = (self._head + src_rows[valid]) % self.window_rows
            target_rows = self._front_bit_rows[local_rows][valid]
            target_cols = self._front_bit_cols[local_rows][valid]
            old_values = self._state[physical_rows, target_rows, target_cols].astype(np.int32)
            new_values = decoded[:, : self.N][valid]
            flips += int(np.count_nonzero(old_values != new_values))
            self._state[physical_rows, target_rows, target_cols] = new_values.astype(np.int8)

        physical = np.array([self.logical_to_physical(int(row)) for row in rows], dtype=np.int32)
        visible = physical >= 0
        if np.any(visible):
            back_cols = self._back_bit_cols[local_rows[visible]]
            old_back = self._state[
                physical[visible][:, None],
                local_rows[visible][:, None],
                back_cols,
            ].astype(np.int32)
            new_back = decoded[visible, self.N :]
            flips += int(np.count_nonzero(old_back != new_back))
            self._state[
                physical[visible][:, None],
                local_rows[visible][:, None],
                back_cols,
            ] = new_back.astype(np.int8)
        return flips
