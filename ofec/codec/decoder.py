from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from ofec.codec.ebch import EBCH256_239, EBCHStatus
from ofec.codec.config import OFECConfig


# ──────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────

@dataclass
class HardStageStats:
    """单个硬译码阶段的统计信息（阶段编号、行范围、调用次数、各状态计数、翻转数）。"""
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
    """每次 push 一个接收块后的译码周期结果。

    两种模式的区别：
      - 纯 iBDD 模式（refiner=None）：output_block = ibdd_out_bits
      - iBDD + CNN 模式（refiner 已设置）：output_block = ibdd_out_bits XOR predicted_mask
        ibdd_out_bits 字段始终保存纯 iBDD 结果，供对比和训练样本导出使用。

    训练样本中间量（仅 window_ready=True 时有效）：
      ibdd_out_bits          : (4096,) iBDD 的原始输出
      rx_hard_bits           : (4096,) 对应该 output block 的信道硬判决比特（iBDD 之前）
      failure_flags          : (32,) 最后一个 hard stage 的 failure 标记（向后兼容快捷引用）
      all_stage_failure_flags: list[(32,)] 所有 H 个 stage 的 failure 标记，
                               用于构造更丰富的聚合 failure_map

    对齐说明（重要）：
      decode_stream 返回的 decoded_blocks[i] 与调用方的 tx_blocks[i] 一一对应。
      steady-state 阶段的 rx_hard_bits 通过内部 FIFO 队列与 output block 精确对齐。
      调用方构造 error_mask 时必须使用对齐后的 tx_truth_block，不能用"刚 push 进去"的 block。
    """
    window_ready: bool
    output_block: Optional[np.ndarray]
    stage_stats: list[HardStageStats]
    ibdd_out_bits: Optional[np.ndarray] = None
    rx_hard_bits: Optional[np.ndarray] = None
    failure_flags: Optional[np.ndarray] = None
    all_stage_failure_flags: Optional[list[np.ndarray]] = None


# ──────────────────────────────────────────────
# 解码器主体
# ──────────────────────────────────────────────

class OFECSingleWindowedHIHODecoder:
    """单路 OFEC 窗口式 HIHO iBDD 解码器，缓冲区 20H+2 行，每周期执行 H 次硬译码后 emit 顶部块。

    两种工作模式：
      1. 纯 iBDD 模式（refiner=None，默认）
         output_block = iBDD 输出，用于 baseline 对比及训练样本生成。
      2. iBDD + CNN 模式（传入 refiner 对象）
         output_block = refiner.refine(features_4ch, ibdd_out_bits)
         ibdd_out_bits 字段仍保留 iBDD 原始结果。

    无论哪种模式，DecodeCycleResult 都包含 rx_hard_bits 和 failure_flags，
    方便调用方离线收集训练样本。

    Args:
        ebch: eBCH 编解码器实例
        hard_iterations: iBDD 硬译码迭代次数 (H)
        config: OFEC 配置参数
        refiner: 可选的 BlockRefiner 实例。为 None 时为纯 iBDD 模式。
                 需实现 refine(features, ibdd_out_bits) -> final_bits
    """

    def __init__(
        self,
        ebch: EBCH256_239,
        hard_iterations: int,
        config: OFECConfig | None = None,
        refiner: object | None = None,
    ):
        if hard_iterations <= 0:
            raise ValueError("hard_iterations must be >= 1")

        self.ebch = ebch
        self.cfg = config if config is not None else OFECConfig()
        self.N = self.cfg.N
        self.B = self.cfg.B
        self.G = self.cfg.G
        self.k_component = self.cfg.K_component
        self.n_component = self.cfg.N_component
        self.hard_iterations = hard_iterations
        self.output_block_bits = 2 * self.B * self.N
        self.window_rows = 20 * self.hard_iterations + 2
        self.window_blocks = self.window_rows // 2
        self.filled_blocks = 0
        self.V: Dict[Tuple[int, int, int, int], int] = {}

        # 可选 CNN 补刀器，None 表示纯 iBDD 模式
        self.refiner = refiner

        # rx_hard_bits FIFO 队列：每次 push 时入队，emit 时出队
        # 确保 output block 对应的 rx_hard_bits 正确匹配
        self._rx_queue: deque[np.ndarray] = deque()

    @staticmethod
    def _as_binary_vector(bits: Sequence[int] | np.ndarray, expected_len: int) -> np.ndarray:
        """校验并转换为 int32 二进制向量。输入任意 array-like + 期望长度，输出 ndarray(expected_len,)。"""
        arr = np.asarray(bits, dtype=np.int32).reshape(-1)
        if arr.size != expected_len:
            raise ValueError(f"Expected length {expected_len}, got {arr.size}")
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("Input must be a binary vector of 0/1")
        return arr

    def reset(self) -> None:
        """清空窗口状态，回到初始化后的空状态。无输入，无输出。"""
        self.V.clear()
        self.filled_blocks = 0
        self._rx_queue.clear()

    def _get_v(self, R: int, C: int, r: int, c: int) -> int:
        """读取 V[R,C,r,c]，越界或未写入返回 0。输入 4 坐标，输出 0 或 1。"""
        if R < 0 or R >= self.window_rows:
            return 0
        return self.V.get((R, C, r, c), 0)

    def _set_v(self, R: int, C: int, r: int, c: int, value: int) -> None:
        """写入 V[R,C,r,c]，越界丢弃，值截断为 1 bit。输入 4 坐标 + value，无输出。"""
        if 0 <= R < self.window_rows:
            self.V[(R, C, r, c)] = int(value) & 1

    def _front_coord(self, R: int, r: int, k: int) -> Tuple[int, int, int, int]:
        """按公式(1)计算 component codeword 前半第 k bit 的 V 坐标。输入 R,r,k(0..127)，输出坐标 tuple。"""
        C = k // self.B
        return (
            (R ^ 1) - 2 * self.G - 2 * (self.N // self.B) + 2 * C,
            C,
            (k % self.B) ^ r,
            r,
        )

    def _back_coord(self, R: int, r: int, j: int) -> Tuple[int, int, int, int]:
        """按公式(2)计算 component codeword 后半第 j bit 的 V 坐标。输入 R,r,j(0..127)，输出坐标 tuple。"""
        return (
            R,
            j // self.B,
            r,
            (j % self.B) ^ r,
        )

    def _shift_window_up_by_two_rows(self) -> None:
        """将 V 所有行号减 2，丢弃原顶部 2 行，底部空出 2 行供新数据写入。无输入，无输出。"""
        new_V: Dict[Tuple[int, int, int, int], int] = {}
        for (R, C, r, c), value in self.V.items():
            new_R = R - 2
            if 0 <= new_R < self.window_rows:
                new_V[(new_R, C, r, c)] = value
        self.V = new_V

    def _load_block_to_bottom(self, y_block_bits: Sequence[int] | np.ndarray) -> None:
        """将 4096 bit 接收块按 encoder 输出顺序写入窗口底部 2 行。输入 ndarray(4096,)，无输出。"""
        y = self._as_binary_vector(y_block_bits, self.output_block_bits)
        bottom_row0 = self.window_rows - 2
        bottom_row1 = self.window_rows - 1
        idx = 0
        for C in range(self.N // self.B):
            for R in [bottom_row0, bottom_row1]:
                for r in range(self.B):
                    for c in range(self.B):
                        self._set_v(R, C, r, c, int(y[idx]))
                        idx += 1

    def _emit_top_block(self) -> np.ndarray:
        """按标准顺序读取窗口顶部 2 行并序列化为 4096 bit。无输入，输出 ndarray(4096,)。"""
        out = np.zeros(self.output_block_bits, dtype=np.int32)
        idx = 0
        for C in range(self.N // self.B):
            for R in [0, 1]:
                for r in range(self.B):
                    for c in range(self.B):
                        out[idx] = self._get_v(R, C, r, c)
                        idx += 1
        return out

    def assemble_component_codeword(self, R: int, r: int) -> np.ndarray:
        """从 V 中拼出 component codeword (R,r) 的 256 bit。输入行 R 和位内行 r，输出 ndarray(256,)。"""
        x = np.zeros(self.n_component, dtype=np.int32)
        for k in range(self.N):
            x[k] = self._get_v(*self._front_coord(R, r, k))
        for j in range(self.N):
            x[self.N + j] = self._get_v(*self._back_coord(R, r, j))
        return x

    def _write_component_codeword(self, R: int, r: int, decoded_word: np.ndarray) -> int:
        """将译码结果回写到 V（front + back 各 128 bit），返回翻转 bit 数。输入 R,r,ndarray(256,)，输出 int。"""
        decoded = self._as_binary_vector(decoded_word, self.n_component)
        flips = 0
        for k in range(self.N):
            coord = self._front_coord(R, r, k)
            if 0 <= coord[0] < self.window_rows:
                old_value = self._get_v(*coord)
                new_value = int(decoded[k])
                if old_value != new_value:
                    flips += 1
                    self._set_v(*coord, new_value)
        for j in range(self.N):
            coord = self._back_coord(R, r, j)
            old_value = self._get_v(*coord)
            new_value = int(decoded[self.N + j])
            if old_value != new_value:
                flips += 1
                self._set_v(*coord, new_value)
        return flips

    def _run_one_hard_stage(self, stage_index: int) -> tuple[HardStageStats, np.ndarray]:
        """对 back 行 2×B 个 component codeword 依次 BCH 译码并回写。

        返回 (HardStageStats, failure_flags)。
        failure_flags: (32,) int32，failure_flags[half*B + r] = 1 表示 codeword 译码 failure。
        half=0 对应 R=back_start，half=1 对应 R=back_start+1。
        """
        H = self.hard_iterations
        back_start = 20 * (H - stage_index)
        front_start = back_start - 20
        front_end = back_start - 1
        back_end = back_start + 1

        component_calls = 0
        valid_count = 0
        corrected_count = 0
        failure_count = 0
        bit_flips = 0
        failure_flags = np.zeros(2 * self.B, dtype=np.int32)

        for half_idx, R in enumerate([back_start, back_start + 1]):
            for r in range(self.B):
                component_calls += 1
                cw = self.assemble_component_codeword(R, r)
                dec = self.ebch.decode(cw)

                if dec.status == EBCHStatus.VALID_CODEWORD:
                    valid_count += 1
                    bit_flips += self._write_component_codeword(R, r, dec.word)
                elif dec.status == EBCHStatus.CORRECTED:
                    corrected_count += 1
                    bit_flips += self._write_component_codeword(R, r, dec.word)
                else:
                    failure_count += 1
                    failure_flags[half_idx * self.B + r] = 1

        stats = HardStageStats(
            stage_index=stage_index,
            front_row_range=(front_start, front_end),
            back_row_range=(back_start, back_end),
            component_calls=component_calls,
            valid_count=valid_count,
            corrected_count=corrected_count,
            failure_count=failure_count,
            bit_flips=bit_flips,
        )
        return stats, failure_flags

    def _run_all_hard_stages(self) -> tuple[list[HardStageStats], list[np.ndarray]]:
        """从 stage 0 到 stage H-1 依次执行硬译码（Gauss-Seidel 顺序）。

        返回 (stage_stats_list, all_stage_failure_flags)。
        all_stage_failure_flags: list of (32,) int32，每个 stage 的 failure 标记。
        all_stage_failure_flags[-1] 即最后一个 stage 的 failure 标记。
        """
        stats: list[HardStageStats] = []
        all_failure_flags: list[np.ndarray] = []
        for stage_idx in range(self.hard_iterations):
            stage_stat, failure_flags = self._run_one_hard_stage(stage_idx)
            stats.append(stage_stat)
            all_failure_flags.append(failure_flags)
        return stats, all_failure_flags

    def _apply_refiner(
        self,
        ibdd_out_bits: np.ndarray,
        rx_hard_bits: np.ndarray,
        failure_flags: np.ndarray,
    ) -> np.ndarray:
        """如果 refiner 已设置，构造 4 通道特征并调用补刀；否则直接返回 ibdd_out_bits。"""
        if self.refiner is None:
            return ibdd_out_bits

        from ofec.models.refiner import build_input_features, build_failure_map
        fmap = build_failure_map(failure_flags, B=self.B, N=self.N)
        features = build_input_features(ibdd_out_bits, rx_hard_bits, fmap)
        return self.refiner.refine(features, ibdd_out_bits)

    def push_received_output_block(self, y_block_bits: Sequence[int] | np.ndarray) -> DecodeCycleResult:
        """push 一个 4096 bit 接收块，窗口满后执行 H 次硬译码并 emit 顶部块。

        输入 ndarray(4096,)，输出 DecodeCycleResult（含训练样本中间量）。

        纯 iBDD 模式：output_block = ibdd_out_bits
        iBDD + CNN 模式：output_block = refiner.refine(features, ibdd_out_bits)
        """
        rx_block = self._as_binary_vector(y_block_bits, self.output_block_bits)
        # 保存 rx_hard_bits 到 FIFO 队列，与后续 emit 的 output block 对应
        self._rx_queue.append(rx_block.copy())

        if self.filled_blocks > 0:
            self._shift_window_up_by_two_rows()

        self._load_block_to_bottom(rx_block)
        self.filled_blocks = min(self.filled_blocks + 1, self.window_blocks)

        if self.filled_blocks < self.window_blocks:
            return DecodeCycleResult(window_ready=False, output_block=None, stage_stats=[])

        # 窗口就绪：从 FIFO 队列取出最早的 rx block（对应当前 emit 的顶部 block）
        rx_hard = self._rx_queue.popleft()

        stage_stats, all_failure_flags = self._run_all_hard_stages()
        failure_flags = all_failure_flags[-1]  # 最后一个 stage 的快捷引用
        ibdd_out = self._emit_top_block()

        # 应用 refiner（如果启用）
        output_block = self._apply_refiner(ibdd_out, rx_hard, failure_flags)

        return DecodeCycleResult(
            window_ready=True,
            output_block=output_block,
            stage_stats=stage_stats,
            ibdd_out_bits=ibdd_out,
            rx_hard_bits=rx_hard,
            failure_flags=failure_flags,
            all_stage_failure_flags=all_failure_flags,
        )

    def decode_stream(
        self,
        received_blocks: Sequence[np.ndarray],
    ) -> tuple[list[np.ndarray], list[DecodeCycleResult]]:
        """批量解码接收块序列，末尾纯移窗 flush，总输出数等于输入数。

        输入 list[ndarray(4096,)]，输出 (decoded_blocks, cycle_results)。
        """
        outputs: list[np.ndarray] = []
        cycle_results: list[DecodeCycleResult] = []

        for block in received_blocks:
            result = self.push_received_output_block(block)
            cycle_results.append(result)
            if result.window_ready and result.output_block is not None:
                outputs.append(result.output_block)

        # flush 阶段：纯移窗，无 iBDD 译码
        for _ in range(self.window_blocks - 1):
            self._shift_window_up_by_two_rows()
            output_block = self._emit_top_block()
            # flush 时从队列取对应的 rx_hard_bits
            rx_hard = self._rx_queue.popleft() if self._rx_queue else None

            result = DecodeCycleResult(
                window_ready=True,
                output_block=output_block,
                stage_stats=[],
                ibdd_out_bits=output_block,
                rx_hard_bits=rx_hard,
                failure_flags=None,
            )
            cycle_results.append(result)
            outputs.append(output_block)

        return outputs, cycle_results

    @staticmethod
    def collect_train_sample(
        result: DecodeCycleResult,
        tx_truth_bits: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """从一次 DecodeCycleResult 中提取训练样本所需的全部中间量。

        调用方在离线仿真时可逐个 block 调用此方法，方便收集数据。

        Args:
            result: push_received_output_block 或 decode_stream 返回的 DecodeCycleResult
            tx_truth_bits: (4096,) int32 — 可选的发送端真值

        Returns:
            dict 包含：
              "ibdd_out_bits": (4096,) int32
              "rx_hard_bits":  (4096,) int32
              "xor_diff":      (4096,) int32 — ibdd_out_bits XOR rx_hard_bits
              "failure_flags": (32,) int32 — 最后一个 stage 的 failure
              "all_stage_failure_flags": list[(32,)] — 所有 stage 的 failure（仅 steady-state 有）
              "error_mask":    (4096,) int32 — ibdd_out_bits XOR tx_truth_bits（仅当提供 tx_truth_bits）
        """
        assert result.window_ready and result.ibdd_out_bits is not None
        ibdd = result.ibdd_out_bits
        rx = result.rx_hard_bits
        assert rx is not None

        sample: dict[str, np.ndarray] = {
            "ibdd_out_bits": ibdd.copy(),
            "rx_hard_bits": rx.copy(),
            "xor_diff": (ibdd ^ rx).astype(np.int32),
        }
        if result.failure_flags is not None:
            sample["failure_flags"] = result.failure_flags.copy()
        else:
            sample["failure_flags"] = np.zeros(32, dtype=np.int32)

        if result.all_stage_failure_flags is not None:
            sample["all_stage_failure_flags"] = [f.copy() for f in result.all_stage_failure_flags]

        if tx_truth_bits is not None:
            tx = np.asarray(tx_truth_bits, dtype=np.int32)
            sample["error_mask"] = (ibdd ^ tx).astype(np.int32)

        return sample
