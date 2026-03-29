from __future__ import annotations

"""单路 OFEC HIHO decoder 对外入口。

主类保留对外接口与高层调度：
- 接收块进入窗口
- 触发 hard stage
- 结合 refiner 生成最终输出
- flush / export / import

窗口内部状态与 stage 执行细节已拆到私有模块，便于阅读和后续优化。
"""

from collections import deque
from collections.abc import Sequence
from typing import Optional

import numpy as np

from ofec.codec._decoder_stages import run_all_hard_stages
from ofec.codec._decoder_types import DecodeCycleResult, HardStageStats
from ofec.codec._decoder_window import DenseDecoderWindow, as_binary_vector
from ofec.codec.config import OFECConfig
from ofec.codec.ebch import EBCH256_239


class OFECSingleWindowedHIHODecoder:
    """Single-lane OFEC HIHO decoder with dense window storage."""

    def __init__(
        self,
        ebch: EBCH256_239,
        hard_iterations: int,
        config: OFECConfig | None = None,
        refiner: object | None = None,
        execution_mode: str = "serial",
    ):
        if hard_iterations <= 0:
            raise ValueError("hard_iterations must be >= 1")
        if execution_mode not in {"serial", "batched"}:
            raise ValueError(f"Unsupported execution_mode {execution_mode!r}")

        self.ebch = ebch
        self.cfg = config if config is not None else OFECConfig()
        self.N = self.cfg.N
        self.B = self.cfg.B
        self.G = self.cfg.G
        self.k_component = self.cfg.K_component
        self.n_component = self.cfg.N_component
        self.hard_iterations = hard_iterations
        self.output_block_bits = 2 * self.B * self.N
        self.refiner = refiner
        self.execution_mode = execution_mode
        self.filled_blocks = 0
        self._rx_queue: deque[np.ndarray] = deque()
        self._window = DenseDecoderWindow(
            N=self.N,
            B=self.B,
            G=self.G,
            n_component=self.n_component,
            hard_iterations=self.hard_iterations,
        )
        self.window_rows = self._window.window_rows
        self.window_blocks = self._window.window_blocks

    @staticmethod
    def _as_binary_vector(bits: Sequence[int] | np.ndarray, expected_len: int) -> np.ndarray:
        return as_binary_vector(bits, expected_len)

    def reset(self) -> None:
        self._window.reset()
        self.filled_blocks = 0
        self._rx_queue.clear()

    def _shift_window_up_by_two_rows(self) -> None:
        self._window.shift_up_by_two_rows()

    def _emit_top_block(self) -> np.ndarray:
        return self._window.emit_top_block()

    def assemble_component_codeword(self, R: int, r: int) -> np.ndarray:
        return self._window.assemble_component_codeword(R, r)

    def _run_all_hard_stages(self) -> tuple[list[HardStageStats], list[np.ndarray]]:
        """运行当前窗口对应的全部 hard stage。"""
        return run_all_hard_stages(
            window=self._window,
            ebch=self.ebch,
            hard_iterations=self.hard_iterations,
            B=self.B,
            execution_mode=self.execution_mode,
        )

    def _apply_refiner(
        self,
        ibdd_out_bits: np.ndarray,
        rx_hard_bits: np.ndarray,
        failure_flags: np.ndarray,
    ) -> np.ndarray:
        """如配置了 refiner，则在 iBDD 输出后执行补刀。"""
        if self.refiner is None:
            return ibdd_out_bits

        from ofec.models.refiner import build_failure_map, build_input_features

        fmap = build_failure_map(failure_flags, B=self.B, N=self.N)
        features = build_input_features(ibdd_out_bits, rx_hard_bits, fmap)
        return self.refiner.refine(features, ibdd_out_bits)

    def push_received_output_block(self, y_block_bits: Sequence[int] | np.ndarray) -> DecodeCycleResult:
        """压入一个接收块；若窗口已就绪，则返回本周期解码结果。"""
        rx_block = self._as_binary_vector(y_block_bits, self.output_block_bits)
        self._rx_queue.append(rx_block.copy())

        if self.filled_blocks > 0:
            self._shift_window_up_by_two_rows()

        self._window.load_block_to_bottom(rx_block)
        self.filled_blocks = min(self.filled_blocks + 1, self.window_blocks)

        if self.filled_blocks < self.window_blocks:
            return DecodeCycleResult(window_ready=False, output_block=None, stage_stats=[])

        rx_hard = self._rx_queue.popleft()
        stage_stats, all_failure_flags = self._run_all_hard_stages()
        failure_flags = all_failure_flags[-1]
        ibdd_out = self._emit_top_block()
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
        """批量解码一串接收块，并在末尾完成 flush。"""
        outputs: list[np.ndarray] = []
        cycle_results: list[DecodeCycleResult] = []

        for block in received_blocks:
            result = self.push_received_output_block(block)
            cycle_results.append(result)
            if result.window_ready and result.output_block is not None:
                outputs.append(result.output_block)

        for _ in range(self.window_blocks - 1):
            self._shift_window_up_by_two_rows()
            output_block = self._emit_top_block()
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

    def export_state(self) -> dict[str, object]:
        """导出用于 checkpoint 的最小运行时状态。"""
        window_state = self._window.export_state()
        return {
            "filled_blocks": int(self.filled_blocks),
            "head": int(window_state["head"]),
            "state": window_state["state"],
            "rx_queue": [block.copy() for block in self._rx_queue],
        }

    def import_state(self, state: dict[str, object]) -> None:
        """恢复由 `export_state()` 生成的 decoder 状态。"""
        self.filled_blocks = int(state["filled_blocks"])
        self._window.import_state(
            {
                "head": state["head"],
                "state": state["state"],
            }
        )
        self._rx_queue = deque(np.asarray(block, dtype=np.int32).copy() for block in state["rx_queue"])

    @staticmethod
    def collect_train_sample(
        result: DecodeCycleResult,
        tx_truth_bits: Optional[np.ndarray] = None,
    ) -> dict[str, np.ndarray]:
        """从一次 steady-state 解码结果中提取训练样本。"""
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


__all__ = [
    "HardStageStats",
    "DecodeCycleResult",
    "OFECSingleWindowedHIHODecoder",
]
