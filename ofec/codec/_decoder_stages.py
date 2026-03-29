from __future__ import annotations

"""Hard stage 执行逻辑。

这个模块把“一个 stage 怎么跑”和“所有 stage 怎么依次跑”从主 decoder 调度器中拆开，
便于后续单独优化 stage 调度、并行化或替换执行后端。
"""

import numpy as np

from ofec.codec._decoder_types import HardStageStats
from ofec.codec.ebch import EBCHStatus


def run_one_hard_stage(
    *,
    window,
    ebch,
    hard_iterations: int,
    B: int,
    stage_index: int,
    execution_mode: str = "serial",
) -> tuple[HardStageStats, np.ndarray]:
    """执行一个 hard stage，并返回统计信息与 failure flags。"""
    back_start = 20 * (hard_iterations - stage_index)
    front_start = back_start - 20
    front_end = back_start - 1
    back_end = back_start + 1

    component_calls = 0
    valid_count = 0
    corrected_count = 0
    failure_count = 0
    bit_flips = 0
    failure_flags = np.zeros(2 * B, dtype=np.int32)

    if execution_mode == "batched":
        rows = np.repeat(np.array([back_start, back_start + 1], dtype=np.int32), B)
        local_rows = np.tile(np.arange(B, dtype=np.int32), 2)
        component_calls = rows.size
        codewords = window.assemble_component_codewords_batch(rows, local_rows)
        decode_results = ebch.decode_many(codewords)

        success_mask = np.zeros(rows.size, dtype=bool)
        decoded_words = np.zeros_like(codewords)
        for idx, dec in enumerate(decode_results):
            if dec.status == EBCHStatus.VALID_CODEWORD:
                valid_count += 1
                success_mask[idx] = True
                decoded_words[idx] = dec.word
            elif dec.status == EBCHStatus.CORRECTED:
                corrected_count += 1
                success_mask[idx] = True
                decoded_words[idx] = dec.word
            else:
                failure_count += 1
                failure_flags[idx] = 1

        if np.any(success_mask):
            bit_flips += window.write_component_codewords_batch(
                rows[success_mask],
                local_rows[success_mask],
                decoded_words[success_mask],
            )
    else:
        for half_idx, R in enumerate([back_start, back_start + 1]):
            for r in range(B):
                component_calls += 1
                cw = window.assemble_component_codeword(R, r)
                dec = ebch.decode(cw)

                if dec.status == EBCHStatus.VALID_CODEWORD:
                    valid_count += 1
                    bit_flips += window.write_component_codeword(R, r, dec.word)
                elif dec.status == EBCHStatus.CORRECTED:
                    corrected_count += 1
                    bit_flips += window.write_component_codeword(R, r, dec.word)
                else:
                    failure_count += 1
                    failure_flags[half_idx * B + r] = 1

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


def run_all_hard_stages(
    *,
    window,
    ebch,
    hard_iterations: int,
    B: int,
    execution_mode: str = "serial",
) -> tuple[list[HardStageStats], list[np.ndarray]]:
    """按顺序运行全部 hard stage。"""
    stats: list[HardStageStats] = []
    all_failure_flags: list[np.ndarray] = []
    for stage_idx in range(hard_iterations):
        stage_stat, failure_flags = run_one_hard_stage(
            window=window,
            ebch=ebch,
            hard_iterations=hard_iterations,
            B=B,
            stage_index=stage_idx,
            execution_mode=execution_mode,
        )
        stats.append(stage_stat)
        all_failure_flags.append(failure_flags)
    return stats, all_failure_flags
