"""
tests/test_decoder.py

OFEC 窗口式 HIHO 解码器测试，对应原 test_ofec_dec.py，并新增两个测试。
使用 pytest 风格，直接运行：pytest tests/test_decoder.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig
from ofec.codec.encoder import OFECSingleEncoder
from ofec.codec.decoder import OFECSingleWindowedHIHODecoder


# ──────────────────────────────────────────────
# 共用工具函数
# ──────────────────────────────────────────────

def flip_positions(block: np.ndarray, positions: list[int]) -> np.ndarray:
    """翻转 4096-bit block 中指定位置的 bit"""
    out = block.copy()
    for pos in positions:
        out[pos] ^= 1
    return out


def count_bit_errors(blocks_a: list[np.ndarray], blocks_b: list[np.ndarray]) -> int:
    """统计两组 block 的总 bit error 数"""
    return sum(int(np.sum(a ^ b)) for a, b in zip(blocks_a, blocks_b))


def build_tx_blocks(
    encoder: OFECSingleEncoder,
    num_blocks: int,
    seed: int = 20260312,
) -> list[np.ndarray]:
    """随机生成并编码若干个单路 encoder 输入块"""
    rng = np.random.default_rng(seed)
    return [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def cfg() -> OFECConfig:
    return OFECConfig()


@pytest.fixture(scope="module")
def ebch() -> EBCH256_239:
    return EBCH256_239(t=2)


@pytest.fixture(scope="module")
def tx_blocks(cfg: OFECConfig, ebch: EBCH256_239) -> list[np.ndarray]:
    """生成足够多的编码块（window_blocks + 4），供多个测试共用"""
    H = 2
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    tmp_decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    num_blocks = tmp_decoder.window_blocks + 4
    return build_tx_blocks(encoder, num_blocks=num_blocks, seed=20260312)


# ──────────────────────────────────────────────
# Test 1: 无错测试（原 run_no_error_case）
# ──────────────────────────────────────────────

def test_no_error(tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """
    无错情况：tx_blocks 直接送 decoder，全部 len(tx_blocks) 个输出应与 tx 完全一致。

    Fix 2（flush）效果：
      修复前输出 len(tx) - (window_blocks-1) 个（流水线尾部不排出）
      修复后输出 len(tx) 个（flush 把最后 window_blocks-1 个真实块排出）
    """
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, cycle_results = decoder.decode_stream(tx_blocks)

    # Fix 2 后：输出数量应等于输入数量
    assert len(decoded_blocks) == len(tx_blocks), (
        f"Expected {len(tx_blocks)} decoded blocks, got {len(decoded_blocks)}"
    )

    post_errors = count_bit_errors(decoded_blocks, tx_blocks)
    assert post_errors == 0, f"无错输入下应输出 0 bit error，但得到 {post_errors}"


# ──────────────────────────────────────────────
# Test 2: 人工加错测试（原 run_error_injection_case）
# ──────────────────────────────────────────────

def test_error_injection(tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """
    在若干较早的 block 上翻若干 bit，验证 iBDD 能纠正错误
    （译码后 bit error 数 < 译码前）
    """
    H = 2
    rx_blocks = [blk.copy() for blk in tx_blocks]

    error_plan = {
        0: [10],
        1: [100, 101],
        2: [300, 700, 701],
    }
    for block_idx, positions in error_plan.items():
        if block_idx < len(rx_blocks):
            rx_blocks[block_idx] = flip_positions(rx_blocks[block_idx], positions)

    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, cycle_results = decoder.decode_stream(rx_blocks)

    pre_errors = count_bit_errors(rx_blocks, tx_blocks)
    post_errors = count_bit_errors(decoded_blocks, tx_blocks)

    assert pre_errors > 0, "注入错误后应有 bit error"
    assert post_errors < pre_errors, (
        f"iBDD 应减少错误：pre={pre_errors}, post={post_errors}"
    )


# ──────────────────────────────────────────────
# Test 3: flush 完整性验证（Fix 2 专项测试）
# ──────────────────────────────────────────────

def test_flush_output_count(cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """
    Fix 2 验证：decode_stream 总输出数 = len(tx)

    修复前：只输出 len(tx) - (window_blocks-1) 个（流水线尾部不排出）
    修复后：总输出 = len(tx)（flush 把最后 window_blocks-1 个真实块排出）
    """
    H = 2
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)

    num_blocks = decoder.window_blocks + 3
    tx = build_tx_blocks(encoder, num_blocks=num_blocks, seed=777)

    decoded, _ = decoder.decode_stream(tx)

    assert len(decoded) == len(tx), (
        f"Fix 2: 期望输出 {len(tx)} 个 block，实际得到 {len(decoded)} 个"
    )


# ──────────────────────────────────────────────
# Test 4: window_ready 次数与输出 block 数一致
# ──────────────────────────────────────────────

def test_window_ready_count(cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """
    每次 window_ready=True 都应对应一个非空输出块，
    且 window_ready 的总次数 == len(decoded_blocks)
    """
    H = 2
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)

    num_blocks = decoder.window_blocks + 5
    tx = build_tx_blocks(encoder, num_blocks=num_blocks, seed=888)

    decoded, cycle_results = decoder.decode_stream(tx)

    ready_count = sum(1 for c in cycle_results if c.window_ready)
    assert ready_count == len(decoded), (
        f"window_ready 次数 {ready_count} 应等于输出 block 数 {len(decoded)}"
    )

    # 所有 window_ready 的结果都应有非空输出
    for c in cycle_results:
        if c.window_ready:
            assert c.output_block is not None


def test_batched_decoder_matches_serial_reference(cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """批处理 decoder 路径在同一输入流上应与串行参考路径一致。"""
    H = 2
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg, execution_mode="serial")
    tx = build_tx_blocks(encoder, num_blocks=10 * H + 5, seed=20260328)
    rx = [flip_positions(block, [idx % 100, (idx % 100) + 11]) for idx, block in enumerate(tx[:4])] + tx[4:]

    serial_decoder = OFECSingleWindowedHIHODecoder(
        ebch=ebch,
        hard_iterations=H,
        config=cfg,
        execution_mode="serial",
    )
    batched_decoder = OFECSingleWindowedHIHODecoder(
        ebch=ebch,
        hard_iterations=H,
        config=cfg,
        execution_mode="batched",
    )

    serial_decoded, serial_cycles = serial_decoder.decode_stream(rx)
    batched_decoded, batched_cycles = batched_decoder.decode_stream(rx)

    assert len(serial_decoded) == len(batched_decoded)
    for serial_block, batched_block in zip(serial_decoded, batched_decoded):
        assert np.array_equal(serial_block, batched_block)

    assert len(serial_cycles) == len(batched_cycles)
    for serial_cycle, batched_cycle in zip(serial_cycles, batched_cycles):
        assert serial_cycle.window_ready == batched_cycle.window_ready
        if serial_cycle.output_block is None:
            assert batched_cycle.output_block is None
        else:
            assert np.array_equal(serial_cycle.output_block, batched_cycle.output_block)
        assert len(serial_cycle.stage_stats) == len(batched_cycle.stage_stats)
        for serial_stage, batched_stage in zip(serial_cycle.stage_stats, batched_cycle.stage_stats):
            assert serial_stage == batched_stage
