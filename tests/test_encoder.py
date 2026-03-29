"""
tests/test_encoder.py

OFEC 单路编码器测试，对应原 test_ofec.py。
使用 pytest 风格，直接运行：pytest tests/test_encoder.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from ofec.codec.ebch import EBCH256_239, EBCHStatus
from ofec.codec.encoder import OFECSingleEncoder

RNG = np.random.default_rng(42)


@pytest.fixture(scope="module")
def ebch() -> EBCH256_239:
    return EBCH256_239(t=2)


# ──────────────────────────────────────────────
# Test 1: eBCH 单独编解码（全零）
# ──────────────────────────────────────────────

def test_ebch_encode_decode_allzero(ebch: EBCH256_239) -> None:
    """全零 239-bit 信息 -> 256-bit 全零码字 -> VALID_CODEWORD"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info)
    result = ebch.decode(cw)

    assert len(cw) == 256
    assert bool(np.all(cw == 0))
    assert result.status == EBCHStatus.VALID_CODEWORD
    assert result.bch_error_indicator == 0


# ──────────────────────────────────────────────
# Test 2: 单路 OFEC encoder，全零输入
# ──────────────────────────────────────────────

def test_single_encoder_allzero(ebch: EBCH256_239) -> None:
    """全零 3552-bit 输入 -> 输出应全零（全零是合法 BCH 码字，back 区全零）"""
    encoder = OFECSingleEncoder(ebch)
    u_block = np.zeros(3552, dtype=np.int32)
    out_block = encoder.encode_input_block(u_block)

    assert len(out_block) == 4096
    assert bool(np.all(out_block == 0))


# ──────────────────────────────────────────────
# Test 3: 随机非零输入，验证 32 个分量码字全部 valid
# ──────────────────────────────────────────────

def test_single_encoder_random_component_codewords(ebch: EBCH256_239) -> None:
    """
    随机 3552-bit 输入，编码后提取全部 32 个分量码字，
    逐一用 eBCH 解码验证均为 VALID_CODEWORD —— 端到端正确性的核心证明
    """
    encoder = OFECSingleEncoder(ebch)
    u_rand = RNG.integers(0, 2, size=3552, dtype=np.int32)
    out = encoder.encode_input_block(u_rand)

    assert len(out) == 4096
    assert int(np.sum(out)) > 0, "随机输入应产生非全零输出"

    ebch_checker = EBCH256_239(t=2)
    P = 0  # 第 0 个输入块对应 R=0,1
    for half in range(2):
        R = 2 * P + half
        for r in range(16):
            cw256 = encoder.get_component_codeword(R, r)
            dec = ebch_checker.decode(cw256)
            assert dec.status == EBCHStatus.VALID_CODEWORD, \
                f"R={R} r={r}: expected VALID_CODEWORD, got {dec.status}"


# ──────────────────────────────────────────────
# Test 4: block_index 递增
# ──────────────────────────────────────────────

def test_encoder_block_index_increments(ebch: EBCH256_239) -> None:
    """每次 encode_input_block 后 block_index 应递增"""
    encoder = OFECSingleEncoder(ebch)
    for expected_idx in range(1, 4):
        encoder.encode_input_block(np.zeros(3552, dtype=np.int32))
        assert encoder.block_index == expected_idx


def test_single_encoder_batched_mode_matches_serial(ebch: EBCH256_239) -> None:
    """批处理编码路径应与串行参考路径逐块一致。"""
    serial_encoder = OFECSingleEncoder(ebch, execution_mode="serial")
    batched_encoder = OFECSingleEncoder(ebch, execution_mode="batched")
    rng = np.random.default_rng(20260328)

    for _ in range(3):
        u_block = rng.integers(0, 2, size=3552, dtype=np.int32)
        serial_out = serial_encoder.encode_input_block(u_block)
        batched_out = batched_encoder.encode_input_block(u_block)
        assert np.array_equal(serial_out, batched_out)
