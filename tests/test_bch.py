"""
tests/test_bch.py

eBCH(256,239) 编解码测试，合并原 test_bch_01.py 和 test_bch_01_extended.py。
使用 pytest 风格，直接运行：pytest tests/test_bch.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from ofec.codec.ebch import EBCH256_239, EBCHStatus


@pytest.fixture(scope="module")
def ebch() -> EBCH256_239:
    return EBCH256_239(t=2)


# ──────────────────────────────────────────────
# 基础编解码
# ──────────────────────────────────────────────

def test_zero_errors(ebch: EBCH256_239) -> None:
    """无错：全零信息字 -> 编码 -> 解码应为 VALID_CODEWORD"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info)
    result = ebch.decode(cw)

    assert len(cw) == 256
    assert result.status == EBCHStatus.VALID_CODEWORD
    assert result.bch_error_indicator == 0
    assert int(np.sum(result.error_location)) == 0


def test_one_error(ebch: EBCH256_239) -> None:
    """1 个错误（在纠错能力 t=2 以内）-> CORRECTED"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info).copy()
    cw[42] ^= 1  # 翻转第 42 位

    result = ebch.decode(cw)
    assert result.status == EBCHStatus.CORRECTED
    assert int(np.sum(result.error_location)) == 1


def test_two_errors(ebch: EBCH256_239) -> None:
    """2 个错误（恰好在纠错能力边界）-> CORRECTED"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info).copy()
    cw[10] ^= 1
    cw[200] ^= 1

    result = ebch.decode(cw)
    assert result.status == EBCHStatus.CORRECTED
    assert int(np.sum(result.error_location)) == 2


def test_three_errors(ebch: EBCH256_239) -> None:
    """3 个错误（超出纠错能力）-> DECODE_FAILURE"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info).copy()
    cw[1] ^= 1
    cw[50] ^= 1
    cw[150] ^= 1

    result = ebch.decode(cw)
    assert result.status == EBCHStatus.DECODE_FAILURE


def test_parity_flip_only(ebch: EBCH256_239) -> None:
    """仅翻转扩展奇偶位（第 255 位）-> CORRECTED，1 个 de 翻转"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info).copy()
    cw[255] ^= 1  # 翻转最后 1 位（扩展奇偶）

    result = ebch.decode(cw)
    assert result.status == EBCHStatus.CORRECTED
    assert result.parity_flip == 1


def test_encode_decode_roundtrip_random() -> None:
    """随机非零信息 -> 编码 -> 解码应为 VALID_CODEWORD（无信道错误）"""
    rng = np.random.default_rng(42)
    ebch = EBCH256_239(t=2)

    for _ in range(10):
        info = rng.integers(0, 2, size=239, dtype=np.int32)
        cw = ebch.encode(info)
        result = ebch.decode(cw)
        assert result.status == EBCHStatus.VALID_CODEWORD, \
            f"Expected VALID_CODEWORD but got {result.status}"


# ──────────────────────────────────────────────
# 扩展：超出纠错能力的检错行为
# ──────────────────────────────────────────────

def test_four_errors_may_fail(ebch: EBCH256_239) -> None:
    """4 个错误是边界情况：可能被检出（FAILURE）也可能误判为成功，不强制断言"""
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info).copy()
    for pos in [5, 30, 100, 200]:
        cw[pos] ^= 1

    result = ebch.decode(cw)
    # 不强制要求 FAILURE，只记录结果（已知边界行为）
    assert result.status in (EBCHStatus.DECODE_FAILURE, EBCHStatus.CORRECTED)


def test_ten_errors_decode_failure(ebch: EBCH256_239) -> None:
    """
    10 个错误（远超 t=2）-> 期望 DECODE_FAILURE。
    若 BCH 发生误纠（false correction），仍要求检测到了至少 1 个错误。
    """
    info = np.zeros(239, dtype=np.int32)
    cw = ebch.encode(info).copy()
    for pos in range(0, 200, 20):
        cw[pos] ^= 1

    result = ebch.decode(cw)
    if result.status == EBCHStatus.CORRECTED:
        # 误纠边界情况：允许通过，但 total_error_estimate > 0
        assert result.total_error_estimate is not None and result.total_error_estimate > 0
    else:
        assert result.status == EBCHStatus.DECODE_FAILURE
