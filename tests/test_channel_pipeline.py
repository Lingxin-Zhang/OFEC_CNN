"""
tests/test_channel_pipeline.py

验证 OFEC encode -> 16QAM modulate -> AWGN -> hard demodulate -> iBDD decode 端到端流水线。

测试分三层：
  1. test_16qam_no_noise      : 无噪声下调制/解调零误差
  2. test_16qam_ber_high_snr  : 高 SNR (20 dB) 下 BER 极低 (<1e-4)
  3. test_ofec_pipeline_no_noise : 全链路无噪声，OFEC decoder 输出 0 bit error
  4. test_ofec_pipeline_low_snr  : 低 SNR 下，OFEC decoder 输出误差 < 信道误差
  5. test_ofec_pipeline_ber_table: 不同 SNR 下打印 BER 对比表（不做强断言，供人工审阅）
"""
from __future__ import annotations

import numpy as np
import pytest

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig
from ofec.codec.encoder import OFECSingleEncoder
from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
from ofec.channel.qam import modulate_16qam, awgn_channel, demodulate_16qam_hard


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def build_tx_blocks(encoder: OFECSingleEncoder, num_blocks: int, seed: int) -> list[np.ndarray]:
    """生成并编码若干 OFEC 输出块。"""
    rng = np.random.default_rng(seed)
    return [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]


def blocks_to_bits(blocks: list[np.ndarray]) -> np.ndarray:
    """将 block 列表拼接为一维 bit 序列。"""
    return np.concatenate(blocks)


def bits_to_blocks(bits: np.ndarray, block_size: int) -> list[np.ndarray]:
    """将一维 bit 序列拆分为 block 列表。"""
    return [bits[i * block_size:(i + 1) * block_size].copy() for i in range(len(bits) // block_size)]


def pass_through_channel(tx_blocks: list[np.ndarray], snr_db: float, rng: np.random.Generator) -> list[np.ndarray]:
    """将 tx_blocks 经 16QAM 调制 -> AWGN -> 硬解调，返回 rx_blocks。"""
    tx_bits = blocks_to_bits(tx_blocks)
    symbols = modulate_16qam(tx_bits)
    rx_symbols = awgn_channel(symbols, snr_db=snr_db, rng=rng)
    rx_bits = demodulate_16qam_hard(rx_symbols)
    return bits_to_blocks(rx_bits, tx_blocks[0].size)


def count_bit_errors(a: list[np.ndarray], b: list[np.ndarray]) -> int:
    """统计两组 block 列表的总 bit error 数量。"""
    return int(sum(np.sum(x ^ y) for x, y in zip(a, b)))


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def codec_pair():
    """返回 (encoder, decoder, cfg, ebch) 共用实例。"""
    cfg = OFECConfig()
    ebch = EBCH256_239(t=2)
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    return cfg, ebch, encoder


# ──────────────────────────────────────────────
# Test 1: 16QAM 无噪声
# ──────────────────────────────────────────────

def test_16qam_no_noise():
    """无噪声 16QAM 调制/解调，bit error = 0，符号功率均值 = 1。"""
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=4000, dtype=np.int32)
    syms = modulate_16qam(bits)
    # 随机 bit 序列对应的样本均值有统计波动，容差取 1%
    assert abs(float(np.mean(np.abs(syms) ** 2)) - 1.0) < 0.01, "平均符号功率应接近 1"
    recovered = demodulate_16qam_hard(syms)
    assert int(np.sum(recovered ^ bits)) == 0, "无噪声下应零 bit error"


# ──────────────────────────────────────────────
# Test 2: 16QAM 高 SNR BER
# ──────────────────────────────────────────────

def test_16qam_ber_high_snr():
    """SNR=20dB 时 16QAM 原始 BER 应极低（< 1e-4）。"""
    rng = np.random.default_rng(42)
    n_bits = 400000
    bits = rng.integers(0, 2, size=n_bits, dtype=np.int32)
    syms = modulate_16qam(bits)
    rx = awgn_channel(syms, snr_db=20.0, rng=rng)
    recovered = demodulate_16qam_hard(rx)
    ber = float(np.sum(recovered ^ bits)) / n_bits
    assert ber < 1e-4, f"20dB SNR 下 BER 应 < 1e-4，实际 {ber:.2e}"


# ──────────────────────────────────────────────
# Test 3: 全链路无噪声
# ──────────────────────────────────────────────

def test_ofec_pipeline_no_noise(codec_pair):
    """无噪声全链路：OFEC encode -> 16QAM -> 无噪声 -> demod -> iBDD，应 0 bit error。"""
    cfg, ebch, encoder = codec_pair
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    num_blocks = decoder.window_blocks + 4

    tx_blocks = build_tx_blocks(encoder, num_blocks=num_blocks, seed=2025)
    tx_bits = blocks_to_bits(tx_blocks)

    # 16QAM 调制后不加噪声，直接解调
    syms = modulate_16qam(tx_bits)
    rx_bits = demodulate_16qam_hard(syms)
    rx_blocks = bits_to_blocks(rx_bits, tx_blocks[0].size)

    assert count_bit_errors(rx_blocks, tx_blocks) == 0, "无噪声信道解调后应零误差"

    decoded_blocks, _ = decoder.decode_stream(rx_blocks)
    assert len(decoded_blocks) == len(tx_blocks)
    assert count_bit_errors(decoded_blocks, tx_blocks) == 0, "无噪声全链路后应零误差"


# ──────────────────────────────────────────────
# Test 4: 低 SNR 下 iBDD 减少误差
# ──────────────────────────────────────────────

def test_ofec_pipeline_low_snr(codec_pair):
    """SNR=15dB 时，iBDD 解码后 bit error 应少于信道直接输出（BER 表显示 15dB 有显著增益）。"""
    cfg, ebch, encoder = codec_pair
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    num_blocks = decoder.window_blocks + 20

    tx_blocks = build_tx_blocks(encoder, num_blocks=num_blocks, seed=3000)
    rng = np.random.default_rng(3001)
    rx_blocks = pass_through_channel(tx_blocks, snr_db=15.0, rng=rng)

    pre_errors = count_bit_errors(rx_blocks, tx_blocks)
    decoded_blocks, _ = decoder.decode_stream(rx_blocks)
    post_errors = count_bit_errors(decoded_blocks, tx_blocks)

    assert pre_errors > 0, "SNR=15dB 下信道应引入 bit error"
    assert post_errors < pre_errors, (
        f"SNR=15dB 时 iBDD 应减少误差：pre={pre_errors}, post={post_errors}"
    )


# ──────────────────────────────────────────────
# Test 5: BER 对比表（不做强断言，仅打印供审阅）
# ──────────────────────────────────────────────

def test_ofec_pipeline_ber_table(codec_pair, capsys):
    """在不同 SNR 下运行端到端流水线，打印 uncoded/coded BER 对比表。"""
    cfg, ebch, encoder = codec_pair
    H = 2
    snr_list = [10.0, 12.0, 13.0, 14.0, 15.0, 17.0]
    num_blocks = 60  # 足够统计

    header = f"{'SNR(dB)':>8}  {'Uncoded BER':>14}  {'OFEC BER':>12}  {'Gain':>8}"
    rows = [header, "-" * len(header)]

    for snr_db in snr_list:
        # 每次用新的 encoder 避免状态串扰
        enc = OFECSingleEncoder(ebch=ebch, config=cfg)
        dec = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)

        tx_blocks = build_tx_blocks(enc, num_blocks=num_blocks, seed=5000)
        rng = np.random.default_rng(5001)
        rx_blocks = pass_through_channel(tx_blocks, snr_db=snr_db, rng=rng)

        total_bits = sum(b.size for b in tx_blocks)
        pre_errors = count_bit_errors(rx_blocks, tx_blocks)
        decoded_blocks, _ = dec.decode_stream(rx_blocks)
        post_errors = count_bit_errors(decoded_blocks, tx_blocks)

        uncoded_ber = pre_errors / total_bits
        coded_ber = post_errors / total_bits
        gain = f"{uncoded_ber / coded_ber:.1f}x" if coded_ber > 0 else "inf"
        rows.append(f"{snr_db:>8.1f}  {uncoded_ber:>14.4e}  {coded_ber:>12.4e}  {gain:>8}")

    with capsys.disabled():
        print("\n\n=== OFEC 端到端 BER 对比表 ===")
        for row in rows:
            print(row)
        print()
