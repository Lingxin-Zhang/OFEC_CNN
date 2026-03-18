"""
tests/test_e2e_sanity.py

端到端通路快速验证测试。

运行方式：pytest tests/test_e2e_sanity.py -v -s

打印以下关键指标，一目了然判断全通路是否正确：
  1. 参数一致性：N=128, B=16, block=4096 bit, component=256 bit
  2. 无错通路：编码 → 无噪声信道 → 解码，BER 应为 0
  3. 有噪通路（SNR=15dB）：编码 → AWGN → 解码，编码增益 > 1
  4. CNN Refiner 接入：随机初始化 CNN 接入 decoder，不崩溃，输出合法
  5. 训练样本导出：collect_train_sample 返回完整中间量
"""
from __future__ import annotations

import numpy as np
import pytest

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig
from ofec.codec.encoder import OFECSingleEncoder
from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
from ofec.channel.qam import modulate_16qam, awgn_channel, demodulate_16qam_hard
from ofec.models.cnn_refiner import OFECCNNRefinerModel
from ofec.models.refiner import (
    BLOCK_BITS,
    BLOCK_ROWS,
    BLOCK_COLS,
    CNNRefinerInference,
    build_input_features,
    build_failure_map,
)


# ──────────────────────────────────────────────
# 共用 fixtures
# ──────────────────────────────────────────────

H = 2
SEED = 20260313
NUM_BLOCKS = 25


@pytest.fixture(scope="module")
def ebch() -> EBCH256_239:
    return EBCH256_239(t=2)


@pytest.fixture(scope="module")
def cfg() -> OFECConfig:
    return OFECConfig()


@pytest.fixture(scope="module")
def encoder(ebch: EBCH256_239, cfg: OFECConfig) -> OFECSingleEncoder:
    return OFECSingleEncoder(ebch=ebch, config=cfg)


@pytest.fixture(scope="module")
def tx_blocks(encoder: OFECSingleEncoder) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    return [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(NUM_BLOCKS)
    ]


def _count_errors(a: list[np.ndarray], b: list[np.ndarray]) -> int:
    return sum(int(np.sum(x ^ y)) for x, y in zip(a, b))


def _blocks_to_bits(blocks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(blocks)


def _bits_to_blocks(bits: np.ndarray, block_size: int) -> list[np.ndarray]:
    return [bits[i * block_size:(i + 1) * block_size].copy()
            for i in range(len(bits) // block_size)]


# ──────────────────────────────────────────────
# Test 1: 参数一致性
# ──────────────────────────────────────────────

def test_e2e_param_consistency(cfg: OFECConfig, ebch: EBCH256_239, encoder: OFECSingleEncoder) -> None:
    """检查各模块关键参数一致"""
    print("\n" + "=" * 60)
    print("  端到端通路快速验证")
    print("=" * 60)

    print(f"\n[检查 1] 参数一致性")
    print(f"  N = {cfg.N} (expected 128)")
    print(f"  B = {cfg.B} (expected 16)")
    print(f"  N_component = {cfg.N_component} (expected 256)")
    print(f"  K_component = {cfg.K_component} (expected 239)")
    print(f"  output_block = {2 * cfg.B * cfg.N} bit (expected 4096)")
    print(f"  input_block = {encoder.input_block_bits} bit (expected 3552)")
    print(f"  BLOCK_ROWS = {BLOCK_ROWS}, BLOCK_COLS = {BLOCK_COLS}")

    assert cfg.N == 128
    assert cfg.B == 16
    assert cfg.N_component == 256
    assert cfg.K_component == 239
    assert 2 * cfg.B * cfg.N == BLOCK_BITS == 4096
    assert encoder.input_block_bits == 32 * 111  # 3552
    assert BLOCK_ROWS == 32 and BLOCK_COLS == 128

    print("  -> PASS")


# ──────────────────────────────────────────────
# Test 2: 无错通路
# ──────────────────────────────────────────────

def test_e2e_noiseless(
    tx_blocks: list[np.ndarray], ebch: EBCH256_239, cfg: OFECConfig,
) -> None:
    """编码 → 无噪声 16QAM → 解码 → BER 应为 0"""
    print(f"\n[检查 2] 无错通路（{NUM_BLOCKS} blocks）")

    # 16QAM 调制 → 无噪声 → 解调
    tx_bits = _blocks_to_bits(tx_blocks)
    symbols = modulate_16qam(tx_bits)
    rx_bits = demodulate_16qam_hard(symbols)  # 无噪声直接解调
    rx_blocks = _bits_to_blocks(rx_bits, tx_blocks[0].size)

    channel_errors = _count_errors(tx_blocks, rx_blocks)
    print(f"  信道误码: {channel_errors} bit")

    # iBDD 解码
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, _ = decoder.decode_stream(rx_blocks)

    assert len(decoded_blocks) == len(tx_blocks), \
        f"输出数 {len(decoded_blocks)} != 输入数 {len(tx_blocks)}"

    total_errors = _count_errors(decoded_blocks, tx_blocks)
    total_bits = sum(b.size for b in tx_blocks)
    print(f"  解码后误码: {total_errors} / {total_bits} bit")
    print(f"  BER = {total_errors / total_bits:.2e}")

    assert channel_errors == 0, f"无噪声信道应 0 误码，实际 {channel_errors}"
    assert total_errors == 0, f"无错通路应 0 误码，实际 {total_errors}"

    print("  -> PASS")


# ──────────────────────────────────────────────
# Test 3: 有噪通路 + 编码增益
# ──────────────────────────────────────────────

def test_e2e_awgn_coding_gain(
    tx_blocks: list[np.ndarray], ebch: EBCH256_239, cfg: OFECConfig,
) -> None:
    """编码 → AWGN(15dB) → 解码，编码增益 > 1"""
    snr_db = 15.0
    print(f"\n[检查 3] 有噪通路 SNR = {snr_db} dB（{NUM_BLOCKS} blocks）")

    rng = np.random.default_rng(SEED + 1)
    tx_bits = _blocks_to_bits(tx_blocks)
    symbols = modulate_16qam(tx_bits)
    rx_symbols = awgn_channel(symbols, snr_db=snr_db, rng=rng)
    rx_bits = demodulate_16qam_hard(rx_symbols)
    rx_blocks = _bits_to_blocks(rx_bits, tx_blocks[0].size)

    uncoded_errors = _count_errors(tx_blocks, rx_blocks)
    total_bits = sum(b.size for b in tx_blocks)
    uncoded_ber = uncoded_errors / total_bits

    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, _ = decoder.decode_stream(rx_blocks)

    coded_errors = _count_errors(decoded_blocks, tx_blocks)
    coded_ber = coded_errors / total_bits

    gain = uncoded_ber / coded_ber if coded_ber > 0 else float("inf")

    print(f"  总比特数: {total_bits}")
    print(f"  信道误码: {uncoded_errors} (BER = {uncoded_ber:.4e})")
    print(f"  解码误码: {coded_errors} (BER = {coded_ber:.4e})")
    print(f"  编码增益: {gain:.1f}x")

    assert uncoded_errors > 0, "15dB 下应有信道误码"
    assert coded_errors < uncoded_errors, \
        f"iBDD 应减少误码：{coded_errors} >= {uncoded_errors}"
    assert gain > 1.0, f"编码增益应 > 1，实际 {gain:.1f}x"

    print("  -> PASS")


# ──────────────────────────────────────────────
# Test 4: CNN Refiner 接入不崩溃
# ──────────────────────────────────────────────

def test_e2e_cnn_refiner_integration(
    ebch: EBCH256_239, cfg: OFECConfig, encoder: OFECSingleEncoder,
) -> None:
    """CNN Refiner 接入 decoder 后输出合法"""
    print(f"\n[检查 4] CNN Refiner 接入验证")

    model = OFECCNNRefinerModel()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {total_params}")

    refiner = CNNRefinerInference(model, threshold=0.5, device="cpu")
    decoder = OFECSingleWindowedHIHODecoder(
        ebch=ebch, hard_iterations=H, config=cfg, refiner=refiner,
    )

    num_blocks = decoder.window_blocks + 2
    rng = np.random.default_rng(SEED + 2)
    tx = [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]

    decoded, cycle_results = decoder.decode_stream(tx)
    print(f"  输入 blocks: {num_blocks}")
    print(f"  输出 blocks: {len(decoded)}")

    assert len(decoded) == num_blocks, \
        f"输出数 {len(decoded)} != 输入数 {num_blocks}"

    for i, blk in enumerate(decoded):
        assert blk.shape == (BLOCK_BITS,), f"block {i} shape {blk.shape}"
        assert blk.dtype == np.int32
        vals = set(np.unique(blk))
        assert vals.issubset({0, 1}), f"block {i} 非二进制值: {vals}"

    print(f"  所有输出 shape 正确，值域 {{0, 1}}")
    print("  -> PASS")


# ──────────────────────────────────────────────
# Test 5: 训练样本导出完整
# ──────────────────────────────────────────────

def test_e2e_train_sample_export(
    tx_blocks: list[np.ndarray], ebch: EBCH256_239, cfg: OFECConfig,
) -> None:
    """collect_train_sample 导出训练样本包含所有必要字段"""
    print(f"\n[检查 5] 训练样本导出验证")

    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, cycle_results = decoder.decode_stream(tx_blocks)

    # 找 steady-state 结果（有 failure_flags 的）
    steady = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
    print(f"  steady-state results: {len(steady)}")
    assert len(steady) > 0

    result = steady[0]
    sample = decoder.collect_train_sample(result, tx_truth_bits=tx_blocks[0])

    required_fields = ["ibdd_out_bits", "rx_hard_bits", "xor_diff",
                       "failure_flags", "error_mask", "all_stage_failure_flags"]
    for field in required_fields:
        assert field in sample, f"缺少字段: {field}"

    print(f"  ibdd_out_bits shape: {sample['ibdd_out_bits'].shape}")
    print(f"  rx_hard_bits shape:  {sample['rx_hard_bits'].shape}")
    print(f"  failure_flags shape: {sample['failure_flags'].shape}")
    print(f"  error_mask shape:    {sample['error_mask'].shape}")
    print(f"  all_stage_failure_flags: {len(sample['all_stage_failure_flags'])} stages")

    assert sample["ibdd_out_bits"].shape == (BLOCK_BITS,)
    assert sample["rx_hard_bits"].shape == (BLOCK_BITS,)
    assert sample["failure_flags"].shape == (32,)
    assert sample["error_mask"].shape == (BLOCK_BITS,)
    assert len(sample["all_stage_failure_flags"]) == H

    # 构造特征验证
    fmap = build_failure_map(sample["failure_flags"])
    features = build_input_features(
        sample["ibdd_out_bits"], sample["rx_hard_bits"], fmap
    )
    assert features.shape == (4, BLOCK_ROWS, BLOCK_COLS)
    print(f"  build_input_features shape: {features.shape}")

    print("  -> PASS")
    print("\n" + "=" * 60)
    print("  全部端到端检查通过")
    print("=" * 60 + "\n")
