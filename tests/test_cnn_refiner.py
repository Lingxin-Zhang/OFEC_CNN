"""
tests/test_cnn_refiner.py

CNN Refiner 相关测试：模型前向 shape、特征构造、decoder 两种模式、训练样本导出。
使用 pytest 风格，直接运行：pytest tests/test_cnn_refiner.py -v
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig
from ofec.codec.encoder import OFECSingleEncoder
from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
from ofec.models.cnn_refiner import OFECCNNRefinerModel
from ofec.models.refiner import (
    BLOCK_BITS,
    BLOCK_ROWS,
    BLOCK_COLS,
    BlockRefiner,
    CNNRefinerInference,
    build_failure_map,
    build_failure_map_from_all_stages,
    build_input_features,
    collect_refiner_sample,
)
from ofec.models.dataset import RefinerDataset


# ──────────────────────────────────────────────
# 共用工具函数
# ──────────────────────────────────────────────

def build_tx_blocks(
    encoder: OFECSingleEncoder,
    num_blocks: int,
    seed: int = 20260312,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]


def count_bit_errors(blocks_a: list[np.ndarray], blocks_b: list[np.ndarray]) -> int:
    return sum(int(np.sum(a ^ b)) for a, b in zip(blocks_a, blocks_b))


class ZeroMaskRefiner:
    """零掩码 dummy refiner：永远不翻转任何 bit。"""

    def refine(self, features: np.ndarray, ibdd_out_bits: np.ndarray) -> np.ndarray:
        return ibdd_out_bits.copy()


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
    H = 2
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    tmp_decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    num_blocks = tmp_decoder.window_blocks + 4
    return build_tx_blocks(encoder, num_blocks=num_blocks, seed=20260312)


# ──────────────────────────────────────────────
# Test 1: CNN 模型前向传播 shape 正确
# ──────────────────────────────────────────────

def test_cnn_model_forward_shape() -> None:
    """输入 [B, 4, 32, 128] -> 输出 [B, 1, 32, 128]"""
    model = OFECCNNRefinerModel(in_channels=4, hidden_channels=32, num_res_blocks=5)
    model.eval()

    for batch_size in [1, 2, 4]:
        x = torch.randn(batch_size, 4, BLOCK_ROWS, BLOCK_COLS)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (batch_size, 1, BLOCK_ROWS, BLOCK_COLS), (
            f"batch={batch_size}: expected ({batch_size},1,{BLOCK_ROWS},{BLOCK_COLS}), got {y.shape}"
        )


# ──────────────────────────────────────────────
# Test 2: 不启用 CNN 时，decoder 行为与原纯 iBDD 一致
# ──────────────────────────────────────────────

def test_decoder_without_refiner_matches_ibdd(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """refiner=None 时，decode_stream 应与原始 iBDD 完全一致（无错输入 -> 0 bit error）"""
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, _ = decoder.decode_stream(tx_blocks)

    assert len(decoded_blocks) == len(tx_blocks)
    errors = count_bit_errors(decoded_blocks, tx_blocks)
    assert errors == 0, f"纯 iBDD 无错输入应 0 bit error，但得到 {errors}"


# ──────────────────────────────────────────────
# Test 3: 零掩码 dummy refiner -> final_bits == ibdd_out_bits
# ──────────────────────────────────────────────

def test_zero_mask_refiner_identity(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """启用 ZeroMaskRefiner 后，输出应与纯 iBDD 完全一致"""
    H = 2

    # 纯 iBDD baseline
    dec_baseline = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    baseline_blocks, _ = dec_baseline.decode_stream(tx_blocks)

    # ZeroMaskRefiner 模式
    zero_refiner = ZeroMaskRefiner()
    assert isinstance(zero_refiner, BlockRefiner), "ZeroMaskRefiner 应满足 BlockRefiner 协议"

    dec_refiner = OFECSingleWindowedHIHODecoder(
        ebch=ebch, hard_iterations=H, config=cfg, refiner=zero_refiner,
    )
    refiner_blocks, _ = dec_refiner.decode_stream(tx_blocks)

    assert len(refiner_blocks) == len(baseline_blocks)
    errors = count_bit_errors(refiner_blocks, baseline_blocks)
    assert errors == 0, f"ZeroMaskRefiner 应与纯 iBDD 一致，但差异 {errors} bits"


# ──────────────────────────────────────────────
# Test 4: 特征构造函数输出 4 通道，尺寸正确，数值范围合理
# ──────────────────────────────────────────────

def test_build_input_features_shape_and_range() -> None:
    """build_input_features 输出 (4, 32, 128) float32，值域 [0, 1]"""
    rng = np.random.default_rng(42)
    ibdd_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    rx_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    failure_flags = rng.integers(0, 2, size=32, dtype=np.int32)

    fmap = build_failure_map(failure_flags)
    features = build_input_features(ibdd_bits, rx_bits, fmap)

    assert features.shape == (4, BLOCK_ROWS, BLOCK_COLS)
    assert features.dtype == np.float32
    assert features.min() >= 0.0
    assert features.max() <= 1.0

    # ch0 = ibdd, ch1 = rx: 应为 0/1
    assert set(np.unique(features[0])).issubset({0.0, 1.0})
    assert set(np.unique(features[1])).issubset({0.0, 1.0})
    # ch2 = XOR：也是 0/1
    assert set(np.unique(features[2])).issubset({0.0, 1.0})
    # ch3 = failure_map：值域 {0, 1}
    assert set(np.unique(features[3])).issubset({0.0, 1.0})

    # 验证通道语义
    np.testing.assert_array_equal(features[0], ibdd_bits.reshape(BLOCK_ROWS, BLOCK_COLS))
    np.testing.assert_array_equal(features[1], rx_bits.reshape(BLOCK_ROWS, BLOCK_COLS))
    np.testing.assert_array_equal(features[2], (ibdd_bits ^ rx_bits).reshape(BLOCK_ROWS, BLOCK_COLS))
    np.testing.assert_array_equal(features[3], fmap)


# ──────────────────────────────────────────────
# Test 5: failure_map 构造正确
# ──────────────────────────────────────────────

def test_failure_map_construction() -> None:
    """failure_map 应将 failure codeword 对应的整行标记为 1"""
    # 全零 failure -> 全零 map
    flags_zero = np.zeros(32, dtype=np.int32)
    fmap_zero = build_failure_map(flags_zero)
    assert fmap_zero.shape == (BLOCK_ROWS, BLOCK_COLS)
    assert int(np.sum(fmap_zero)) == 0

    # 仅 codeword p=0 failure（R=0, r=0）
    flags_one = np.zeros(32, dtype=np.int32)
    flags_one[0] = 1
    fmap_one = build_failure_map(flags_one)
    assert int(np.sum(fmap_one[0, :])) == BLOCK_COLS  # 行 0 全 1
    assert int(np.sum(fmap_one[1:, :])) == 0  # 其余行全 0

    # codeword p=23 failure（R=1, r=7）
    flags_23 = np.zeros(32, dtype=np.int32)
    flags_23[23] = 1
    fmap_23 = build_failure_map(flags_23)
    assert int(np.sum(fmap_23[23, :])) == BLOCK_COLS
    assert int(np.sum(fmap_23)) == BLOCK_COLS

    # 全 failure
    flags_all = np.ones(32, dtype=np.int32)
    fmap_all = build_failure_map(flags_all)
    assert int(np.sum(fmap_all)) == BLOCK_ROWS * BLOCK_COLS


# ──────────────────────────────────────────────
# Test 6: 给定 tx_truth_bits，label error_mask 形状正确
# ──────────────────────────────────────────────

def test_label_error_mask_shape() -> None:
    """collect_refiner_sample 提供 tx_truth_bits 时应产生正确的 error_mask"""
    rng = np.random.default_rng(123)
    ibdd_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    rx_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    tx_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    failure_flags = np.zeros(32, dtype=np.int32)

    sample = collect_refiner_sample(ibdd_bits, rx_bits, failure_flags, tx_truth_bits=tx_bits)

    assert sample.error_mask is not None
    assert sample.error_mask.shape == (BLOCK_BITS,)
    assert sample.error_mask.dtype == np.int32
    np.testing.assert_array_equal(sample.error_mask, ibdd_bits ^ tx_bits)


def test_label_error_mask_none_without_tx() -> None:
    """不提供 tx_truth_bits 时，error_mask 应为 None"""
    rng = np.random.default_rng(456)
    ibdd_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    rx_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    failure_flags = np.zeros(32, dtype=np.int32)

    sample = collect_refiner_sample(ibdd_bits, rx_bits, failure_flags)
    assert sample.error_mask is None


# ──────────────────────────────────────────────
# Test 7: CNN 推理器端到端 shape
# ──────────────────────────────────────────────

def test_cnn_refiner_inference_shape() -> None:
    """CNNRefinerInference.refine() 应返回 (4096,) int32"""
    model = OFECCNNRefinerModel()
    inference = CNNRefinerInference(model, threshold=0.5, device="cpu")

    rng = np.random.default_rng(789)
    ibdd_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    rx_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    fmap = build_failure_map(np.zeros(32, dtype=np.int32))
    features = build_input_features(ibdd_bits, rx_bits, fmap)

    result = inference.refine(features, ibdd_bits)
    assert result.shape == (BLOCK_BITS,)
    assert result.dtype == np.int32
    assert set(np.unique(result)).issubset({0, 1})


# ──────────────────────────────────────────────
# Test 8: DecodeCycleResult 包含训练样本中间量
# ──────────────────────────────────────────────

def test_decode_cycle_result_has_intermediates(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """window_ready=True 的 steady-state 结果应包含 ibdd_out_bits、rx_hard_bits、failure_flags"""
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    _, cycle_results = decoder.decode_stream(tx_blocks)

    # 取有 failure_flags 的结果（steady-state，非 flush）
    steady = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
    assert len(steady) > 0

    for r in steady:
        assert r.output_block is not None
        assert r.output_block.shape == (BLOCK_BITS,)
        assert r.ibdd_out_bits is not None
        assert r.ibdd_out_bits.shape == (BLOCK_BITS,)
        assert r.rx_hard_bits is not None
        assert r.rx_hard_bits.shape == (BLOCK_BITS,)
        assert r.failure_flags.shape == (32,)


# ──────────────────────────────────────────────
# Test 9: collect_train_sample 静态方法
# ──────────────────────────────────────────────

def test_collect_train_sample(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """collect_train_sample 应返回包含所有中间量的 dict"""
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    decoded_blocks, cycle_results = decoder.decode_stream(tx_blocks)

    steady = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
    assert len(steady) > 0

    result = steady[0]
    sample = decoder.collect_train_sample(result, tx_truth_bits=tx_blocks[0])

    assert "ibdd_out_bits" in sample
    assert "rx_hard_bits" in sample
    assert "xor_diff" in sample
    assert "failure_flags" in sample
    assert "error_mask" in sample

    assert sample["ibdd_out_bits"].shape == (BLOCK_BITS,)
    assert sample["rx_hard_bits"].shape == (BLOCK_BITS,)
    assert sample["xor_diff"].shape == (BLOCK_BITS,)
    assert sample["failure_flags"].shape == (32,)
    assert sample["error_mask"].shape == (BLOCK_BITS,)


def test_collect_train_sample_no_truth(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """不提供 tx_truth_bits 时，sample 不含 error_mask"""
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    _, cycle_results = decoder.decode_stream(tx_blocks)

    steady = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
    assert len(steady) > 0

    sample = decoder.collect_train_sample(steady[0])
    assert "error_mask" not in sample


# ──────────────────────────────────────────────
# Test 10: CNN 模型参数量合理
# ──────────────────────────────────────────────

def test_cnn_model_param_count() -> None:
    """默认配置下参数量不超过 100K（轻量设计）"""
    model = OFECCNNRefinerModel()
    total = sum(p.numel() for p in model.parameters())
    assert total < 100_000, f"参数量 {total} 超过 100K 限制"
    assert total > 1_000, f"参数量 {total} 过少"


# ──────────────────────────────────────────────
# Test 11: RefinerSample xor_diff 与手动计算一致
# ──────────────────────────────────────────────

def test_refiner_sample_xor_diff_consistency() -> None:
    """RefinerSample.xor_diff 应等于 ibdd_out_bits XOR rx_hard_bits"""
    rng = np.random.default_rng(999)
    ibdd_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    rx_bits = rng.integers(0, 2, size=BLOCK_BITS, dtype=np.int32)
    failure_flags = np.zeros(32, dtype=np.int32)

    sample = collect_refiner_sample(ibdd_bits, rx_bits, failure_flags)
    np.testing.assert_array_equal(sample.xor_diff, ibdd_bits ^ rx_bits)


# ──────────────────────────────────────────────
# Test 12: flush 阶段输出数量正确（回归测试）
# ──────────────────────────────────────────────

def test_flush_output_count_with_refiner(cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """使用 ZeroMaskRefiner 时 flush 输出数量仍 == 输入数量"""
    H = 2
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    decoder = OFECSingleWindowedHIHODecoder(
        ebch=ebch, hard_iterations=H, config=cfg, refiner=ZeroMaskRefiner(),
    )

    num_blocks = decoder.window_blocks + 3
    tx = build_tx_blocks(encoder, num_blocks=num_blocks, seed=777)
    decoded, _ = decoder.decode_stream(tx)

    assert len(decoded) == len(tx), f"期望 {len(tx)} 个 block，实际 {len(decoded)} 个"


# ──────────────────────────────────────────────
# Test 13: 真实 CNN refiner 接入 decoder 不崩溃
# ──────────────────────────────────────────────

def test_real_cnn_refiner_in_decoder(cfg: OFECConfig, ebch: EBCH256_239) -> None:
    """OFECCNNRefinerModel + CNNRefinerInference 接入 decoder 后输出 shape 正确"""
    model = OFECCNNRefinerModel()
    refiner = CNNRefinerInference(model, threshold=0.5, device="cpu")

    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    decoder = OFECSingleWindowedHIHODecoder(
        ebch=ebch, hard_iterations=2, config=cfg, refiner=refiner,
    )

    num_blocks = decoder.window_blocks + 2
    tx = build_tx_blocks(encoder, num_blocks=num_blocks, seed=333)
    decoded, cycle_results = decoder.decode_stream(tx)

    assert len(decoded) == len(tx)
    for blk in decoded:
        assert blk.shape == (BLOCK_BITS,)
        assert blk.dtype == np.int32
        assert set(np.unique(blk)).issubset({0, 1})


# ──────────────────────────────────────────────
# Test 14: all_stage_failure_flags 在 steady-state 结果中非空
# ──────────────────────────────────────────────

def test_all_stage_failure_flags_present(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """steady-state 结果应包含 all_stage_failure_flags，长度 == H"""
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    _, cycle_results = decoder.decode_stream(tx_blocks)

    steady = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
    assert len(steady) > 0

    for r in steady:
        assert r.all_stage_failure_flags is not None
        assert len(r.all_stage_failure_flags) == H
        for stage_flags in r.all_stage_failure_flags:
            assert stage_flags.shape == (32,)
            assert stage_flags.dtype == np.int32


# ──────────────────────────────────────────────
# Test 15: build_failure_map_from_all_stages 各聚合模式
# ──────────────────────────────────────────────

def test_failure_map_from_all_stages_modes() -> None:
    """build_failure_map_from_all_stages 各模式输出 shape 和值域正确"""
    rng = np.random.default_rng(1234)
    all_flags = [
        rng.integers(0, 2, size=32, dtype=np.int32)
        for _ in range(3)
    ]

    for mode in ["last", "any", "sum"]:
        fmap = build_failure_map_from_all_stages(all_flags, mode=mode)
        assert fmap.shape == (BLOCK_ROWS, BLOCK_COLS), f"mode={mode}: shape {fmap.shape}"
        assert fmap.dtype == np.float32, f"mode={mode}: dtype {fmap.dtype}"
        assert fmap.min() >= 0.0, f"mode={mode}: min {fmap.min()}"
        assert fmap.max() <= 1.0, f"mode={mode}: max {fmap.max()}"

    # "last" 应与 build_failure_map(all_flags[-1]) 一致
    fmap_last = build_failure_map_from_all_stages(all_flags, mode="last")
    fmap_single = build_failure_map(all_flags[-1]).astype(np.float32)
    np.testing.assert_array_equal(fmap_last, fmap_single)

    # "any" OR 聚合：如果任何 stage 有 failure，标 1
    fmap_any = build_failure_map_from_all_stages(all_flags, mode="any")
    merged = np.zeros(32, dtype=np.int32)
    for f in all_flags:
        merged |= f
    fmap_any_expected = build_failure_map(merged).astype(np.float32)
    np.testing.assert_array_equal(fmap_any, fmap_any_expected)

    # 空列表 -> 全零
    fmap_empty = build_failure_map_from_all_stages([], mode="any")
    assert fmap_empty.shape == (BLOCK_ROWS, BLOCK_COLS)
    assert float(np.sum(fmap_empty)) == 0.0


# ──────────────────────────────────────────────
# Test 16: RefinerDataset 从 dummy .npz 加载正确
# ──────────────────────────────────────────────

def test_refiner_dataset_from_npz(tmp_path: Path) -> None:
    """RefinerDataset 从 .npz 文件加载后 shape 正确"""
    rng = np.random.default_rng(555)
    n_samples = 10
    features = rng.random((n_samples, 4, BLOCK_ROWS, BLOCK_COLS)).astype(np.float32)
    labels = rng.integers(0, 2, size=(n_samples, 1, BLOCK_ROWS, BLOCK_COLS)).astype(np.float32)
    is_miscorrection = rng.integers(0, 2, size=n_samples).astype(bool)

    npz_path = tmp_path / "test_data.npz"
    np.savez_compressed(npz_path, features=features, labels=labels,
                        is_miscorrection=is_miscorrection)

    dataset = RefinerDataset([npz_path])
    assert len(dataset) == n_samples

    feat, label = dataset[0]
    assert feat.shape == (4, BLOCK_ROWS, BLOCK_COLS)
    assert label.shape == (1, BLOCK_ROWS, BLOCK_COLS)
    assert feat.dtype == torch.float32
    assert label.dtype == torch.float32


def test_refiner_dataset_pos_weight(tmp_path: Path) -> None:
    """pos_weight 应为 neg/pos 比例"""
    n_samples = 5
    features = np.zeros((n_samples, 4, BLOCK_ROWS, BLOCK_COLS), dtype=np.float32)
    # 每个样本的 label 全 0 除了第一个像素
    labels = np.zeros((n_samples, 1, BLOCK_ROWS, BLOCK_COLS), dtype=np.float32)
    labels[:, 0, 0, 0] = 1.0  # 每样本 1 个正像素

    npz_path = tmp_path / "pw_data.npz"
    np.savez_compressed(npz_path, features=features, labels=labels,
                        is_miscorrection=np.zeros(n_samples, dtype=bool))

    dataset = RefinerDataset([npz_path])
    pw = dataset.pos_weight
    # 总像素 = 5 * 1 * 32 * 128 = 20480, pos = 5, neg = 20475
    expected = (5 * BLOCK_ROWS * BLOCK_COLS - 5) / 5
    assert abs(pw - expected) < 1.0


def test_refiner_dataset_multi_npz(tmp_path: Path) -> None:
    """多个 .npz 文件拼接后总样本数正确"""
    rng = np.random.default_rng(666)
    for i, n in enumerate([5, 8]):
        features = rng.random((n, 4, BLOCK_ROWS, BLOCK_COLS)).astype(np.float32)
        labels = rng.integers(0, 2, size=(n, 1, BLOCK_ROWS, BLOCK_COLS)).astype(np.float32)
        npz_path = tmp_path / f"data_{i}.npz"
        np.savez_compressed(npz_path, features=features, labels=labels,
                            is_miscorrection=np.zeros(n, dtype=bool))

    paths = sorted(tmp_path.glob("*.npz"))
    dataset = RefinerDataset(paths)
    assert len(dataset) == 13


# ──────────────────────────────────────────────
# Test 17: collect_train_sample 包含 all_stage_failure_flags
# ──────────────────────────────────────────────

def test_collect_train_sample_has_all_stage_flags(
    tx_blocks: list[np.ndarray], cfg: OFECConfig, ebch: EBCH256_239,
) -> None:
    """collect_train_sample 返回的 dict 应包含 all_stage_failure_flags"""
    H = 2
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)
    _, cycle_results = decoder.decode_stream(tx_blocks)

    steady = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
    assert len(steady) > 0

    sample = decoder.collect_train_sample(steady[0], tx_truth_bits=tx_blocks[0])
    assert "all_stage_failure_flags" in sample
    assert len(sample["all_stage_failure_flags"]) == H
    for flags in sample["all_stage_failure_flags"]:
        assert flags.shape == (32,)

