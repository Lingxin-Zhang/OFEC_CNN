#!/usr/bin/env python3
"""
scripts/generate_dataset.py

离线生成 CNN refiner 训练数据集。

流程：encoder -> 16QAM+AWGN -> iBDD decoder(refiner=None) -> 收集样本 -> 存 .npz

关键对齐保证：
  decode_stream 返回的 decoded_blocks[i] 与 tx_blocks[i] 一一对应。
  脚本中使用 output_idx 计数器精确追踪对齐关系。

用法：
    python scripts/generate_dataset.py --snr 13,14,15,16 --num-blocks 200 --out-dir data/
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig
from ofec.codec.encoder import OFECSingleEncoder
from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
from ofec.channel.qam import modulate_16qam, awgn_channel, demodulate_16qam_hard
from ofec.models.refiner import (
    BLOCK_ROWS,
    BLOCK_COLS,
    build_failure_map,
    build_failure_map_from_all_stages,
    build_input_features,
)


def blocks_to_bits(blocks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(blocks)


def bits_to_blocks(bits: np.ndarray, block_size: int) -> list[np.ndarray]:
    return [bits[i * block_size:(i + 1) * block_size].copy() for i in range(len(bits) // block_size)]


def pass_through_channel(tx_blocks: list[np.ndarray], snr_db: float, rng: np.random.Generator) -> list[np.ndarray]:
    tx_bits = blocks_to_bits(tx_blocks)
    symbols = modulate_16qam(tx_bits)
    rx_symbols = awgn_channel(symbols, snr_db=snr_db, rng=rng)
    rx_bits = demodulate_16qam_hard(rx_symbols)
    return bits_to_blocks(rx_bits, tx_blocks[0].size)


def generate_for_snr(
    snr_db: float,
    num_blocks: int,
    H: int,
    seed: int,
    neg_keep_ratio: float = 0.1,
    failure_map_mode: str = "any",
) -> dict[str, np.ndarray]:
    """为一个 SNR 点生成训练样本。

    返回 dict:
      "features": (N, 4, 32, 128) float32
      "labels":   (N, 1, 32, 128) float32
      "is_miscorrection": (N,) bool — failure_count==0 但有残余错误
    """
    cfg = OFECConfig()
    ebch = EBCH256_239(t=2)
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=H, config=cfg)

    rng = np.random.default_rng(seed)

    # 生成 tx_blocks
    tx_blocks = [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]

    # 过信道
    rx_blocks = pass_through_channel(tx_blocks, snr_db=snr_db, rng=rng)

    # iBDD 解码（纯 iBDD 模式，不启用 refiner）
    decoded_blocks, cycle_results = decoder.decode_stream(rx_blocks)

    # 收集样本
    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    miscorrection_list: list[bool] = []

    # 逐 block 对齐收集
    # decoded_blocks[i] 对应 tx_blocks[i]
    # cycle_results 中 window_ready=True 的条目按顺序对应 decoded_blocks
    output_idx = 0
    for result in cycle_results:
        if not result.window_ready or result.ibdd_out_bits is None:
            continue
        if output_idx >= len(tx_blocks):
            break

        ibdd_out = result.ibdd_out_bits
        rx_hard = result.rx_hard_bits
        tx_truth = tx_blocks[output_idx]
        output_idx += 1

        if rx_hard is None:
            continue

        # 构造 error_mask (label)
        error_mask = (ibdd_out ^ tx_truth).astype(np.int32)
        residual_count = int(np.sum(error_mask))

        # 筛选逻辑
        if residual_count == 0:
            # 负样本：按比例随机保留
            if rng.random() > neg_keep_ratio:
                continue

        # 构造 failure_map
        if result.all_stage_failure_flags is not None:
            fmap = build_failure_map_from_all_stages(
                result.all_stage_failure_flags, mode=failure_map_mode
            )
        elif result.failure_flags is not None:
            fmap = build_failure_map(result.failure_flags).astype(np.float32)
        else:
            fmap = np.zeros((BLOCK_ROWS, BLOCK_COLS), dtype=np.float32)

        # 构造 4 通道特征
        features = build_input_features(ibdd_out, rx_hard, fmap)  # (4, 32, 128)
        label = error_mask.reshape(1, BLOCK_ROWS, BLOCK_COLS).astype(np.float32)  # (1, 32, 128)

        features_list.append(features)
        labels_list.append(label)

        # 标注 miscorrection
        failure_count = int(np.sum(result.failure_flags)) if result.failure_flags is not None else 0
        miscorrection_list.append(residual_count > 0 and failure_count == 0)

    if not features_list:
        return {
            "features": np.zeros((0, 4, BLOCK_ROWS, BLOCK_COLS), dtype=np.float32),
            "labels": np.zeros((0, 1, BLOCK_ROWS, BLOCK_COLS), dtype=np.float32),
            "is_miscorrection": np.zeros(0, dtype=bool),
        }

    return {
        "features": np.stack(features_list, axis=0),
        "labels": np.stack(labels_list, axis=0),
        "is_miscorrection": np.array(miscorrection_list, dtype=bool),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate CNN refiner training dataset")
    parser.add_argument("--snr", type=str, required=True,
                        help="Comma-separated SNR list, e.g. '13,14,15,16'")
    parser.add_argument("--num-blocks", type=int, default=200,
                        help="Blocks per SNR point (including warm-up)")
    parser.add_argument("--H", type=int, default=2, help="iBDD hard iterations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neg-keep-ratio", type=float, default=0.1,
                        help="Ratio of negative samples (error_mask==0) to keep")
    parser.add_argument("--failure-map-mode", type=str, default="any",
                        choices=["last", "any", "sum"],
                        help="Failure map aggregation mode across stages")
    parser.add_argument("--out-dir", type=str, default="data/",
                        help="Output directory for .npz files")
    args = parser.parse_args()

    snr_list = [float(s.strip()) for s in args.snr.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_pos = 0
    total_neg = 0
    total_misc = 0

    for snr_db in snr_list:
        print(f"\n--- Generating for SNR = {snr_db} dB ---")
        data = generate_for_snr(
            snr_db=snr_db,
            num_blocks=args.num_blocks,
            H=args.H,
            seed=args.seed,
            neg_keep_ratio=args.neg_keep_ratio,
            failure_map_mode=args.failure_map_mode,
        )

        n_samples = data["features"].shape[0]
        n_pos = int(np.sum(data["labels"].reshape(n_samples, -1).sum(axis=1) > 0))
        n_neg = n_samples - n_pos
        n_misc = int(np.sum(data["is_miscorrection"]))

        total_pos += n_pos
        total_neg += n_neg
        total_misc += n_misc

        out_path = out_dir / f"refiner_snr{snr_db:.0f}.npz"
        np.savez_compressed(
            out_path,
            features=data["features"],
            labels=data["labels"],
            is_miscorrection=data["is_miscorrection"],
            snr_db=np.array([snr_db]),
        )
        print(f"  Saved {n_samples} samples ({n_pos} pos, {n_neg} neg, {n_misc} miscorr) -> {out_path}")

    print(f"\n=== Total: {total_pos} pos, {total_neg} neg, {total_misc} miscorrection ===")
    if total_pos > 0:
        print(f"  Positive weight suggestion: pos_weight = {(total_pos + total_neg) / total_pos:.1f}")


if __name__ == "__main__":
    main()
