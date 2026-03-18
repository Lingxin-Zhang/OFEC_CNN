#!/usr/bin/env python3
"""
scripts/snr_sweep.py

在不同 SNR 下运行 OFEC 端到端 pipeline，统计 iBDD 残余错误分布。
用于确定 CNN refiner 训练数据的最佳 SNR 区间。

用法：
    python scripts/snr_sweep.py [--snr-min 10] [--snr-max 17] [--snr-step 1] [--num-blocks 100] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ofec.codec.ebch import EBCH256_239
from ofec.codec.config import OFECConfig
from ofec.codec.encoder import OFECSingleEncoder
from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
from ofec.channel.qam import modulate_16qam, awgn_channel, demodulate_16qam_hard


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


def sweep_one_snr(
    snr_db: float,
    num_blocks: int,
    H: int,
    seed: int,
) -> dict:
    """运行一个 SNR 点，返回统计信息字典。"""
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

    # iBDD 解码（纯 iBDD 模式）
    decoded_blocks, cycle_results = decoder.decode_stream(rx_blocks)

    total_bits = sum(b.size for b in tx_blocks)
    pre_errors = sum(int(np.sum(rx ^ tx)) for rx, tx in zip(rx_blocks, tx_blocks))

    # 逐 block 统计
    total_output_blocks = 0
    residual_blocks = 0       # iBDD 后仍有错误的 block
    total_residual_bits = 0   # 残余错误总 bit 数
    failure_and_no_error = 0  # failure_count > 0 但 error_mask == 0
    no_failure_but_error = 0  # failure_count == 0 但 error_mask > 0 (miscorrection)
    residual_bit_counts = []  # 每个有错 block 的残余 bit 数

    for i, (decoded, tx) in enumerate(zip(decoded_blocks, tx_blocks)):
        total_output_blocks += 1
        error_mask = decoded ^ tx
        residual = int(np.sum(error_mask))

        # 找对应的 cycle_result（有 failure_flags 的 steady-state 结果）
        ready_results = [r for r in cycle_results if r.window_ready and r.failure_flags is not None]
        has_failure = False
        if i < len(ready_results):
            failure_count = int(np.sum(ready_results[i].failure_flags))
            has_failure = failure_count > 0

        if residual > 0:
            residual_blocks += 1
            total_residual_bits += residual
            residual_bit_counts.append(residual)
            if not has_failure:
                no_failure_but_error += 1
        else:
            if has_failure:
                failure_and_no_error += 1

    uncoded_ber = pre_errors / total_bits if total_bits > 0 else 0
    post_errors = sum(int(np.sum(d ^ t)) for d, t in zip(decoded_blocks, tx_blocks))
    coded_ber = post_errors / total_bits if total_bits > 0 else 0

    return {
        "snr_db": snr_db,
        "total_blocks": total_output_blocks,
        "uncoded_ber": uncoded_ber,
        "coded_ber": coded_ber,
        "residual_blocks": residual_blocks,
        "residual_ratio": residual_blocks / total_output_blocks if total_output_blocks > 0 else 0,
        "avg_residual_bits": np.mean(residual_bit_counts) if residual_bit_counts else 0,
        "max_residual_bits": max(residual_bit_counts) if residual_bit_counts else 0,
        "failure_no_error": failure_and_no_error,
        "miscorrection": no_failure_but_error,
        "gain": uncoded_ber / coded_ber if coded_ber > 0 else float("inf"),
    }


def main():
    parser = argparse.ArgumentParser(description="SNR sweep for OFEC iBDD residual statistics")
    parser.add_argument("--snr-min", type=float, default=10.0)
    parser.add_argument("--snr-max", type=float, default=17.0)
    parser.add_argument("--snr-step", type=float, default=1.0)
    parser.add_argument("--num-blocks", type=int, default=100,
                        help="Blocks per SNR point (including warm-up)")
    parser.add_argument("--H", type=int, default=2, help="iBDD hard iterations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=str, default=None, help="Output JSON file path")
    args = parser.parse_args()

    snr_list = np.arange(args.snr_min, args.snr_max + 0.01, args.snr_step)
    results = []

    # Print header
    header = (
        f"{'SNR(dB)':>8}  {'Uncoded':>10}  {'Coded':>10}  {'Gain':>6}  "
        f"{'Res.Blk':>8}  {'Res.%':>6}  {'Avg.Err':>8}  {'Max.Err':>8}  "
        f"{'F&!E':>5}  {'!F&E':>5}"
    )
    print("\n=== OFEC iBDD Residual Error Statistics ===")
    print(f"H={args.H}, blocks={args.num_blocks}, seed={args.seed}\n")
    print(header)
    print("-" * len(header))

    for snr_db in snr_list:
        stats = sweep_one_snr(snr_db, args.num_blocks, args.H, args.seed)
        results.append(stats)

        gain_str = f"{stats['gain']:.1f}x" if stats["gain"] < 1e6 else "inf"
        print(
            f"{stats['snr_db']:>8.1f}  "
            f"{stats['uncoded_ber']:>10.2e}  "
            f"{stats['coded_ber']:>10.2e}  "
            f"{gain_str:>6}  "
            f"{stats['residual_blocks']:>8}  "
            f"{stats['residual_ratio']:>5.1%}  "
            f"{stats['avg_residual_bits']:>8.1f}  "
            f"{stats['max_residual_bits']:>8}  "
            f"{stats['failure_no_error']:>5}  "
            f"{stats['miscorrection']:>5}"
        )

    print()
    print("列说明：")
    print("  Res.Blk  = iBDD 后仍有残余错误的 block 数")
    print("  Res.%    = 残余 block 占比")
    print("  Avg.Err  = 有错 block 的平均残余 bit error 数")
    print("  Max.Err  = 单 block 最大残余 bit error 数")
    print("  F&!E     = failure_count>0 但 error_mask==0（failure 但无残余错误）")
    print("  !F&E     = failure_count==0 但 error_mask>0（miscorrection，无 failure 但有错）")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nResults saved to {args.json}")


if __name__ == "__main__":
    main()
