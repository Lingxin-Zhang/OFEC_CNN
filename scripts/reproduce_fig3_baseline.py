#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np


class NullProgress:
    """在关闭进度条时提供与 tqdm 兼容的空对象。"""

    def update(self, value: int) -> None:
        return None

    def close(self) -> None:
        return None


_TQDM_WARNING_EMITTED = False


def ensure_project_root_on_sys_path(script_path: str | Path) -> None:
    """直接按脚本路径运行时，把项目根目录加入 sys.path，保证可以导入 ofec 包。"""
    script_file = Path(script_path).resolve()
    repo_root = script_file.parent.parent
    if (repo_root / "ofec").exists():
        repo_root_str = str(repo_root)
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)


ensure_project_root_on_sys_path(__file__)


def build_plot_ticks() -> tuple[list[float], list[float]]:
    """返回论文对照图使用的固定横纵轴刻度，便于不同批次结果直接比较。"""
    xticks = [round(13.5 + 0.1 * i, 1) for i in range(16)]
    yticks = [10.0 ** (-i) for i in range(1, 7)]
    return xticks, yticks


def expand_snr_spec(
    snr_list_text: str,
    snr_min: float | None,
    snr_max: float | None,
    snr_step: float,
) -> list[float]:
    """优先解析显式SNR列表；若未提供，则按起止和步长生成均匀SNR采样。"""
    if snr_list_text.strip():
        return [float(item.strip()) for item in snr_list_text.split(",") if item.strip()]

    if snr_min is None or snr_max is None:
        raise ValueError("snr_min and snr_max must be provided when snr_list is empty")
    if snr_step <= 0:
        raise ValueError(f"snr_step must be > 0, got {snr_step}")

    count = int(round((snr_max - snr_min) / snr_step)) + 1
    return [round(snr_min + i * snr_step, 10) for i in range(count)]


def blocks_to_bits(blocks: list[np.ndarray]) -> np.ndarray:
    """把多个 OFEC 输出块按顺序拼成一条比特流，便于统一过调制和信道。"""
    return np.concatenate(blocks)


def bits_to_blocks(bits: np.ndarray, block_size: int) -> list[np.ndarray]:
    """把连续比特流按固定块长切回 OFEC 块，供解码器逐块处理。"""
    return [bits[i:i + block_size].copy() for i in range(0, len(bits), block_size)]


def build_tx_blocks(
    encoder,
    num_blocks: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """连续生成若干个编码块，保留 OFEC 编码器的内部状态演化。"""
    return [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]


def create_codec_context(h: int) -> tuple[object, object, object, object]:
    """为单个 SNR 点创建一次完整编解码上下文，并在该点内持续复用状态。"""
    from ofec.codec.config import OFECConfig
    from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
    from ofec.codec.ebch import EBCH256_239
    from ofec.codec.encoder import OFECSingleEncoder

    cfg = OFECConfig()
    ebch = EBCH256_239(t=2)
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg)
    decoder = OFECSingleWindowedHIHODecoder(ebch=ebch, hard_iterations=h, config=cfg)
    return cfg, ebch, encoder, decoder


def required_window_blocks(h: int) -> int:
    """根据当前 H 计算最小有效窗口块数，保证单批解码结果可直接参与 BER 统计。"""
    return 10 * h + 1


def pass_through_channel(
    tx_blocks: list[np.ndarray],
    snr_db: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """对 OFEC 块执行 16QAM 调制、AWGN 加噪和硬判决解调，返回接收块。"""
    from ofec.channel.qam import awgn_channel, demodulate_16qam_hard, modulate_16qam

    tx_bits = blocks_to_bits(tx_blocks)
    symbols = modulate_16qam(tx_bits)
    rx_symbols = awgn_channel(symbols, snr_db=snr_db, rng=rng)
    rx_bits = demodulate_16qam_hard(rx_symbols)
    return bits_to_blocks(rx_bits, tx_blocks[0].size)


def count_bit_errors(blocks_a: list[np.ndarray], blocks_b: list[np.ndarray]) -> int:
    """统计两组等长块之间的总 bit error 数。"""
    return int(sum(np.sum(a ^ b) for a, b in zip(blocks_a, blocks_b)))


def simulate_batch(
    encoder,
    decoder,
    snr_db: float,
    num_blocks: int,
    rng: np.random.Generator,
    tx_queue: deque[np.ndarray],
    block_progress_callback=None,
) -> dict[str, int | float]:
    """在持续状态下处理一个批次的新块，并只统计该批次新增的 pre/post-FEC 误码。"""
    batch_start = time.perf_counter()

    tx_start = time.perf_counter()
    tx_blocks = build_tx_blocks(encoder, num_blocks=num_blocks, rng=rng)
    tx_gen_sec = time.perf_counter() - tx_start

    channel_start = time.perf_counter()
    rx_blocks = pass_through_channel(tx_blocks, snr_db=snr_db, rng=rng)
    channel_sec = time.perf_counter() - channel_start

    decode_start = time.perf_counter()
    post_fec_errors = 0
    emitted_blocks = 0
    for tx_block, rx_block in zip(tx_blocks, rx_blocks):
        tx_queue.append(tx_block)
        result = decoder.push_received_output_block(rx_block)
        if result.window_ready and result.output_block is not None:
            if not tx_queue:
                raise RuntimeError(
                    "Alignment mismatch: decoder emitted a block without queued tx truth."
                )
            tx_truth_block = tx_queue.popleft()
            post_fec_errors += int(np.sum(result.output_block ^ tx_truth_block))
            emitted_blocks += 1
        if block_progress_callback is not None:
            block_progress_callback(1)
    decode_sec = time.perf_counter() - decode_start

    total_bits = sum(block.size for block in tx_blocks)
    pre_fec_errors = count_bit_errors(rx_blocks, tx_blocks)
    return {
        "blocks": len(tx_blocks),
        "emitted_blocks": emitted_blocks,
        "total_bits": total_bits,
        "pre_fec_errors": pre_fec_errors,
        "post_fec_errors": post_fec_errors,
        "tx_gen_sec": tx_gen_sec,
        "channel_sec": channel_sec,
        "decode_sec": decode_sec,
        "batch_elapsed_sec": time.perf_counter() - batch_start,
    }


def flush_decoder(
    decoder,
    tx_queue: deque[np.ndarray],
) -> dict[str, int | float]:
    """在一个 SNR 点结束时仅执行一次 flush，排出窗口中剩余的有效输出块。"""
    flush_start = time.perf_counter()
    post_fec_errors = 0
    flushed_blocks = 0

    while tx_queue:
        decoder._shift_window_up_by_two_rows()
        output_block = decoder._emit_top_block()
        tx_truth_block = tx_queue.popleft()
        post_fec_errors += int(np.sum(output_block ^ tx_truth_block))
        flushed_blocks += 1

    return {
        "flush_post_fec_errors": post_fec_errors,
        "flush_blocks": flushed_blocks,
        "flush_sec": time.perf_counter() - flush_start,
    }


def serialize_runtime_state(
    *,
    rng: np.random.Generator,
    encoder,
    decoder,
    tx_queue: deque[np.ndarray],
    counters: dict[str, int | float | str],
) -> dict[str, object]:
    """把单个 SNR 点的可恢复运行状态打包成可 pickle 的字典。"""
    return {
        "rng_state": rng.bit_generator.state,
        "encoder": {
            "block_index": int(encoder.block_index),
            "V": dict(encoder.V),
        },
        "decoder": {
            "filled_blocks": int(decoder.filled_blocks),
            "V": dict(decoder.V),
            "rx_queue": [block.copy() for block in decoder._rx_queue],
        },
        "tx_queue": [block.copy() for block in tx_queue],
        "counters": dict(counters),
    }


def restore_runtime_state(
    *,
    h: int,
    runtime_state: dict[str, object],
) -> tuple[np.random.Generator, object, object, deque[np.ndarray], dict[str, int | float | str], float]:
    """从 checkpoint 中恢复 RNG、编解码器状态和累计统计量。"""
    codec_init_start = time.perf_counter()
    _, _, encoder, decoder = create_codec_context(h)
    codec_init_sec = time.perf_counter() - codec_init_start

    rng = np.random.default_rng()
    rng.bit_generator.state = runtime_state["rng_state"]

    encoder_state = runtime_state["encoder"]
    encoder.block_index = int(encoder_state["block_index"])
    encoder.V = dict(encoder_state["V"])

    decoder_state = runtime_state["decoder"]
    decoder.filled_blocks = int(decoder_state["filled_blocks"])
    decoder.V = dict(decoder_state["V"])
    decoder._rx_queue = deque(block.copy() for block in decoder_state["rx_queue"])

    tx_queue = deque(block.copy() for block in runtime_state["tx_queue"])
    counters = dict(runtime_state["counters"])
    return rng, encoder, decoder, tx_queue, counters, codec_init_sec


def build_resume_metadata(args: argparse.Namespace) -> dict[str, object]:
    """抽取影响实验语义的 CLI 参数，用于 resume 一致性校验。"""
    return {
        "snr_list": args.snr_list,
        "snr_min": args.snr_min,
        "snr_max": args.snr_max,
        "snr_step": args.snr_step,
        "h": args.h,
        "target_post_ber": args.target_post_ber,
        "min_post_errors": args.min_post_errors,
        "max_blocks": args.max_blocks,
        "batch_blocks": args.batch_blocks,
        "seed": args.seed,
    }


def validate_resume_metadata(checkpoint_metadata: dict[str, object], current_metadata: dict[str, object]) -> None:
    """校验 checkpoint 参数和当前参数是否一致，避免把不同实验混在一起恢复。"""
    if checkpoint_metadata != current_metadata:
        raise ValueError(
            "Resume metadata mismatch: "
            f"checkpoint={checkpoint_metadata}, current={current_metadata}"
        )


def build_checkpoint_state_path(checkpoint_path: Path) -> Path:
    """返回 checkpoint 对应的二进制状态文件路径。"""
    return checkpoint_path.with_suffix(".state.pkl")


def write_checkpoint(
    *,
    checkpoint_path: Path,
    metadata: dict[str, object],
    completed_results: list[dict[str, int | float | str]],
    current_point: dict[str, object] | None,
    next_snr_index: int,
) -> None:
    """把已完成点与当前进行中点写入 checkpoint，供中断后恢复。"""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = build_checkpoint_state_path(checkpoint_path)

    current_payload = None
    if current_point is not None:
        current_payload = dict(current_point)
        runtime_state = current_payload.pop("runtime_state", None)
        if runtime_state is not None:
            state_path.write_bytes(pickle.dumps(runtime_state))
            current_payload["runtime_state_path"] = state_path.name
    elif state_path.exists():
        state_path.unlink()

    payload = {
        "metadata": metadata,
        "completed_results": completed_results,
        "current_point": current_payload,
        "next_snr_index": next_snr_index,
    }
    checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(checkpoint_path: Path) -> dict[str, object]:
    """读取 checkpoint，并在需要时补回运行时二进制状态。"""
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    current_point = payload.get("current_point")
    if current_point and "runtime_state_path" in current_point:
        state_path = checkpoint_path.parent / str(current_point["runtime_state_path"])
        current_point = dict(current_point)
        current_point["runtime_state"] = pickle.loads(state_path.read_bytes())
        current_point.pop("runtime_state_path", None)
        payload["current_point"] = current_point
    return payload


def simulate_snr_point(
    snr_db: float,
    batch_blocks: int,
    max_blocks: int,
    min_post_errors: int,
    target_post_ber: float,
    h: int = 1,
    seed: int = 42,
    initial_runtime_state: dict[str, object] | None = None,
    progress_callback=None,
    point_progress=None,
) -> dict[str, int | float | str]:
    """分批累计一个 SNR 点的 BER 统计，并在达到停止条件时返回结果。"""
    window_blocks = required_window_blocks(h)
    if max_blocks < window_blocks:
        raise ValueError(
            f"max_blocks must be >= {window_blocks} for H={h}, got {max_blocks}"
        )
    if batch_blocks <= 0:
        raise ValueError(f"batch_blocks must be >= 1, got {batch_blocks}")

    point_start = time.perf_counter()
    if initial_runtime_state is None:
        rng = np.random.default_rng(seed)
        codec_init_start = time.perf_counter()
        _, _, encoder, decoder = create_codec_context(h)
        codec_init_sec = time.perf_counter() - codec_init_start
        tx_queue: deque[np.ndarray] = deque()
        total_blocks = 0
        total_bits = 0
        pre_fec_errors = 0
        post_fec_errors = 0
        emitted_blocks = 0
        stop_reason = "max_blocks_reached"
        tx_gen_sec = 0.0
        channel_sec = 0.0
        decode_sec = 0.0
        flush_sec = 0.0
        batch_elapsed_sec = 0.0
        prior_elapsed_sec = 0.0
    else:
        rng, encoder, decoder, tx_queue, counters, resumed_codec_init_sec = restore_runtime_state(
            h=h,
            runtime_state=initial_runtime_state,
        )
        codec_init_sec = float(counters.get("codec_init_sec", 0.0)) + resumed_codec_init_sec
        total_blocks = int(counters.get("total_blocks", 0))
        total_bits = int(counters.get("total_bits", 0))
        pre_fec_errors = int(counters.get("pre_fec_errors", 0))
        post_fec_errors = int(counters.get("post_fec_errors", 0))
        emitted_blocks = int(counters.get("emitted_blocks", 0))
        stop_reason = str(counters.get("stop_reason", "max_blocks_reached"))
        tx_gen_sec = float(counters.get("tx_gen_sec", 0.0))
        channel_sec = float(counters.get("channel_sec", 0.0))
        decode_sec = float(counters.get("decode_sec", 0.0))
        flush_sec = float(counters.get("flush_sec", 0.0))
        batch_elapsed_sec = float(counters.get("batch_elapsed_sec", 0.0))
        prior_elapsed_sec = float(counters.get("elapsed_sec", 0.0))

    if point_progress is not None and total_blocks > 0:
        point_progress.update(total_blocks)

    while total_blocks < max_blocks:
        current_blocks = min(batch_blocks, max_blocks - total_blocks)
        batch_result = simulate_batch(
            encoder=encoder,
            decoder=decoder,
            snr_db=snr_db,
            num_blocks=current_blocks,
            rng=rng,
            tx_queue=tx_queue,
            block_progress_callback=point_progress.update if point_progress is not None else None,
        )
        total_blocks += int(batch_result["blocks"])
        emitted_blocks += int(batch_result["emitted_blocks"])
        total_bits += int(batch_result["total_bits"])
        pre_fec_errors += int(batch_result["pre_fec_errors"])
        post_fec_errors += int(batch_result["post_fec_errors"])
        tx_gen_sec += float(batch_result["tx_gen_sec"])
        channel_sec += float(batch_result["channel_sec"])
        decode_sec += float(batch_result["decode_sec"])
        batch_elapsed_sec += float(batch_result["batch_elapsed_sec"])

        if progress_callback is not None:
            progress_callback(
                {
                    "snr_db": float(snr_db),
                    "runtime_state": serialize_runtime_state(
                        rng=rng,
                        encoder=encoder,
                        decoder=decoder,
                        tx_queue=tx_queue,
                        counters={
                            "snr_db": float(snr_db),
                            "h": int(h),
                            "batch_blocks": int(batch_blocks),
                            "max_blocks": int(max_blocks),
                            "window_blocks": int(window_blocks),
                            "total_blocks": int(total_blocks),
                            "emitted_blocks": int(emitted_blocks),
                            "total_bits": int(total_bits),
                            "pre_fec_errors": int(pre_fec_errors),
                            "post_fec_errors": int(post_fec_errors),
                            "tx_gen_sec": float(tx_gen_sec),
                            "channel_sec": float(channel_sec),
                            "decode_sec": float(decode_sec),
                            "flush_sec": float(flush_sec),
                            "batch_elapsed_sec": float(batch_elapsed_sec),
                            "codec_init_sec": float(codec_init_sec),
                            "elapsed_sec": float(prior_elapsed_sec + (time.perf_counter() - point_start)),
                            "target_post_ber": float(target_post_ber),
                            "min_post_errors": int(min_post_errors),
                            "stop_reason": stop_reason,
                        },
                    ),
                }
            )

        if post_fec_errors >= min_post_errors:
            stop_reason = "target_errors_reached"
            break

    flush_result = flush_decoder(decoder, tx_queue)
    post_fec_errors += int(flush_result["flush_post_fec_errors"])
    flush_sec = float(flush_result["flush_sec"])
    flushed_blocks = int(flush_result["flush_blocks"])

    if emitted_blocks + flushed_blocks != total_blocks:
        raise RuntimeError(
            "Alignment mismatch: emitted_blocks + flush_blocks "
            f"= {emitted_blocks + flushed_blocks}, total_blocks = {total_blocks}."
        )

    pre_fec_ber = pre_fec_errors / total_bits if total_bits else 0.0
    post_fec_ber = post_fec_errors / total_bits if total_bits else 0.0
    elapsed_sec = prior_elapsed_sec + (time.perf_counter() - point_start)
    avg_sec_per_input_block = elapsed_sec / total_blocks if total_blocks else 0.0
    if point_progress is not None:
        point_progress.close()

    return {
        "snr_db": float(snr_db),
        "h": int(h),
        "batch_blocks": int(batch_blocks),
        "max_blocks": int(max_blocks),
        "window_blocks": int(window_blocks),
        "total_blocks": int(total_blocks),
        "emitted_blocks": int(emitted_blocks),
        "flush_blocks": int(flushed_blocks),
        "total_bits": int(total_bits),
        "pre_fec_errors": int(pre_fec_errors),
        "post_fec_errors": int(post_fec_errors),
        "pre_fec_ber": float(pre_fec_ber),
        "post_fec_ber": float(post_fec_ber),
        "elapsed_sec": float(elapsed_sec),
        "avg_sec_per_input_block_3552bits": float(avg_sec_per_input_block),
        "codec_init_sec": float(codec_init_sec),
        "tx_gen_sec": float(tx_gen_sec),
        "channel_sec": float(channel_sec),
        "decode_sec": float(decode_sec),
        "flush_sec": float(flush_sec),
        "batch_elapsed_sec": float(batch_elapsed_sec),
        "target_post_ber": float(target_post_ber),
        "min_post_errors": int(min_post_errors),
        "stop_reason": stop_reason,
    }


def write_csv(rows: list[dict[str, int | float | str]], out_path: Path) -> None:
    """把每个 SNR 点的统计结果写成 CSV，方便后续筛选和二次分析。"""
    if not rows:
        raise ValueError("rows must not be empty")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(rows: list[dict[str, int | float | str]], out_path: Path, metadata: dict[str, object]) -> None:
    """把结果和运行参数一起写成 JSON，便于完整保存复现实验上下文。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "results": rows}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def format_snr_slug(snr_db: float) -> str:
    """把 SNR 数值转换成适合文件名的短标签。"""
    return str(snr_db).replace("-", "m").replace(".", "p")


def write_single_snr_result(
    row: dict[str, int | float | str],
    output_dir: Path,
    metadata: dict[str, object],
) -> tuple[Path, Path]:
    """每个 SNR 点完成后单独写出一份 csv/json，防止长跑中断后总结果难以查看。"""
    per_snr_dir = output_dir / "per_snr"
    per_snr_dir.mkdir(parents=True, exist_ok=True)
    slug = format_snr_slug(float(row["snr_db"]))
    csv_path = per_snr_dir / f"snr_{slug}.csv"
    json_path = per_snr_dir / f"snr_{slug}.json"
    write_csv([row], csv_path)
    write_json([row], json_path, metadata=metadata)
    return csv_path, json_path


def create_progress(
    *,
    total: int,
    desc: str,
    position: int,
    leave: bool,
    enabled: bool,
):
    """根据开关创建 tqdm 进度条，或返回空进度对象。"""
    if not enabled:
        return NullProgress()

    global _TQDM_WARNING_EMITTED

    try:
        from tqdm.auto import tqdm
    except ModuleNotFoundError:
        if not _TQDM_WARNING_EMITTED:
            print("Progress disabled: tqdm is not installed in the current Python environment.")
            _TQDM_WARNING_EMITTED = True
        return NullProgress()

    return tqdm(total=total, desc=desc, position=position, leave=leave, dynamic_ncols=True)


def write_plot(rows: list[dict[str, float | int | str]], out_path: Path) -> None:
    """根据 SNR 扫描结果绘制更接近论文风格的 pre-FEC 与 No SPR 两条曲线。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterMathtext

    if not rows:
        raise ValueError("rows must not be empty")

    snr = [float(row["snr_db"]) for row in rows]
    pre = [float(row["pre_fec_ber"]) for row in rows]
    post = [float(row["post_fec_ber"]) for row in rows]
    xticks, yticks = build_plot_ticks()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10})

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.semilogy(
        snr,
        pre,
        color="#1f77b4",
        linestyle="--",
        marker="o",
        markersize=5.0,
        linewidth=1.8,
        label="pre-FEC",
    )
    ax.semilogy(
        snr,
        post,
        color="#d62728",
        linestyle="-",
        marker="s",
        markersize=4.8,
        linewidth=1.8,
        label="No SPR",
    )
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("BER")
    ax.set_xlim(xticks[0], xticks[-1])
    ax.set_xticks(xticks)
    ax.set_ylim(yticks[-1], yticks[0])
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.grid(True, which="major", linestyle="--", alpha=0.6)
    ax.grid(True, which="minor", linestyle=":", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_run_output_dir(base_dir: Path, tag: str) -> Path:
    """为每次运行创建带时间标签的结果目录，避免重复执行时覆盖旧结果。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    suffix = f"_{tag}" if tag else ""
    return base_dir / f"{timestamp}{suffix}"


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持快速本地试跑和后续更深的 GPU 复现。"""
    parser = argparse.ArgumentParser(description="Reproduce Fig. 3 baseline curves (pre-FEC and No SPR)")
    parser.add_argument("--snr-list", type=str, default="")
    parser.add_argument("--snr-min", type=float, default=13.5)
    parser.add_argument("--snr-max", type=float, default=15.0)
    parser.add_argument("--snr-step", type=float, default=0.1)
    parser.add_argument("--h", type=int, default=1, help="Hard-decision decoding iterations; baseline uses H=1")
    parser.add_argument("--target-post-ber", type=float, default=1e-9)
    parser.add_argument("--min-post-errors", type=int, default=20)
    parser.add_argument("--max-blocks", type=int, default=256)
    parser.add_argument("--batch-blocks", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/fig3_baseline")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-dir", type=str, default="")
    parser.add_argument("--progress", dest="progress", action="store_true")
    parser.add_argument("--no-progress", dest="progress", action="store_false")
    parser.add_argument("--plot", dest="plot", action="store_true")
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.set_defaults(plot=True, progress=True)
    return parser.parse_args()


def run_sweep(
    args: argparse.Namespace,
    output_dir: Path | None = None,
) -> list[dict[str, int | float | str]]:
    """按给定 SNR 列表逐点仿真，并把结果打印成可直接检查的表格。"""
    snr_list = expand_snr_spec(
        snr_list_text=args.snr_list,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        snr_step=args.snr_step,
    )
    if output_dir is None:
        output_dir = Path(args.resume_dir) if getattr(args, "resume", False) else Path(args.output_dir)

    csv_path = output_dir / "fig3_baseline.csv"
    json_path = output_dir / "fig3_baseline.json"
    checkpoint_path = output_dir / "checkpoint.json"
    metadata = build_resume_metadata(args)

    rows: list[dict[str, int | float | str]] = []
    resume_current_point = None
    start_index = 0

    if getattr(args, "resume", False):
        checkpoint = load_checkpoint(checkpoint_path)
        validate_resume_metadata(checkpoint["metadata"], metadata)
        rows = list(checkpoint.get("completed_results", []))
        resume_current_point = checkpoint.get("current_point")
        start_index = int(checkpoint.get("next_snr_index", len(rows)))

    print("\n=== Fig. 3 Baseline Reproduction ===")
    print(
        f"H={args.h}, target_post_ber={args.target_post_ber:.1e}, "
        f"min_post_errors={args.min_post_errors}, max_blocks={args.max_blocks}, "
        f"batch_blocks={args.batch_blocks}, seed={args.seed}"
    )
    print(
        f"{'SNR(dB)':>8}  {'pre-FEC':>12}  {'No SPR':>12}  {'Blocks':>8}  "
        f"{'Elapsed(s)':>10}  {'Sec/3552b':>10}  {'Stop':>28}"
    )
    print("-" * 116)
    outer_progress = create_progress(
        total=len(snr_list),
        desc="SNR sweep",
        position=0,
        leave=True,
        enabled=getattr(args, "progress", True),
    )
    if start_index > 0:
        outer_progress.update(start_index)

    for idx in range(start_index, len(snr_list)):
        snr_db = snr_list[idx]

        def progress_callback(current_point: dict[str, object]) -> None:
            write_checkpoint(
                checkpoint_path=checkpoint_path,
                metadata=metadata,
                completed_results=rows,
                current_point=current_point,
                next_snr_index=idx,
            )

        point_progress = create_progress(
            total=args.max_blocks,
            desc=f"SNR {snr_db:.1f} dB",
            position=1,
            leave=False,
            enabled=getattr(args, "progress", True),
        )
        row = simulate_snr_point(
            snr_db=snr_db,
            batch_blocks=args.batch_blocks,
            max_blocks=args.max_blocks,
            min_post_errors=args.min_post_errors,
            target_post_ber=args.target_post_ber,
            h=args.h,
            seed=args.seed + idx,
            initial_runtime_state=resume_current_point["runtime_state"] if resume_current_point is not None else None,
            progress_callback=progress_callback,
            point_progress=point_progress,
        )
        rows.append(row)
        resume_current_point = None
        write_csv(rows, csv_path)
        write_json(rows, json_path, metadata=vars(args))
        write_single_snr_result(row=row, output_dir=output_dir, metadata=vars(args))
        write_checkpoint(
            checkpoint_path=checkpoint_path,
            metadata=metadata,
            completed_results=rows,
            current_point=None,
            next_snr_index=idx + 1,
        )
        outer_progress.update(1)
        timing_summary = (
            f"{float(row['codec_init_sec']):.2f}/"
            f"{float(row['tx_gen_sec']):.2f}/"
            f"{float(row['channel_sec']):.2f}/"
            f"{float(row['decode_sec']):.2f}/"
            f"{float(row['flush_sec']):.2f}"
        )
        print(
            f"{row['snr_db']:>8.1f}  {row['pre_fec_ber']:>12.4e}  "
            f"{row['post_fec_ber']:>12.4e}  {row['total_blocks']:>8}  "
            f"{row['elapsed_sec']:>10.2f}  {row['avg_sec_per_input_block_3552bits']:>10.4f}  "
            f"{row['stop_reason']:>28}"
        )
        print(
            f"{'':>8}  {'':>12}  {'':>12}  {'':>8}  "
            f"{'init/tx/ch/dec/fl':>10}  "
            f"{timing_summary:>10}  "
            f"{'':>28}"
        )

    outer_progress.close()
    return rows


def main() -> None:
    """运行完整 CLI：做扫描、写表格文件，并输出一张论文对照图。"""
    args = parse_args()
    output_dir = Path(args.resume_dir) if args.resume else build_run_output_dir(Path(args.output_dir), args.tag)
    rows = run_sweep(args, output_dir=output_dir)

    csv_path = output_dir / "fig3_baseline.csv"
    json_path = output_dir / "fig3_baseline.json"
    png_path = output_dir / "fig3_baseline.png"
    if args.plot:
        write_plot(rows, png_path)

    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    if args.plot:
        print(f"Saved PNG:  {png_path}")


if __name__ == "__main__":
    main()
