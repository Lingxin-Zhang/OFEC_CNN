#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from datetime import datetime
from pathlib import Path

import numpy as np

CHECKPOINT_VERSION = 2
_TQDM_WARNING_EMITTED = False
MC_MEASURE_PHASE = "measure"
MC_WARMUP_PHASE = "warmup"
MC_DISCARD_PHASE = "discard"


class NullProgress:
    def update(self, value: int) -> None:
        return None

    def close(self) -> None:
        return None


def ensure_project_root_on_sys_path(script_path: str | Path) -> None:
    script_file = Path(script_path).resolve()
    repo_root = script_file.parent.parent
    if (repo_root / "ofec").exists():
        repo_root_str = str(repo_root)
        if repo_root_str not in sys.path:
            sys.path.insert(0, repo_root_str)


ensure_project_root_on_sys_path(__file__)


def build_plot_ticks() -> tuple[list[float], list[float]]:
    xticks = [round(13.5 + 0.1 * i, 1) for i in range(16)]
    yticks = [10.0 ** (-i) for i in range(1, 7)]
    return xticks, yticks


def expand_snr_spec(
    snr_list_text: str,
    snr_min: float | None,
    snr_max: float | None,
    snr_step: float,
) -> list[float]:
    if snr_list_text.strip():
        return [float(item.strip()) for item in snr_list_text.split(",") if item.strip()]

    if snr_min is None or snr_max is None:
        raise ValueError("snr_min and snr_max must be provided when snr_list is empty")
    if snr_step <= 0:
        raise ValueError(f"snr_step must be > 0, got {snr_step}")

    count = int(round((snr_max - snr_min) / snr_step)) + 1
    return [round(snr_min + i * snr_step, 10) for i in range(count)]


def blocks_to_bits(blocks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(blocks)


def bits_to_blocks(bits: np.ndarray, block_size: int) -> list[np.ndarray]:
    return [bits[i : i + block_size].copy() for i in range(0, len(bits), block_size)]


def build_tx_blocks(
    encoder,
    num_blocks: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    return [
        encoder.encode_input_block(
            rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        )
        for _ in range(num_blocks)
    ]


def create_codec_context(
    h: int,
    bch_backend: str = "syndrome_lut",
    codec_mode: str = "serial",
) -> tuple[object, object, object, object]:
    from ofec.codec.config import OFECConfig
    from ofec.codec.decoder import OFECSingleWindowedHIHODecoder
    from ofec.codec.ebch import EBCH256_239
    from ofec.codec.encoder import OFECSingleEncoder

    cfg = OFECConfig()
    ebch = EBCH256_239(t=2, backend=bch_backend)
    encoder = OFECSingleEncoder(ebch=ebch, config=cfg, execution_mode=codec_mode)
    decoder = OFECSingleWindowedHIHODecoder(
        ebch=ebch,
        hard_iterations=h,
        config=cfg,
        execution_mode=codec_mode,
    )
    return cfg, ebch, encoder, decoder


def resolve_codec_mode(args: argparse.Namespace) -> str:
    parallel_mode = getattr(args, "parallel_mode", "serial")
    codec_mode = getattr(args, "codec_mode", "serial")
    if parallel_mode == "batched":
        return "batched"
    return codec_mode


def parse_device_pool(device: str, device_pool: str) -> list[str]:
    if device_pool.strip():
        pool = [item.strip() for item in device_pool.split(",") if item.strip()]
        if not pool:
            raise ValueError("device_pool must contain at least one device when provided")
        return pool
    return [device]


def simulate_snr_point_worker(payload: dict[str, object]) -> dict[str, object]:
    row = simulate_snr_point(
        snr_db=float(payload["snr_db"]),
        batch_blocks=int(payload["batch_blocks"]),
        max_blocks=int(payload["max_blocks"]),
        min_post_errors=int(payload["min_post_errors"]),
        target_post_ber=float(payload["target_post_ber"]),
        h=int(payload["h"]),
        seed=int(payload["seed"]),
        device=str(payload["device"]),
        bch_backend=str(payload["bch_backend"]),
        codec_mode=str(payload["codec_mode"]),
    )
    return {"snr_index": int(payload["snr_index"]), "row": row}


def simulate_mc_chunk_worker(payload: dict[str, object]) -> dict[str, int | float]:
    """运行一个独立的 Monte Carlo chunk，并返回可聚合统计量。"""
    snr_db = float(payload["snr_db"])
    batch_blocks = int(payload["batch_blocks"])
    h = int(payload["h"])
    seed = int(payload["seed"])
    device = str(payload["device"])
    bch_backend = str(payload["bch_backend"])
    codec_mode = str(payload["codec_mode"])
    warmup_blocks = int(payload["warmup_blocks"])
    measure_blocks = int(payload["measure_blocks"])
    discard_blocks = int(payload["discard_blocks"])
    discard_flush = bool(payload.get("discard_flush", True))

    rng = np.random.default_rng(seed)
    codec_init_start = time.perf_counter()
    _, _, encoder, decoder = build_codec_context_for_mode(h, bch_backend, codec_mode)
    codec_init_sec = time.perf_counter() - codec_init_start

    tx_queue: deque[np.ndarray] = deque()
    pre_fec_queue: deque[int] = deque()
    phase_queue: deque[str] = deque()

    total_blocks = 0
    measurement_blocks = 0
    total_bits = 0
    input_total_bits = 0
    pre_fec_errors = 0
    post_fec_errors = 0
    tx_gen_sec = 0.0
    channel_sec = 0.0
    decode_sec = 0.0
    batch_elapsed_sec = 0.0

    def run_phase(num_blocks: int, phase: str) -> None:
        nonlocal total_blocks, measurement_blocks, total_bits, input_total_bits
        nonlocal pre_fec_errors, post_fec_errors, tx_gen_sec, channel_sec, decode_sec, batch_elapsed_sec
        remaining = num_blocks
        while remaining > 0:
            step_blocks = min(batch_blocks, remaining)
            result = simulate_tagged_batch(
                encoder=encoder,
                decoder=decoder,
                snr_db=snr_db,
                num_blocks=step_blocks,
                rng=rng,
                tx_queue=tx_queue,
                pre_fec_queue=pre_fec_queue,
                phase_queue=phase_queue,
                input_phase=phase,
                count_phase=MC_MEASURE_PHASE,
                device=device,
            )
            total_blocks += int(result["input_blocks"])
            measurement_blocks += int(result["counted_blocks"])
            total_bits += int(result["counted_bits"])
            input_total_bits += int(result["input_total_bits"])
            pre_fec_errors += int(result["pre_fec_errors"])
            post_fec_errors += int(result["post_fec_errors"])
            tx_gen_sec += float(result["tx_gen_sec"])
            channel_sec += float(result["channel_sec"])
            decode_sec += float(result["decode_sec"])
            batch_elapsed_sec += float(result["batch_elapsed_sec"])
            remaining -= step_blocks

    if warmup_blocks > 0:
        run_phase(warmup_blocks, MC_WARMUP_PHASE)
    if measure_blocks > 0:
        run_phase(measure_blocks, MC_MEASURE_PHASE)
    if discard_blocks > 0:
        run_phase(discard_blocks, MC_DISCARD_PHASE)

    flush_blocks = 0
    dropped_measurement_blocks = 0
    flush_sec = 0.0
    if discard_flush:
        flush_result = flush_tagged_decoder(decoder, tx_queue, pre_fec_queue, phase_queue)
        flush_blocks = int(flush_result["flush_blocks"])
        dropped_measurement_blocks = int(flush_result["dropped_measurement_blocks"])
        flush_sec = float(flush_result["flush_sec"])

    return {
        "blocks": int(total_blocks),
        "emitted_blocks": int(measurement_blocks),
        "measurement_blocks": int(measurement_blocks),
        "warmup_blocks": int(warmup_blocks),
        "discard_blocks": int(discard_blocks),
        "dropped_measurement_blocks": int(dropped_measurement_blocks),
        "flush_blocks": int(flush_blocks),
        "total_bits": int(total_bits),
        "input_total_bits": int(input_total_bits),
        "pre_fec_errors": int(pre_fec_errors),
        "post_fec_errors": int(post_fec_errors),
        "codec_init_sec": float(codec_init_sec),
        "tx_gen_sec": float(tx_gen_sec),
        "channel_sec": float(channel_sec),
        "decode_sec": float(decode_sec),
        "flush_sec": float(flush_sec),
        "chunk_elapsed_sec": float(codec_init_sec + batch_elapsed_sec + flush_sec),
    }


def build_codec_context_for_mode(h: int, bch_backend: str, codec_mode: str):
    if codec_mode == "serial":
        return create_codec_context(h, bch_backend=bch_backend)
    return create_codec_context(h, bch_backend=bch_backend, codec_mode=codec_mode)


def required_window_blocks(h: int) -> int:
    return 10 * h + 1


def resolve_mc_phase_blocks(
    *,
    h: int,
    mc_warmup_blocks: int,
    mc_measure_blocks: int,
) -> tuple[int, int, int]:
    window_blocks = required_window_blocks(h)
    warmup_blocks = mc_warmup_blocks if mc_warmup_blocks > 0 else 3 * window_blocks
    measure_blocks = mc_measure_blocks if mc_measure_blocks > 0 else max(2048, 20 * window_blocks)
    discard_blocks = window_blocks
    if warmup_blocks < window_blocks:
        raise ValueError(
            f"mc_warmup_blocks must be >= {window_blocks} for H={h}, got {warmup_blocks}"
        )
    if measure_blocks <= 0:
        raise ValueError(f"mc_measure_blocks must be >= 1, got {measure_blocks}")
    return warmup_blocks, measure_blocks, discard_blocks


def pass_through_channel(
    tx_blocks: list[np.ndarray],
    snr_db: float,
    rng: np.random.Generator,
    device: str = "cpu",
) -> list[np.ndarray]:
    from ofec.channel.qam import (
        _SYMBOLS,
        awgn_channel,
        demodulate_16qam_hard,
        demodulate_16qam_hard_torch,
        modulate_16qam,
    )

    tx_bits = blocks_to_bits(tx_blocks)
    symbols = modulate_16qam(tx_bits)
    if device == "cpu":
        rx_symbols = awgn_channel(symbols, snr_db=snr_db, rng=rng)
        rx_bits = demodulate_16qam_hard(rx_symbols)
    else:
        import torch

        if not device.startswith("cuda"):
            raise ValueError(
                f"Unsupported device {device!r}; expected 'cpu', 'cuda', or 'cuda:<index>'."
            )
        if not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False.")

        snr_linear = 10.0 ** (snr_db / 10.0)
        sigma = np.sqrt(1.0 / (2.0 * snr_linear))
        noise = sigma * (
            rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape)
        )
        rx_symbols = (
            torch.as_tensor(symbols, dtype=torch.complex128, device=device)
            + torch.as_tensor(noise, dtype=torch.complex128, device=device)
        )
        _ = torch.as_tensor(_SYMBOLS, dtype=torch.complex128, device=device)
        rx_bits = demodulate_16qam_hard_torch(rx_symbols, device=device)
    return bits_to_blocks(rx_bits, tx_blocks[0].size)


def count_bit_errors(blocks_a: list[np.ndarray], blocks_b: list[np.ndarray]) -> int:
    if not blocks_a:
        return 0
    return int(np.count_nonzero(np.concatenate(blocks_a) ^ np.concatenate(blocks_b)))


def simulate_tagged_batch(
    encoder,
    decoder,
    snr_db: float,
    num_blocks: int,
    rng: np.random.Generator,
    tx_queue: deque[np.ndarray],
    pre_fec_queue: deque[int],
    phase_queue: deque[str],
    input_phase: str,
    count_phase: str | None,
    device: str = "cpu",
) -> dict[str, int | float]:
    batch_start = time.perf_counter()

    tx_start = time.perf_counter()
    tx_blocks = build_tx_blocks(encoder, num_blocks=num_blocks, rng=rng)
    tx_gen_sec = time.perf_counter() - tx_start

    channel_start = time.perf_counter()
    rx_blocks = pass_through_channel(tx_blocks, snr_db=snr_db, rng=rng, device=device)
    channel_sec = time.perf_counter() - channel_start

    decode_start = time.perf_counter()
    counted_pre_fec_errors = 0
    counted_post_fec_errors = 0
    counted_blocks = 0
    counted_bits = 0
    for tx_block, rx_block in zip(tx_blocks, rx_blocks):
        tx_queue.append(tx_block)
        pre_fec_queue.append(int(np.count_nonzero(rx_block ^ tx_block)))
        phase_queue.append(input_phase)
        result = decoder.push_received_output_block(rx_block)
        if result.window_ready and result.output_block is not None:
            if not tx_queue or not pre_fec_queue or not phase_queue:
                raise RuntimeError(
                    "Alignment mismatch: tagged decoder emitted a block without queued state."
                )
            tx_truth_block = tx_queue.popleft()
            pre_error_count = int(pre_fec_queue.popleft())
            phase = phase_queue.popleft()
            if phase == count_phase:
                counted_pre_fec_errors += pre_error_count
                counted_post_fec_errors += int(np.count_nonzero(result.output_block ^ tx_truth_block))
                counted_blocks += 1
                counted_bits += int(tx_truth_block.size)
    decode_sec = time.perf_counter() - decode_start

    return {
        "input_blocks": len(tx_blocks),
        "counted_blocks": counted_blocks,
        "counted_bits": counted_bits,
        "pre_fec_errors": counted_pre_fec_errors,
        "post_fec_errors": counted_post_fec_errors,
        "input_total_bits": sum(block.size for block in tx_blocks),
        "tx_gen_sec": tx_gen_sec,
        "channel_sec": channel_sec,
        "decode_sec": decode_sec,
        "batch_elapsed_sec": time.perf_counter() - batch_start,
    }


def flush_tagged_decoder(
    decoder,
    tx_queue: deque[np.ndarray],
    pre_fec_queue: deque[int],
    phase_queue: deque[str],
) -> dict[str, int | float]:
    flush_start = time.perf_counter()
    flushed_blocks = 0
    dropped_measurement_blocks = 0

    while tx_queue:
        decoder._shift_window_up_by_two_rows()
        _ = decoder._emit_top_block()
        tx_queue.popleft()
        if not pre_fec_queue or not phase_queue:
            raise RuntimeError("Alignment mismatch: tagged flush consumed a block without queued state.")
        pre_fec_queue.popleft()
        if phase_queue.popleft() == MC_MEASURE_PHASE:
            dropped_measurement_blocks += 1
        flushed_blocks += 1

    return {
        "flush_blocks": flushed_blocks,
        "dropped_measurement_blocks": dropped_measurement_blocks,
        "flush_sec": time.perf_counter() - flush_start,
    }


def simulate_batch(
    encoder,
    decoder,
    snr_db: float,
    num_blocks: int,
    rng: np.random.Generator,
    tx_queue: deque[np.ndarray],
    pre_fec_queue: deque[int],
    device: str = "cpu",
    block_progress_callback=None,
) -> dict[str, int | float]:
    batch_start = time.perf_counter()

    tx_start = time.perf_counter()
    tx_blocks = build_tx_blocks(encoder, num_blocks=num_blocks, rng=rng)
    tx_gen_sec = time.perf_counter() - tx_start

    channel_start = time.perf_counter()
    rx_blocks = pass_through_channel(tx_blocks, snr_db=snr_db, rng=rng, device=device)
    channel_sec = time.perf_counter() - channel_start

    decode_start = time.perf_counter()
    post_fec_errors = 0
    emitted_blocks = 0
    pre_fec_errors = 0
    measurement_bits = 0
    for tx_block, rx_block in zip(tx_blocks, rx_blocks):
        tx_queue.append(tx_block)
        pre_fec_queue.append(int(np.count_nonzero(rx_block ^ tx_block)))
        result = decoder.push_received_output_block(rx_block)
        if result.window_ready and result.output_block is not None:
            if not tx_queue or not pre_fec_queue:
                raise RuntimeError(
                    "Alignment mismatch: decoder emitted a block without queued tx truth."
                )
            tx_truth_block = tx_queue.popleft()
            pre_fec_errors += int(pre_fec_queue.popleft())
            post_fec_errors += int(np.count_nonzero(result.output_block ^ tx_truth_block))
            emitted_blocks += 1
            measurement_bits += int(tx_truth_block.size)
        if block_progress_callback is not None:
            block_progress_callback(1)
    decode_sec = time.perf_counter() - decode_start

    input_total_bits = sum(block.size for block in tx_blocks)
    return {
        "blocks": len(tx_blocks),
        "emitted_blocks": emitted_blocks,
        "measurement_bits": measurement_bits,
        "input_total_bits": input_total_bits,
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
    pre_fec_queue: deque[int],
) -> dict[str, int | float]:
    flush_start = time.perf_counter()
    flushed_blocks = 0

    while tx_queue:
        decoder._shift_window_up_by_two_rows()
        _ = decoder._emit_top_block()
        tx_queue.popleft()
        if not pre_fec_queue:
            raise RuntimeError("Alignment mismatch: flush consumed a block without queued pre-FEC state.")
        pre_fec_queue.popleft()
        flushed_blocks += 1

    return {
        "flush_post_fec_errors": 0,
        "flush_blocks": flushed_blocks,
        "flush_sec": time.perf_counter() - flush_start,
    }


def serialize_runtime_state(
    *,
    rng: np.random.Generator,
    encoder,
    decoder,
    tx_queue: deque[np.ndarray],
    pre_fec_queue: deque[int],
    counters: dict[str, int | float | str],
) -> dict[str, object]:
    return {
        "rng_state": rng.bit_generator.state,
        "encoder": encoder.export_state(),
        "decoder": decoder.export_state(),
        "tx_queue": [block.copy() for block in tx_queue],
        "pre_fec_queue": list(pre_fec_queue),
        "counters": dict(counters),
    }


def restore_runtime_state(
    *,
    h: int,
    bch_backend: str,
    codec_mode: str,
    runtime_state: dict[str, object],
) -> tuple[np.random.Generator, object, object, deque[np.ndarray], dict[str, int | float | str], float]:
    codec_init_start = time.perf_counter()
    _, _, encoder, decoder = build_codec_context_for_mode(h, bch_backend, codec_mode)
    codec_init_sec = time.perf_counter() - codec_init_start

    rng = np.random.default_rng()
    rng.bit_generator.state = runtime_state["rng_state"]

    encoder.import_state(runtime_state["encoder"])
    decoder.import_state(runtime_state["decoder"])
    tx_queue = deque(np.asarray(block, dtype=np.int32).copy() for block in runtime_state["tx_queue"])
    pre_fec_queue = deque(int(value) for value in runtime_state.get("pre_fec_queue", []))
    counters = dict(runtime_state["counters"])
    return rng, encoder, decoder, tx_queue, pre_fec_queue, counters, codec_init_sec


def build_resume_metadata(args: argparse.Namespace) -> dict[str, object]:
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
        "device": getattr(args, "device", "cpu"),
        "bch_backend": getattr(args, "bch_backend", "syndrome_lut"),
        "parallel_mode": getattr(args, "parallel_mode", "serial"),
        "codec_mode": resolve_codec_mode(args),
        "workers": int(getattr(args, "workers", 1)),
        "device_pool": getattr(args, "device_pool", ""),
        "mc_warmup_blocks": int(getattr(args, "mc_warmup_blocks", 0)),
        "mc_measure_blocks": int(getattr(args, "mc_measure_blocks", 0)),
        "mc_discard_flush": bool(getattr(args, "mc_discard_flush", True)),
    }


def validate_resume_metadata(checkpoint_metadata: dict[str, object], current_metadata: dict[str, object]) -> None:
    defaults = {
        "mc_warmup_blocks": 0,
        "mc_measure_blocks": 0,
        "mc_discard_flush": True,
    }
    normalized_checkpoint = {**defaults, **checkpoint_metadata}
    normalized_current = {**defaults, **current_metadata}
    if normalized_checkpoint != normalized_current:
        raise ValueError(
            "Resume metadata mismatch: "
            f"checkpoint={normalized_checkpoint}, current={normalized_current}"
        )


def build_checkpoint_state_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(".state.pkl")


def write_checkpoint(
    *,
    checkpoint_path: Path,
    metadata: dict[str, object],
    completed_results: list[dict[str, int | float | str]],
    current_point: dict[str, object] | None,
    next_snr_index: int,
) -> None:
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
        "version": CHECKPOINT_VERSION,
        "metadata": metadata,
        "completed_results": completed_results,
        "current_point": current_payload,
        "next_snr_index": next_snr_index,
    }
    checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(checkpoint_path: Path) -> dict[str, object]:
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    version = int(payload.get("version", 1))
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version {version}; expected {CHECKPOINT_VERSION}."
        )

    current_point = payload.get("current_point")
    if current_point and "runtime_state_path" in current_point:
        state_path = checkpoint_path.parent / str(current_point["runtime_state_path"])
        current_point = dict(current_point)
        current_point["runtime_state"] = pickle.loads(state_path.read_bytes())
        current_point.pop("runtime_state_path", None)
        payload["current_point"] = current_point
    return payload


def _simulate_snr_point_serial(
    snr_db: float,
    batch_blocks: int,
    max_blocks: int,
    min_post_errors: int,
    target_post_ber: float,
    h: int = 1,
    seed: int = 42,
    device: str = "cpu",
    bch_backend: str = "syndrome_lut",
    codec_mode: str = "serial",
    initial_runtime_state: dict[str, object] | None = None,
    progress_callback=None,
    point_progress=None,
) -> dict[str, int | float | str]:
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
        _, _, encoder, decoder = build_codec_context_for_mode(h, bch_backend, codec_mode)
        codec_init_sec = time.perf_counter() - codec_init_start
        tx_queue: deque[np.ndarray] = deque()
        pre_fec_queue: deque[int] = deque()
        total_blocks = 0
        total_bits = 0
        input_total_bits = 0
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
        rng, encoder, decoder, tx_queue, pre_fec_queue, counters, resumed_codec_init_sec = restore_runtime_state(
            h=h,
            bch_backend=bch_backend,
            codec_mode=codec_mode,
            runtime_state=initial_runtime_state,
        )
        codec_init_sec = float(counters.get("codec_init_sec", 0.0)) + resumed_codec_init_sec
        total_blocks = int(counters.get("total_blocks", 0))
        total_bits = int(counters.get("total_bits", 0))
        input_total_bits = int(counters.get("input_total_bits", total_bits))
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
            pre_fec_queue=pre_fec_queue,
            device=device,
            block_progress_callback=point_progress.update if point_progress is not None else None,
        )
        total_blocks += int(batch_result["blocks"])
        emitted_blocks += int(batch_result["emitted_blocks"])
        total_bits += int(batch_result["measurement_bits"])
        input_total_bits += int(batch_result["input_total_bits"])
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
                        pre_fec_queue=pre_fec_queue,
                        counters={
                            "snr_db": float(snr_db),
                            "h": int(h),
                            "batch_blocks": int(batch_blocks),
                            "max_blocks": int(max_blocks),
                            "window_blocks": int(window_blocks),
                            "total_blocks": int(total_blocks),
                            "emitted_blocks": int(emitted_blocks),
                            "total_bits": int(total_bits),
                            "input_total_bits": int(input_total_bits),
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
                            "device": str(device),
                            "bch_backend": str(bch_backend),
                            "codec_mode": str(codec_mode),
                            "stop_reason": stop_reason,
                        },
                    ),
                }
            )

        if post_fec_errors >= min_post_errors:
            stop_reason = "target_errors_reached"
            break

    flush_result = flush_decoder(decoder, tx_queue, pre_fec_queue)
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
    measured_bits_per_sec = total_bits / elapsed_sec if elapsed_sec else 0.0
    input_bits_per_sec = input_total_bits / elapsed_sec if elapsed_sec else 0.0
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
        "measurement_blocks": int(emitted_blocks),
        "flush_blocks": int(flushed_blocks),
        "total_bits": int(total_bits),
        "input_total_bits": int(input_total_bits),
        "pre_fec_errors": int(pre_fec_errors),
        "post_fec_errors": int(post_fec_errors),
        "pre_fec_ber": float(pre_fec_ber),
        "post_fec_ber": float(post_fec_ber),
        "elapsed_sec": float(elapsed_sec),
        "avg_sec_per_input_block_3552bits": float(avg_sec_per_input_block),
        "measurement_bits_per_sec": float(measured_bits_per_sec),
        "input_bits_per_sec": float(input_bits_per_sec),
        "codec_init_sec": float(codec_init_sec),
        "tx_gen_sec": float(tx_gen_sec),
        "channel_sec": float(channel_sec),
        "decode_sec": float(decode_sec),
        "flush_sec": float(flush_sec),
        "batch_elapsed_sec": float(batch_elapsed_sec),
        "target_post_ber": float(target_post_ber),
        "min_post_errors": int(min_post_errors),
        "codec_mode": str(codec_mode),
        "stop_reason": stop_reason,
    }


def _simulate_snr_point_mc(
    snr_db: float,
    batch_blocks: int,
    max_blocks: int,
    min_post_errors: int,
    target_post_ber: float,
    h: int = 1,
    seed: int = 42,
    device: str = "cpu",
    bch_backend: str = "syndrome_lut",
    codec_mode: str = "serial",
    workers: int = 1,
    device_pool: str = "",
    mc_warmup_blocks: int = 0,
    mc_measure_blocks: int = 0,
    mc_discard_flush: bool = True,
    point_progress=None,
) -> dict[str, int | float | str]:
    """用独立 MC chunk 聚合近似单个 SNR 点统计量。"""
    if workers <= 0:
        raise ValueError(f"workers must be >= 1, got {workers}")

    window_blocks = required_window_blocks(h)
    if max_blocks < window_blocks:
        raise ValueError(
            f"max_blocks must be >= {window_blocks} for H={h}, got {max_blocks}"
        )
    if batch_blocks <= 0:
        raise ValueError(f"batch_blocks must be >= 1, got {batch_blocks}")

    point_start = time.perf_counter()
    devices = parse_device_pool(device, device_pool)
    worker_count = max(1, int(workers))
    warmup_blocks, base_measure_blocks, discard_blocks = resolve_mc_phase_blocks(
        h=h,
        mc_warmup_blocks=mc_warmup_blocks,
        mc_measure_blocks=mc_measure_blocks,
    )
    total_blocks = 0
    emitted_blocks = 0
    warmup_blocks_total = 0
    discard_blocks_total = 0
    dropped_measurement_blocks = 0
    flushed_blocks = 0
    total_bits = 0
    input_total_bits = 0
    pre_fec_errors = 0
    post_fec_errors = 0
    codec_init_sec = 0.0
    tx_gen_sec = 0.0
    channel_sec = 0.0
    decode_sec = 0.0
    flush_sec = 0.0
    batch_elapsed_sec = 0.0
    stop_reason = "max_blocks_reached"
    chunk_index = 0

    def schedule_payload(measure_blocks: int) -> dict[str, object]:
        nonlocal chunk_index
        payload = {
            "snr_db": float(snr_db),
            "batch_blocks": int(batch_blocks),
            "warmup_blocks": int(warmup_blocks),
            "measure_blocks": int(measure_blocks),
            "discard_blocks": int(discard_blocks),
            "discard_flush": bool(mc_discard_flush),
            "target_post_ber": float(target_post_ber),
            "h": int(h),
            "seed": int(seed + chunk_index),
            "device": devices[chunk_index % len(devices)],
            "bch_backend": str(bch_backend),
            "codec_mode": str(codec_mode),
        }
        chunk_index += 1
        return payload

    def chunk_input_budget(measure_blocks: int) -> int:
        return warmup_blocks + measure_blocks + discard_blocks

    def next_measure_blocks() -> int:
        remaining_input_budget = max_blocks - total_blocks
        max_measure_fit = remaining_input_budget - warmup_blocks - discard_blocks
        if max_measure_fit <= 0:
            return 0
        errors_remaining = max(0, min_post_errors - post_fec_errors)
        if errors_remaining == 0:
            return 0
        measure_blocks = min(base_measure_blocks, max_measure_fit)
        if total_bits > 0 and post_fec_errors > 0:
            bits_per_error = max(1.0, total_bits / post_fec_errors)
            target_bits = errors_remaining * bits_per_error * 1.25
            adaptive_blocks = int(np.ceil(target_bits / 4096.0))
            measure_blocks = min(measure_blocks, max(256, adaptive_blocks))
        return max(0, int(measure_blocks))

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_map: dict[object, dict[str, object]] = {}

        while len(future_map) < worker_count:
            measure_blocks = next_measure_blocks()
            if measure_blocks <= 0:
                break
            payload = schedule_payload(measure_blocks)
            future = executor.submit(simulate_mc_chunk_worker, payload)
            future_map[future] = payload

        while future_map:
            done, _ = wait(list(future_map.keys()), return_when=FIRST_COMPLETED)
            for future in done:
                _payload = future_map.pop(future)
                chunk = future.result()
                total_blocks += int(chunk["blocks"])
                emitted_blocks += int(chunk["emitted_blocks"])
                warmup_blocks_total += int(chunk.get("warmup_blocks", 0))
                discard_blocks_total += int(chunk.get("discard_blocks", 0))
                dropped_measurement_blocks += int(chunk.get("dropped_measurement_blocks", 0))
                flushed_blocks += int(chunk["flush_blocks"])
                total_bits += int(chunk["total_bits"])
                input_total_bits += int(chunk.get("input_total_bits", chunk["total_bits"]))
                pre_fec_errors += int(chunk["pre_fec_errors"])
                post_fec_errors += int(chunk["post_fec_errors"])
                codec_init_sec += float(chunk["codec_init_sec"])
                tx_gen_sec += float(chunk["tx_gen_sec"])
                channel_sec += float(chunk["channel_sec"])
                decode_sec += float(chunk["decode_sec"])
                flush_sec += float(chunk["flush_sec"])
                batch_elapsed_sec += float(chunk["chunk_elapsed_sec"])
                if point_progress is not None:
                    point_progress.update(int(chunk["blocks"]))
            if post_fec_errors >= min_post_errors:
                stop_reason = "target_errors_reached"
                break
            while len(future_map) < worker_count:
                measure_blocks = next_measure_blocks()
                if measure_blocks <= 0:
                    break
                payload = schedule_payload(measure_blocks)
                future = executor.submit(simulate_mc_chunk_worker, payload)
                future_map[future] = payload

    pre_fec_ber = pre_fec_errors / total_bits if total_bits else 0.0
    post_fec_ber = post_fec_errors / total_bits if total_bits else 0.0
    elapsed_sec = time.perf_counter() - point_start
    avg_sec_per_input_block = elapsed_sec / total_blocks if total_blocks else 0.0
    measured_bits_per_sec = total_bits / elapsed_sec if elapsed_sec else 0.0
    input_bits_per_sec = input_total_bits / elapsed_sec if elapsed_sec else 0.0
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
        "measurement_blocks": int(emitted_blocks),
        "warmup_blocks_total": int(warmup_blocks_total),
        "discard_blocks_total": int(discard_blocks_total),
        "dropped_measurement_blocks": int(dropped_measurement_blocks),
        "flush_blocks": int(flushed_blocks),
        "total_bits": int(total_bits),
        "input_total_bits": int(input_total_bits),
        "pre_fec_errors": int(pre_fec_errors),
        "post_fec_errors": int(post_fec_errors),
        "pre_fec_ber": float(pre_fec_ber),
        "post_fec_ber": float(post_fec_ber),
        "elapsed_sec": float(elapsed_sec),
        "avg_sec_per_input_block_3552bits": float(avg_sec_per_input_block),
        "measurement_bits_per_sec": float(measured_bits_per_sec),
        "input_bits_per_sec": float(input_bits_per_sec),
        "codec_init_sec": float(codec_init_sec),
        "tx_gen_sec": float(tx_gen_sec),
        "channel_sec": float(channel_sec),
        "decode_sec": float(decode_sec),
        "flush_sec": float(flush_sec),
        "batch_elapsed_sec": float(batch_elapsed_sec),
        "target_post_ber": float(target_post_ber),
        "min_post_errors": int(min_post_errors),
        "codec_mode": str(codec_mode),
        "stop_reason": stop_reason,
    }


def simulate_snr_point(
    snr_db: float,
    batch_blocks: int,
    max_blocks: int,
    min_post_errors: int,
    target_post_ber: float,
    h: int = 1,
    seed: int = 42,
    device: str = "cpu",
    bch_backend: str = "syndrome_lut",
    codec_mode: str = "serial",
    parallel_mode: str = "serial",
    workers: int = 1,
    device_pool: str = "",
    mc_warmup_blocks: int = 0,
    mc_measure_blocks: int = 0,
    mc_discard_flush: bool = True,
    initial_runtime_state: dict[str, object] | None = None,
    progress_callback=None,
    point_progress=None,
) -> dict[str, int | float | str]:
    if parallel_mode == "mc":
        if initial_runtime_state is not None:
            raise ValueError("MC parallel mode does not support resuming an in-flight SNR point.")
        return _simulate_snr_point_mc(
            snr_db=snr_db,
            batch_blocks=batch_blocks,
            max_blocks=max_blocks,
            min_post_errors=min_post_errors,
            target_post_ber=target_post_ber,
            h=h,
            seed=seed,
            device=device,
            bch_backend=bch_backend,
            codec_mode=codec_mode,
            workers=workers,
            device_pool=device_pool,
            mc_warmup_blocks=mc_warmup_blocks,
            mc_measure_blocks=mc_measure_blocks,
            mc_discard_flush=mc_discard_flush,
            point_progress=point_progress,
        )
    return _simulate_snr_point_serial(
        snr_db=snr_db,
        batch_blocks=batch_blocks,
        max_blocks=max_blocks,
        min_post_errors=min_post_errors,
        target_post_ber=target_post_ber,
        h=h,
        seed=seed,
        device=device,
        bch_backend=bch_backend,
        codec_mode=codec_mode,
        initial_runtime_state=initial_runtime_state,
        progress_callback=progress_callback,
        point_progress=point_progress,
    )


def write_csv(rows: list[dict[str, int | float | str]], out_path: Path) -> None:
    if not rows:
        raise ValueError("rows must not be empty")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(rows: list[dict[str, int | float | str]], out_path: Path, metadata: dict[str, object]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "results": rows}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def format_snr_slug(snr_db: float) -> str:
    return str(snr_db).replace("-", "m").replace(".", "p")


def write_single_snr_result(
    row: dict[str, int | float | str],
    output_dir: Path,
    metadata: dict[str, object],
) -> tuple[Path, Path]:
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
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    suffix = f"_{tag}" if tag else ""
    return base_dir / f"{timestamp}{suffix}"


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--bch-backend", type=str, default="syndrome_lut", choices=["syndrome_lut", "galois"])
    parser.add_argument("--parallel-mode", type=str, default="serial", choices=["serial", "snr", "batched", "mc"])
    parser.add_argument("--codec-mode", type=str, default="serial", choices=["serial", "batched"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device-pool", type=str, default="")
    parser.add_argument("--mc-warmup-blocks", type=int, default=0)
    parser.add_argument("--mc-measure-blocks", type=int, default=0)
    parser.add_argument("--mc-discard-flush", dest="mc_discard_flush", action="store_true")
    parser.add_argument("--no-mc-discard-flush", dest="mc_discard_flush", action="store_false")
    parser.add_argument("--output-dir", type=str, default="results/fig3_baseline")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-dir", type=str, default="")
    parser.add_argument("--progress", dest="progress", action="store_true")
    parser.add_argument("--no-progress", dest="progress", action="store_false")
    parser.add_argument("--plot", dest="plot", action="store_true")
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.set_defaults(plot=True, progress=True, mc_discard_flush=True)
    return parser.parse_args()


def run_sweep(
    args: argparse.Namespace,
    output_dir: Path | None = None,
) -> list[dict[str, int | float | str]]:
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
    parallel_mode = getattr(args, "parallel_mode", "serial")
    codec_mode = resolve_codec_mode(args)

    rows: list[dict[str, int | float | str]] = []
    resume_current_point = None
    start_index = 0

    if getattr(args, "resume", False):
        checkpoint = load_checkpoint(checkpoint_path)
        validate_resume_metadata(checkpoint["metadata"], metadata)
        rows = list(checkpoint.get("completed_results", []))
        if parallel_mode == "snr":
            resume_current_point = None
            start_index = 0
        elif parallel_mode == "mc":
            resume_current_point = None
            start_index = int(checkpoint.get("next_snr_index", len(rows)))
        else:
            resume_current_point = checkpoint.get("current_point")
            start_index = int(checkpoint.get("next_snr_index", len(rows)))

    print("\n=== Fig. 3 Baseline Reproduction ===")
    print(
        f"H={args.h}, target_post_ber={args.target_post_ber:.1e}, "
        f"min_post_errors={args.min_post_errors}, max_blocks={args.max_blocks}, "
        f"batch_blocks={args.batch_blocks}, seed={args.seed}, device={args.device}, "
        f"bch_backend={getattr(args, 'bch_backend', 'syndrome_lut')}, "
        f"parallel_mode={parallel_mode}, codec_mode={codec_mode}, "
        f"workers={int(getattr(args, 'workers', 1))}"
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
    def print_row(row: dict[str, int | float | str]) -> None:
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
        print(f"{'':>48}init/tx/ch/dec/fl  {timing_summary:<48}")

    if parallel_mode == "snr":
        completed_map = {round(float(row["snr_db"]), 10): row for row in rows}
        if completed_map:
            outer_progress.update(len(completed_map))

        workers = max(1, int(getattr(args, "workers", 1)))
        devices = parse_device_pool(getattr(args, "device", "cpu"), getattr(args, "device_pool", ""))
        pending_payloads: list[dict[str, object]] = []
        for idx, snr_db in enumerate(snr_list):
            key = round(float(snr_db), 10)
            if key in completed_map:
                continue
            pending_payloads.append(
                {
                    "snr_index": idx,
                    "snr_db": float(snr_db),
                    "batch_blocks": int(args.batch_blocks),
                    "max_blocks": int(args.max_blocks),
                    "min_post_errors": int(args.min_post_errors),
                    "target_post_ber": float(args.target_post_ber),
                    "h": int(args.h),
                    "seed": int(args.seed + idx),
                    "device": devices[idx % len(devices)],
                    "bch_backend": str(getattr(args, "bch_backend", "syndrome_lut")),
                    "codec_mode": codec_mode,
                }
            )

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(simulate_snr_point_worker, payload) for payload in pending_payloads]
            for future in as_completed(futures):
                result = future.result()
                row = result["row"]
                completed_map[round(float(row["snr_db"]), 10)] = row
                rows = [completed_map[round(float(snr), 10)] for snr in snr_list if round(float(snr), 10) in completed_map]
                write_csv(rows, csv_path)
                write_json(rows, json_path, metadata=vars(args))
                write_single_snr_result(row=row, output_dir=output_dir, metadata=vars(args))
                write_checkpoint(
                    checkpoint_path=checkpoint_path,
                    metadata=metadata,
                    completed_results=rows,
                    current_point=None,
                    next_snr_index=len(rows),
                )
                outer_progress.update(1)
                print_row(row)

        outer_progress.close()
        return [completed_map[round(float(snr), 10)] for snr in snr_list]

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
            device=getattr(args, "device", "cpu"),
            bch_backend=getattr(args, "bch_backend", "syndrome_lut"),
            codec_mode=codec_mode,
            parallel_mode=parallel_mode,
            workers=int(getattr(args, "workers", 1)),
            device_pool=getattr(args, "device_pool", ""),
            mc_warmup_blocks=int(getattr(args, "mc_warmup_blocks", 0)),
            mc_measure_blocks=int(getattr(args, "mc_measure_blocks", 0)),
            mc_discard_flush=bool(getattr(args, "mc_discard_flush", True)),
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
        print_row(row)

    outer_progress.close()
    return rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.resume_dir) if args.resume else build_run_output_dir(Path(args.output_dir), args.tag)
    rows = run_sweep(args, output_dir=output_dir)
    if rows:
        write_csv(rows, output_dir / "fig3_baseline.csv")
        write_json(rows, output_dir / "fig3_baseline.json", metadata=vars(args))
        if args.plot:
            write_plot(rows, output_dir / "fig3_baseline.png")


if __name__ == "__main__":
    main()
