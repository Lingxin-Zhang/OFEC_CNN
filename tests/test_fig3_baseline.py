from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_build_plot_ticks_matches_requested_axes() -> None:
    """验证绘图会使用固定的横纵轴刻度配置。"""
    from scripts.reproduce_fig3_baseline import build_plot_ticks

    xticks, yticks = build_plot_ticks()

    assert xticks == [13.5, 13.6, 13.7, 13.8, 13.9, 14.0, 14.1, 14.2, 14.3, 14.4, 14.5, 14.6, 14.7, 14.8, 14.9, 15.0]
    assert yticks == [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]


def test_expand_snr_spec_supports_dense_range() -> None:
    """验证脚本能从范围参数生成13.5到15.0步长0.1dB的密集SNR列表。"""
    from scripts.reproduce_fig3_baseline import expand_snr_spec

    snr_list = expand_snr_spec(snr_list_text="", snr_min=13.5, snr_max=15.0, snr_step=0.1)

    assert snr_list[0] == pytest.approx(13.5)
    assert snr_list[-1] == pytest.approx(15.0)
    assert len(snr_list) == 16
    assert snr_list[5] == pytest.approx(14.0)


def test_build_run_output_dir_uses_timestamp_tag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """验证默认输出目录会带时间标签，避免不同批次结果互相覆盖。"""
    import scripts.reproduce_fig3_baseline as mod

    class FakeNow:
        def strftime(self, fmt: str) -> str:
            assert fmt == "%Y%m%d_%H%M"
            return "20260318_1646"

    class FakeDateTime:
        @staticmethod
        def now() -> FakeNow:
            return FakeNow()

    monkeypatch.setattr(mod, "datetime", FakeDateTime)

    out_dir = mod.build_run_output_dir(tmp_path / "fig3_baseline", "")

    assert out_dir == tmp_path / "fig3_baseline" / "20260318_1646"


def test_simulate_snr_point_returns_valid_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证单个 SNR 点聚合后会返回完整统计量与耗时字段。"""
    import scripts.reproduce_fig3_baseline as mod

    def fake_simulate_batch(*, encoder, decoder, snr_db, num_blocks, rng, tx_queue):
        return {
            "blocks": num_blocks,
            "emitted_blocks": num_blocks,
            "total_bits": num_blocks * 4096,
            "pre_fec_errors": num_blocks * 10,
            "post_fec_errors": num_blocks * 2,
            "tx_gen_sec": 0.1 * num_blocks,
            "channel_sec": 0.2 * num_blocks,
            "decode_sec": 0.3 * num_blocks,
            "batch_elapsed_sec": 0.6 * num_blocks,
        }

    class FakeClock:
        def __init__(self) -> None:
            self.now = 100.0

        def __call__(self) -> float:
            self.now += 1.0
            return self.now

    monkeypatch.setattr(mod, "simulate_batch", fake_simulate_batch)
    monkeypatch.setattr(
        mod,
        "create_codec_context",
        lambda h: (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue: {
            "flush_post_fec_errors": 0,
            "flush_blocks": 0,
            "flush_sec": 0.5,
        },
    )
    monkeypatch.setattr(mod.time, "perf_counter", FakeClock())

    result = mod.simulate_snr_point(
        snr_db=14.0,
        batch_blocks=4,
        max_blocks=11,
        min_post_errors=8,
        target_post_ber=1e-5,
        h=1,
        seed=123,
    )

    assert result["snr_db"] == pytest.approx(14.0)
    assert result["h"] == 1
    assert result["total_bits"] > 0
    assert result["total_blocks"] > 0
    assert result["pre_fec_errors"] >= 0
    assert result["post_fec_errors"] >= 0
    assert result["pre_fec_ber"] >= 0.0
    assert result["post_fec_ber"] >= 0.0
    assert result["stop_reason"] in {"target_errors_reached", "max_blocks_reached"}
    assert result["elapsed_sec"] == pytest.approx(3.0)
    assert result["avg_sec_per_input_block_3552bits"] == pytest.approx(3.0 / 4.0)
    assert result["window_blocks"] == 11
    assert result["emitted_blocks"] == 4
    assert result["codec_init_sec"] == pytest.approx(1.0)
    assert result["tx_gen_sec"] == pytest.approx(0.4)
    assert result["channel_sec"] == pytest.approx(0.8)
    assert result["decode_sec"] == pytest.approx(1.2)
    assert result["flush_sec"] == pytest.approx(0.5)
    assert result["batch_elapsed_sec"] == pytest.approx(2.4)


def test_simulate_snr_point_raises_on_alignment_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证当 emitted_blocks 与最终 flush 后总块数不一致时会主动报错。"""
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(
        mod,
        "simulate_batch",
        lambda **kwargs: {
            "blocks": 4,
            "emitted_blocks": 1,
            "total_bits": 4 * 4096,
            "pre_fec_errors": 10,
            "post_fec_errors": 5,
            "tx_gen_sec": 0.1,
            "channel_sec": 0.2,
            "decode_sec": 0.3,
            "batch_elapsed_sec": 0.6,
        },
    )
    monkeypatch.setattr(
        mod,
        "create_codec_context",
        lambda h: (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue: {
            "flush_post_fec_errors": 0,
            "flush_blocks": 0,
            "flush_sec": 0.1,
        },
    )

    with pytest.raises(RuntimeError, match="Alignment mismatch"):
        mod.simulate_snr_point(
            snr_db=14.0,
            batch_blocks=4,
            max_blocks=11,
            min_post_errors=1,
            target_post_ber=1e-5,
            h=1,
            seed=1,
        )


def test_write_plot_creates_png(tmp_path: Path) -> None:
    """验证画图函数能根据结果表写出 PNG 文件。"""
    from scripts.reproduce_fig3_baseline import write_plot

    rows = [
        {"snr_db": 13.5, "pre_fec_ber": 1e-2, "post_fec_ber": 2e-2},
        {"snr_db": 14.0, "pre_fec_ber": 8e-3, "post_fec_ber": 5e-3},
    ]
    out_path = tmp_path / "fig3.png"

    write_plot(rows, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_checkpoint_round_trip_persists_completed_and_current_point(tmp_path: Path) -> None:
    """校验 checkpoint 能正确保存并恢复已完成点和当前点累计状态。"""
    from scripts.reproduce_fig3_baseline import load_checkpoint, write_checkpoint

    checkpoint_path = tmp_path / "checkpoint.json"
    metadata = {"h": 1, "min_post_errors": 200}
    completed_results = [{"snr_db": 13.5, "post_fec_ber": 1e-2}]
    current_point = {"snr_db": 14.0, "total_blocks": 24, "post_fec_errors": 12}

    write_checkpoint(
        checkpoint_path=checkpoint_path,
        metadata=metadata,
        completed_results=completed_results,
        current_point=current_point,
        next_snr_index=1,
    )
    payload = load_checkpoint(checkpoint_path)

    assert payload["metadata"] == metadata
    assert payload["completed_results"] == completed_results
    assert payload["current_point"] == current_point
    assert payload["next_snr_index"] == 1


def test_validate_resume_metadata_rejects_mismatch() -> None:
    """校验 resume 时参数不一致会明确报错，避免把不同实验混到一起。"""
    from scripts.reproduce_fig3_baseline import validate_resume_metadata

    checkpoint_metadata = {"h": 1, "min_post_errors": 200, "max_blocks": 5000}
    current_metadata = {"h": 1, "min_post_errors": 500, "max_blocks": 5000}

    with pytest.raises(ValueError, match="Resume metadata mismatch"):
        validate_resume_metadata(checkpoint_metadata, current_metadata)


def test_run_sweep_resume_skips_completed_points(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """校验 resume 会跳过已完成 SNR 点，只继续后续未完成点。"""
    import scripts.reproduce_fig3_baseline as mod

    checkpoint_dir = tmp_path / "resume_run"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "checkpoint.json"
    checkpoint_path.write_text(
        json.dumps(
            {
                "metadata": {
                    "snr_list": "",
                    "snr_min": 13.5,
                    "snr_max": 13.6,
                    "snr_step": 0.1,
                    "h": 1,
                    "target_post_ber": 1e-5,
                    "min_post_errors": 200,
                    "max_blocks": 5000,
                    "batch_blocks": 4,
                    "seed": 42,
                },
                "completed_results": [{"snr_db": 13.5, "post_fec_ber": 0.01}],
                "current_point": None,
                "next_snr_index": 1,
            }
        ),
        encoding="utf-8",
    )

    calls: list[float] = []

    def fake_simulate_snr_point(**kwargs):
        calls.append(kwargs["snr_db"])
        return {
            "snr_db": kwargs["snr_db"],
            "post_fec_ber": 0.005,
            "pre_fec_ber": 0.01,
            "total_blocks": 20,
            "elapsed_sec": 1.0,
            "avg_sec_per_input_block_3552bits": 0.05,
            "codec_init_sec": 0.1,
            "tx_gen_sec": 0.2,
            "channel_sec": 0.1,
            "decode_sec": 0.5,
            "flush_sec": 0.1,
            "stop_reason": "target_errors_reached",
        }

    monkeypatch.setattr(mod, "simulate_snr_point", fake_simulate_snr_point)
    monkeypatch.setattr(mod, "write_csv", lambda rows, out_path: None)
    monkeypatch.setattr(mod, "write_json", lambda rows, out_path, metadata: None)
    monkeypatch.setattr(mod, "write_checkpoint", lambda **kwargs: None)

    args = mod.parse_args.__wrapped__ if hasattr(mod.parse_args, "__wrapped__") else None
    class Args:
        snr_list = ""
        snr_min = 13.5
        snr_max = 13.6
        snr_step = 0.1
        h = 1
        target_post_ber = 1e-5
        min_post_errors = 200
        max_blocks = 5000
        batch_blocks = 4
        seed = 42
        output_dir = str(checkpoint_dir)
        tag = ""
        plot = False
        resume = True
        resume_dir = str(checkpoint_dir)

    rows = mod.run_sweep(Args())

    assert calls == [13.6]
    assert [row["snr_db"] for row in rows] == [13.5, 13.6]
