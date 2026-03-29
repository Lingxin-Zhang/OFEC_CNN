from __future__ import annotations

import itertools
import json
import shutil
import sys
from collections import deque
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

_LOCAL_TMP_COUNTER = itertools.count()


@pytest.fixture
def tmp_path() -> Path:
    path = (Path(".pytest_local_tmp") / f"case_{next(_LOCAL_TMP_COUNTER)}").resolve()
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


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


def test_ensure_project_root_on_sys_path_adds_repo_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """校验直接按脚本路径运行时，会把项目根目录加入 sys.path。"""
    import scripts.reproduce_fig3_baseline as mod

    repo_root = tmp_path / "repo"
    scripts_dir = repo_root / "scripts"
    package_dir = repo_root / "ofec"
    scripts_dir.mkdir(parents=True)
    package_dir.mkdir(parents=True)
    script_path = scripts_dir / "reproduce_fig3_baseline.py"
    script_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "path", [str(scripts_dir)])

    mod.ensure_project_root_on_sys_path(script_path)

    assert str(repo_root.resolve()) in sys.path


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

    def fake_simulate_batch(
        *,
        encoder,
        decoder,
        snr_db,
        num_blocks,
        rng,
        tx_queue,
        pre_fec_queue,
        device="cpu",
        block_progress_callback=None,
    ):
        return {
            "blocks": num_blocks,
            "emitted_blocks": num_blocks,
            "measurement_bits": num_blocks * 4096,
            "input_total_bits": num_blocks * 4096,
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
        lambda h, bch_backend="syndrome_lut": (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue, pre_fec_queue: {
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
    assert result["measurement_bits_per_sec"] == pytest.approx(result["total_bits"] / result["elapsed_sec"])
    assert result["input_bits_per_sec"] == pytest.approx(result["input_total_bits"] / result["elapsed_sec"])


def test_simulate_batch_counts_only_measurement_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """只统计进入主解码测量区后真正 emitted 的块，warmup 输入块不计入 BER。"""
    import scripts.reproduce_fig3_baseline as mod

    tx_blocks = [
        np.array([0, 0, 0, 0], dtype=np.int32),
        np.array([1, 1, 1, 1], dtype=np.int32),
        np.array([0, 1, 0, 1], dtype=np.int32),
    ]
    rx_blocks = [
        np.array([1, 0, 0, 0], dtype=np.int32),
        np.array([1, 0, 1, 1], dtype=np.int32),
        np.array([0, 1, 1, 1], dtype=np.int32),
    ]

    class FakeDecoder:
        def __init__(self) -> None:
            self.calls = 0

        def push_received_output_block(self, rx_block):
            self.calls += 1
            if self.calls < 3:
                return SimpleNamespace(window_ready=False, output_block=None)
            return SimpleNamespace(window_ready=True, output_block=np.array([0, 0, 1, 0], dtype=np.int32))

    monkeypatch.setattr(mod, "build_tx_blocks", lambda encoder, num_blocks, rng: [block.copy() for block in tx_blocks[:num_blocks]])
    monkeypatch.setattr(mod, "pass_through_channel", lambda blocks, snr_db, rng, device="cpu": [block.copy() for block in rx_blocks[: len(blocks)]])

    result = mod.simulate_batch(
        encoder=object(),
        decoder=FakeDecoder(),
        snr_db=14.0,
        num_blocks=3,
        rng=np.random.default_rng(0),
        tx_queue=deque(),
        pre_fec_queue=deque(),
        device="cpu",
    )

    assert result["blocks"] == 3
    assert result["emitted_blocks"] == 1
    assert result["measurement_bits"] == 4
    assert result["input_total_bits"] == 12
    assert result["pre_fec_errors"] == 1
    assert result["post_fec_errors"] == 1


def test_simulate_snr_point_excludes_flush_from_ber_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    """flush 只保留计数和耗时，不把 flush 区块误码计入 BER。"""
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(
        mod,
        "simulate_batch",
        lambda **kwargs: {
            "blocks": 11,
            "emitted_blocks": 1,
            "measurement_bits": 4096,
            "input_total_bits": 11 * 4096,
            "pre_fec_errors": 12,
            "post_fec_errors": 3,
            "tx_gen_sec": 0.1,
            "channel_sec": 0.2,
            "decode_sec": 0.3,
            "batch_elapsed_sec": 0.6,
        },
    )
    monkeypatch.setattr(
        mod,
        "create_codec_context",
        lambda h, bch_backend="syndrome_lut": (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue, pre_fec_queue: {
            "flush_post_fec_errors": 99,
            "flush_blocks": 10,
            "flush_sec": 0.5,
        },
    )

    result = mod.simulate_snr_point(
        snr_db=14.0,
        batch_blocks=11,
        max_blocks=11,
        min_post_errors=999,
        target_post_ber=1e-5,
        h=1,
        seed=123,
    )

    assert result["emitted_blocks"] == 1
    assert result["flush_blocks"] == 10
    assert result["total_bits"] == 4096
    assert result["input_total_bits"] == 11 * 4096
    assert result["pre_fec_errors"] == 12
    assert result["post_fec_errors"] == 3
    assert result["pre_fec_ber"] == pytest.approx(12 / 4096)
    assert result["post_fec_ber"] == pytest.approx(3 / 4096)


def test_simulate_snr_point_raises_on_alignment_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证当 emitted_blocks 与最终 flush 后总块数不一致时会主动报错。"""
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(
        mod,
        "simulate_batch",
        lambda **kwargs: {
            "blocks": 4,
            "emitted_blocks": 1,
            "measurement_bits": 4 * 4096,
            "input_total_bits": 4 * 4096,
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
        lambda h, bch_backend="syndrome_lut": (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue, pre_fec_queue: {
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


def test_simulate_snr_point_does_not_stop_early_on_target_post_ber(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 target_post_ber 不再触发提前停止，停止只由错误数和块数上限决定。"""
    import scripts.reproduce_fig3_baseline as mod

    calls = {"count": 0}

    def fake_simulate_batch(
        *,
        encoder,
        decoder,
        snr_db,
        num_blocks,
        rng,
        tx_queue,
        pre_fec_queue,
        device="cpu",
        block_progress_callback=None,
    ):
        calls["count"] += 1
        return {
            "blocks": num_blocks,
            "emitted_blocks": num_blocks,
            "measurement_bits": num_blocks * 4096,
            "input_total_bits": num_blocks * 4096,
            "pre_fec_errors": 0,
            "post_fec_errors": 0,
            "tx_gen_sec": 0.1,
            "channel_sec": 0.2,
            "decode_sec": 0.3,
            "batch_elapsed_sec": 0.6,
        }

    monkeypatch.setattr(mod, "simulate_batch", fake_simulate_batch)
    monkeypatch.setattr(
        mod,
        "create_codec_context",
        lambda h, bch_backend="syndrome_lut": (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue, pre_fec_queue: {
            "flush_post_fec_errors": 0,
            "flush_blocks": 0,
            "flush_sec": 0.1,
        },
    )

    result = mod.simulate_snr_point(
        snr_db=14.0,
        batch_blocks=4,
        max_blocks=11,
        min_post_errors=999,
        target_post_ber=1e-2,
        h=1,
        seed=1,
    )

    assert result["total_blocks"] == 11
    assert result["stop_reason"] == "max_blocks_reached"
    assert calls["count"] == 3


def test_write_plot_creates_png(tmp_path: Path) -> None:
    """验证画图函数能根据结果表写出 PNG 文件。"""
    pytest.importorskip("matplotlib")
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
                "version": 2,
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
                    "device": "cpu",
                    "bch_backend": "syndrome_lut",
                    "parallel_mode": "serial",
                    "codec_mode": "serial",
                    "workers": 1,
                    "device_pool": "",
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
        progress = False
        device = "cpu"
        bch_backend = "syndrome_lut"
        parallel_mode = "serial"
        codec_mode = "serial"
        workers = 1
        device_pool = ""

    rows = mod.run_sweep(Args())

    assert calls == [13.6]
    assert [row["snr_db"] for row in rows] == [13.5, 13.6]


def test_write_single_snr_result_creates_per_snr_files(tmp_path: Path) -> None:
    """校验每个 SNR 点完成后会单独写出一份 csv/json，便于中断后直接查看。"""
    from scripts.reproduce_fig3_baseline import write_single_snr_result

    row = {
        "snr_db": 13.5,
        "pre_fec_ber": 1e-2,
        "post_fec_ber": 5e-3,
        "total_blocks": 20,
    }
    metadata = {"h": 1, "min_post_errors": 200}

    csv_path, json_path = write_single_snr_result(row=row, output_dir=tmp_path, metadata=metadata)

    assert csv_path.exists()
    assert json_path.exists()
    assert "13p5" in csv_path.name
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["metadata"] == metadata
    assert payload["results"] == [row]


def test_simulate_snr_point_reports_batch_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验单个 SNR 点在批次推进时会更新内部进度条。"""
    import scripts.reproduce_fig3_baseline as mod

    class FakeProgress:
        def __init__(self) -> None:
            self.updates: list[int] = []
            self.closed = False

        def update(self, value: int) -> None:
            self.updates.append(value)

        def close(self) -> None:
            self.closed = True

    progress = FakeProgress()

    monkeypatch.setattr(
        mod,
        "simulate_batch",
        lambda **kwargs: (
            [kwargs["block_progress_callback"](1) for _ in range(4)]
            if kwargs.get("block_progress_callback") is not None
            else None,
            {
                "blocks": 4,
                "emitted_blocks": 4,
                "measurement_bits": 4 * 4096,
                "input_total_bits": 4 * 4096,
                "pre_fec_errors": 40,
                "post_fec_errors": 10,
                "tx_gen_sec": 0.1,
                "channel_sec": 0.2,
                "decode_sec": 0.3,
                "batch_elapsed_sec": 0.6,
            },
        )[1],
    )
    monkeypatch.setattr(
        mod,
        "create_codec_context",
        lambda h, bch_backend="syndrome_lut": (object(), object(), object(), object()),
    )
    monkeypatch.setattr(
        mod,
        "flush_decoder",
        lambda decoder, tx_queue, pre_fec_queue: {
            "flush_post_fec_errors": 0,
            "flush_blocks": 0,
            "flush_sec": 0.1,
        },
    )

    mod.simulate_snr_point(
        snr_db=14.0,
        batch_blocks=4,
        max_blocks=11,
        min_post_errors=8,
        target_post_ber=1e-5,
        h=1,
        seed=123,
        point_progress=progress,
    )

    assert progress.updates == [1, 1, 1, 1]
    assert progress.closed is True


def test_run_sweep_creates_outer_progress_and_per_snr_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """校验主循环会创建外层 SNR 进度条，并在每个点结束后落盘单点结果。"""
    import scripts.reproduce_fig3_baseline as mod

    created_progress: list[dict[str, object]] = []

    class FakeProgress:
        def __init__(self, total: int, desc: str, position: int, leave: bool) -> None:
            self.total = total
            self.desc = desc
            self.position = position
            self.leave = leave
            self.updates: list[int] = []

        def update(self, value: int) -> None:
            self.updates.append(value)

        def close(self) -> None:
            return None

    def fake_create_progress(*, total: int, desc: str, position: int, leave: bool, enabled: bool):
        created_progress.append(
            {
                "total": total,
                "desc": desc,
                "position": position,
                "leave": leave,
                "enabled": enabled,
            }
        )
        return FakeProgress(total=total, desc=desc, position=position, leave=leave)

    monkeypatch.setattr(mod, "create_progress", fake_create_progress)
    monkeypatch.setattr(
        mod,
        "simulate_snr_point",
        lambda **kwargs: {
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
        },
    )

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
        output_dir = str(tmp_path)
        tag = ""
        plot = False
        resume = False
        resume_dir = ""
        progress = True
        device = "cpu"
        bch_backend = "syndrome_lut"
        parallel_mode = "serial"
        codec_mode = "serial"
        workers = 1
        device_pool = ""

    rows = mod.run_sweep(Args(), output_dir=tmp_path)

    assert len(rows) == 2
    assert created_progress[0]["total"] == 2
    assert "SNR" in str(created_progress[0]["desc"])
    per_snr_dir = tmp_path / "per_snr"
    assert (per_snr_dir / "snr_13p5.csv").exists()
    assert (per_snr_dir / "snr_13p6.json").exists()


def test_parse_args_supports_device_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--device` 应被脚本识别，并默认保留在 CPU 参考路径。"""
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(sys, "argv", ["reproduce_fig3_baseline.py", "--device", "cpu"])
    args = mod.parse_args()

    assert args.device == "cpu"


def test_parse_args_supports_bch_backend_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--bch-backend` 应支持显式选择快速或参考后端。"""
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(
        sys,
        "argv",
        ["reproduce_fig3_baseline.py", "--bch-backend", "galois"],
    )
    args = mod.parse_args()

    assert args.bch_backend == "galois"


def test_parse_args_supports_parallel_and_codec_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """新增并行与 codec 执行模式参数应能被正确解析。"""
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reproduce_fig3_baseline.py",
            "--parallel-mode",
            "snr",
            "--codec-mode",
            "batched",
            "--workers",
            "3",
            "--device-pool",
            "cpu,cuda:0",
        ],
    )
    args = mod.parse_args()

    assert args.parallel_mode == "snr"
    assert args.codec_mode == "batched"
    assert args.workers == 3
    assert args.device_pool == "cpu,cuda:0"


def test_parse_args_supports_mc_chunk_options(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.reproduce_fig3_baseline as mod

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reproduce_fig3_baseline.py",
            "--parallel-mode",
            "mc",
            "--mc-warmup-blocks",
            "303",
            "--mc-measure-blocks",
            "4096",
            "--no-mc-discard-flush",
        ],
    )
    args = mod.parse_args()

    assert args.parallel_mode == "mc"
    assert args.mc_warmup_blocks == 303
    assert args.mc_measure_blocks == 4096
    assert args.mc_discard_flush is False


def old_test_mc_chunk_budget_respects_window_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    """H=10 且 batch_blocks 较小时，mc chunk 预算不应直接退化成 16。"""
    import scripts.reproduce_fig3_baseline as mod

    submitted: list[dict[str, object]] = []

    class FakeFuture:
        def __init__(self, value):
            self._value = value

        def result(self):
            return self._value

    class FakeExecutor:
        def __init__(self, max_workers: int):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, payload):
            submitted.append(payload)
            return FakeFuture(fn(payload))

    def fake_as_completed(futures):
        return list(futures)

    def fake_chunk_worker(payload: dict[str, object]):
        blocks = int(payload["measure_blocks"])
        return {
            "blocks": blocks,
            "emitted_blocks": blocks,
            "measurement_blocks": blocks,
            "flush_blocks": 0,
            "total_bits": blocks * 4096,
            "input_total_bits": blocks * 4096,
            "pre_fec_errors": blocks,
            "post_fec_errors": blocks,
            "codec_init_sec": 0.0,
            "tx_gen_sec": 0.0,
            "channel_sec": 0.0,
            "decode_sec": 0.0,
            "flush_sec": 0.0,
            "chunk_elapsed_sec": 0.0,
        }

    monkeypatch.setattr(mod, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(mod, "as_completed", fake_as_completed)
    monkeypatch.setattr(mod, "simulate_mc_chunk_worker", fake_chunk_worker)

    row = mod.simulate_snr_point(
        snr_db=13.9,
        batch_blocks=16,
        max_blocks=240,
        min_post_errors=100,
        target_post_ber=1e-5,
        h=10,
        seed=42,
        device="cpu",
        bch_backend="syndrome_lut",
        parallel_mode="mc",
        workers=2,
        device_pool="cpu,cpu",
        codec_mode="batched",
    )

    assert row["stop_reason"] == "target_errors_reached"
    assert [payload["measure_blocks"] for payload in submitted] == [101, 101]


def test_simulate_mc_chunk_worker_counts_only_measurement_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """mc worker 应只统计 measurement 相位，并通过 discard 把 measurement 块稳定推出。"""
    import scripts.reproduce_fig3_baseline as mod

    class FakeDecoder:
        def __init__(self) -> None:
            self.pending: deque[np.ndarray] = deque()

        def push_received_output_block(self, rx_block):
            self.pending.append(rx_block.copy())
            if len(self.pending) <= 2:
                return SimpleNamespace(window_ready=False, output_block=None)
            return SimpleNamespace(window_ready=True, output_block=self.pending.popleft())

        def _shift_window_up_by_two_rows(self):
            return None

        def _emit_top_block(self):
            return self.pending.popleft()

    blocks = [np.array([i, 0, 0, 0], dtype=np.int32) for i in range(7)]

    monkeypatch.setattr(mod, "build_codec_context_for_mode", lambda h, bch_backend, codec_mode: (None, None, object(), FakeDecoder()))
    monkeypatch.setattr(mod, "build_tx_blocks", lambda encoder, num_blocks, rng: [block.copy() for block in blocks[:num_blocks]])
    monkeypatch.setattr(mod, "pass_through_channel", lambda tx_blocks, snr_db, rng, device="cpu": [block.copy() for block in tx_blocks])

    row = mod.simulate_mc_chunk_worker(
        {
            "snr_db": 13.9,
            "batch_blocks": 1,
            "warmup_blocks": 2,
            "measure_blocks": 3,
            "discard_blocks": 2,
            "discard_flush": True,
            "target_post_ber": 1e-5,
            "h": 1,
            "seed": 42,
            "device": "cpu",
            "bch_backend": "syndrome_lut",
            "codec_mode": "batched",
        }
    )

    assert row["blocks"] == 7
    assert row["measurement_blocks"] == 3
    assert row["emitted_blocks"] == 3
    assert row["warmup_blocks"] == 2
    assert row["discard_blocks"] == 2
    assert row["dropped_measurement_blocks"] == 0
    assert row["flush_blocks"] == 2
    assert row["total_bits"] == 12
    assert row["input_total_bits"] == 28
    assert row["pre_fec_errors"] == 0
    assert row["post_fec_errors"] == 0


def test_checkpoint_round_trip_uses_versioned_payload(tmp_path: Path) -> None:
    """checkpoint 应写出版本号，供新格式 resume 校验。"""
    from scripts.reproduce_fig3_baseline import load_checkpoint, write_checkpoint

    checkpoint_path = tmp_path / "checkpoint.json"
    write_checkpoint(
        checkpoint_path=checkpoint_path,
        metadata={"seed": 7, "device": "cpu"},
        completed_results=[],
        current_point={"snr_db": 14.0, "runtime_state": {"decoder_head": 3}},
        next_snr_index=0,
    )

    payload = load_checkpoint(checkpoint_path)

    assert payload["version"] == 2
    assert payload["metadata"]["device"] == "cpu"
    assert payload["current_point"]["runtime_state"] == {"decoder_head": 3}


def test_simulate_snr_point_matches_golden_reference_cpu() -> None:
    """真实 CPU 小样本应保持固定 seed 的语义结果不变。"""
    import scripts.reproduce_fig3_baseline as mod

    row = mod.simulate_snr_point(
        snr_db=14.0,
        batch_blocks=2,
        max_blocks=11,
        min_post_errors=1000,
        target_post_ber=1e-5,
        h=1,
        seed=7,
        device="cpu",
    )

    expected = {
        "snr_db": 14.0,
        "h": 1,
        "batch_blocks": 2,
        "max_blocks": 11,
        "window_blocks": 11,
        "total_blocks": 11,
        "emitted_blocks": 1,
        "flush_blocks": 10,
        "total_bits": 45056,
        "pre_fec_errors": 405,
        "post_fec_errors": 386,
        "pre_fec_ber": 0.008988813920454546,
        "post_fec_ber": 0.008567116477272728,
        "target_post_ber": 1e-05,
        "min_post_errors": 1000,
        "stop_reason": "max_blocks_reached",
    }

    for key, value in expected.items():
        if isinstance(value, float):
            assert row[key] == pytest.approx(value)
        else:
            assert row[key] == value

    for timing_key in [
        "elapsed_sec",
        "avg_sec_per_input_block_3552bits",
        "codec_init_sec",
        "tx_gen_sec",
        "channel_sec",
        "decode_sec",
        "flush_sec",
        "batch_elapsed_sec",
    ]:
        assert row[timing_key] >= 0.0


def test_run_sweep_matches_golden_reference_cpu(tmp_path: Path) -> None:
    """两点小 sweep 在 CPU 上应保持固定 seed 的语义输出。"""
    import scripts.reproduce_fig3_baseline as mod

    class Args:
        snr_list = "14.0,14.1"
        snr_min = 13.5
        snr_max = 15.0
        snr_step = 0.1
        h = 1
        target_post_ber = 1e-5
        min_post_errors = 1000
        max_blocks = 11
        batch_blocks = 2
        seed = 7
        output_dir = str(tmp_path)
        tag = ""
        resume = False
        resume_dir = ""
        progress = False
        plot = False
        device = "cpu"
        bch_backend = "syndrome_lut"
        parallel_mode = "serial"
        codec_mode = "serial"
        workers = 1
        device_pool = ""

    rows = mod.run_sweep(Args(), output_dir=tmp_path)

    expected = [
        {
            "snr_db": 14.0,
            "pre_fec_errors": 405,
            "post_fec_errors": 386,
            "pre_fec_ber": 0.008988813920454546,
            "post_fec_ber": 0.008567116477272728,
            "total_bits": 45056,
            "total_blocks": 11,
            "emitted_blocks": 1,
            "flush_blocks": 10,
            "stop_reason": "max_blocks_reached",
        },
        {
            "snr_db": 14.1,
            "pre_fec_errors": 388,
            "post_fec_errors": 363,
            "pre_fec_ber": 0.008611505681818182,
            "post_fec_ber": 0.008056640625,
            "total_bits": 45056,
            "total_blocks": 11,
            "emitted_blocks": 1,
            "flush_blocks": 10,
            "stop_reason": "max_blocks_reached",
        },
    ]

    assert len(rows) == len(expected)
    for row, expected_row in zip(rows, expected):
        for key, value in expected_row.items():
            if isinstance(value, float):
                assert row[key] == pytest.approx(value)
            else:
                assert row[key] == value


def test_encoder_sequence_matches_golden_reference() -> None:
    """短 deterministic 编码序列应保持精确输出。"""
    import scripts.reproduce_fig3_baseline as mod

    _, _, encoder, _ = mod.create_codec_context(1)
    rng = np.random.default_rng(123)
    outputs = []
    for _ in range(2):
        u = rng.integers(0, 2, size=encoder.input_block_bits, dtype=np.int32)
        outputs.append(encoder.encode_input_block(u))

    assert int(outputs[0].sum()) == 2040
    assert int(outputs[1].sum()) == 1992
    assert outputs[0][:16].tolist() == [0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0]
    assert outputs[1][-16:].tolist() == [0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1]


def test_syndrome_backend_matches_galois_reference_cpu() -> None:
    """快速 BCH 后端应与 galois 参考后端产生一致的结构化结果。"""
    import scripts.reproduce_fig3_baseline as mod

    common_kwargs = dict(
        snr_db=14.0,
        batch_blocks=2,
        max_blocks=11,
        min_post_errors=1000,
        target_post_ber=1e-5,
        h=1,
        seed=7,
        device="cpu",
    )
    fast_row = mod.simulate_snr_point(**common_kwargs, bch_backend="syndrome_lut")
    ref_row = mod.simulate_snr_point(**common_kwargs, bch_backend="galois")

    semantic_keys = [
        "snr_db",
        "h",
        "batch_blocks",
        "max_blocks",
        "window_blocks",
        "total_blocks",
        "emitted_blocks",
        "flush_blocks",
        "total_bits",
        "pre_fec_errors",
        "post_fec_errors",
        "pre_fec_ber",
        "post_fec_ber",
        "target_post_ber",
        "min_post_errors",
        "stop_reason",
    ]

    for key in semantic_keys:
        if isinstance(fast_row[key], float):
            assert fast_row[key] == pytest.approx(ref_row[key])
        else:
            assert fast_row[key] == ref_row[key]


def test_run_sweep_parallel_snr_matches_serial_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SNR 并行模式应按原始 SNR 顺序汇总结果，并保留 seed+idx 规则。"""
    import scripts.reproduce_fig3_baseline as mod

    submitted: list[dict[str, object]] = []

    class FakeFuture:
        def __init__(self, value):
            self._value = value

        def result(self):
            return self._value

    class FakeExecutor:
        def __init__(self, max_workers: int):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, payload):
            submitted.append(payload)
            return FakeFuture(fn(payload))

    def fake_as_completed(futures):
        return list(reversed(list(futures)))

    def fake_worker(payload: dict[str, object]):
        return {
            "snr_index": payload["snr_index"],
            "row": {
                "snr_db": payload["snr_db"],
                "pre_fec_ber": payload["snr_db"] / 1000.0,
                "post_fec_ber": payload["snr_db"] / 2000.0,
                "total_blocks": 11,
                "elapsed_sec": 1.0 + payload["snr_index"],
                "avg_sec_per_input_block_3552bits": 0.1,
                "codec_init_sec": 0.1,
                "tx_gen_sec": 0.2,
                "channel_sec": 0.3,
                "decode_sec": 0.4,
                "flush_sec": 0.0,
                "stop_reason": "max_blocks_reached",
            },
        }

    monkeypatch.setattr(mod, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(mod, "as_completed", fake_as_completed)
    monkeypatch.setattr(mod, "simulate_snr_point_worker", fake_worker)
    monkeypatch.setattr(mod, "write_csv", lambda rows, out_path: None)
    monkeypatch.setattr(mod, "write_json", lambda rows, out_path, metadata: None)
    monkeypatch.setattr(mod, "write_checkpoint", lambda **kwargs: None)
    monkeypatch.setattr(mod, "write_single_snr_result", lambda row, output_dir, metadata: None)

    class Args:
        snr_list = "14.0,14.1,14.2"
        snr_min = 13.5
        snr_max = 15.0
        snr_step = 0.1
        h = 1
        target_post_ber = 1e-5
        min_post_errors = 1000
        max_blocks = 11
        batch_blocks = 2
        seed = 7
        output_dir = str(tmp_path)
        tag = ""
        resume = False
        resume_dir = ""
        progress = False
        plot = False
        device = "cpu"
        bch_backend = "syndrome_lut"
        parallel_mode = "snr"
        codec_mode = "serial"
        workers = 2
        device_pool = "cpu,cuda:0"

    rows = mod.run_sweep(Args(), output_dir=tmp_path)

    assert [row["snr_db"] for row in rows] == [14.0, 14.1, 14.2]
    assert [payload["seed"] for payload in submitted] == [7, 8, 9]
    assert [payload["device"] for payload in submitted] == ["cpu", "cuda:0", "cpu"]


def test_simulate_snr_point_mc_aggregates_chunk_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """单点 MC 并行模式应聚合多个独立 chunk 的统计量，并按 round-robin 分配设备。"""
    import scripts.reproduce_fig3_baseline as mod

    submitted: list[dict[str, object]] = []
    init_calls = {"count": 0}

    class FakeFuture:
        def __init__(self, value):
            self._value = value

        def result(self):
            return self._value

    class FakeExecutor:
        def __init__(self, max_workers: int):
            init_calls["count"] += 1
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, payload):
            submitted.append(payload)
            return FakeFuture(fn(payload))

    def fake_chunk_worker(payload: dict[str, object]):
        blocks = int(payload["measure_blocks"])
        return {
            "blocks": int(payload["warmup_blocks"]) + blocks + int(payload["discard_blocks"]),
            "emitted_blocks": blocks,
            "measurement_blocks": blocks,
            "warmup_blocks": int(payload["warmup_blocks"]),
            "discard_blocks": int(payload["discard_blocks"]),
            "dropped_measurement_blocks": 0,
            "flush_blocks": 0,
            "total_bits": blocks * 4096,
            "input_total_bits": (int(payload["warmup_blocks"]) + blocks + int(payload["discard_blocks"])) * 4096,
            "pre_fec_errors": blocks * 10,
            "post_fec_errors": blocks * 3,
            "codec_init_sec": 0.1,
            "tx_gen_sec": 0.2,
            "channel_sec": 0.3,
            "decode_sec": 0.4,
            "flush_sec": 0.0,
            "chunk_elapsed_sec": 1.0,
        }

    monkeypatch.setattr(mod, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(mod, "wait", lambda futures, return_when=None: (set(futures), set()))
    monkeypatch.setattr(mod, "simulate_mc_chunk_worker", fake_chunk_worker)

    row = mod.simulate_snr_point(
        snr_db=14.0,
        batch_blocks=16,
        max_blocks=60,
        min_post_errors=48,
        target_post_ber=1e-5,
        h=1,
        seed=100,
        parallel_mode="mc",
        workers=2,
        device="cpu",
        device_pool="cpu,cuda:0",
        codec_mode="batched",
        mc_warmup_blocks=11,
        mc_measure_blocks=8,
    )

    assert init_calls["count"] == 1
    assert row["total_blocks"] == 60
    assert row["emitted_blocks"] == 16
    assert row["measurement_blocks"] == 16
    assert row["warmup_blocks_total"] == 22
    assert row["discard_blocks_total"] == 22
    assert row["flush_blocks"] == 0
    assert row["pre_fec_errors"] == 160
    assert row["post_fec_errors"] == 48
    assert row["stop_reason"] == "target_errors_reached"
    assert [payload["measure_blocks"] for payload in submitted] == [8, 8]
    assert [payload["warmup_blocks"] for payload in submitted] == [11, 11]
    assert [payload["discard_blocks"] for payload in submitted] == [11, 11]
    assert [payload["seed"] for payload in submitted] == [100, 101]
    assert [payload["device"] for payload in submitted] == ["cpu", "cuda:0"]


def test_run_sweep_parallel_mc_passes_mode_to_point(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """run_sweep 在 mc 模式下应把并行参数传给单点模拟。"""
    import scripts.reproduce_fig3_baseline as mod

    calls: list[dict[str, object]] = []

    def fake_simulate_snr_point(**kwargs):
        calls.append(kwargs)
        return {
            "snr_db": kwargs["snr_db"],
            "h": kwargs["h"],
            "batch_blocks": kwargs["batch_blocks"],
            "max_blocks": kwargs["max_blocks"],
            "window_blocks": 11,
            "total_blocks": 8,
            "emitted_blocks": 8,
            "measurement_blocks": 8,
            "flush_blocks": 0,
            "total_bits": 8 * 4096,
            "input_total_bits": 8 * 4096,
            "pre_fec_errors": 80,
            "post_fec_errors": 24,
            "pre_fec_ber": 80 / (8 * 4096),
            "post_fec_ber": 24 / (8 * 4096),
            "elapsed_sec": 1.0,
            "avg_sec_per_input_block_3552bits": 0.125,
            "measurement_bits_per_sec": 8 * 4096,
            "input_bits_per_sec": 8 * 4096,
            "codec_init_sec": 0.1,
            "tx_gen_sec": 0.2,
            "channel_sec": 0.3,
            "decode_sec": 0.4,
            "flush_sec": 0.0,
            "batch_elapsed_sec": 0.9,
            "target_post_ber": kwargs["target_post_ber"],
            "min_post_errors": kwargs["min_post_errors"],
            "codec_mode": kwargs["codec_mode"],
            "stop_reason": "target_errors_reached",
        }

    monkeypatch.setattr(mod, "simulate_snr_point", fake_simulate_snr_point)
    monkeypatch.setattr(mod, "write_csv", lambda rows, out_path: None)
    monkeypatch.setattr(mod, "write_json", lambda rows, out_path, metadata: None)
    monkeypatch.setattr(mod, "write_checkpoint", lambda **kwargs: None)
    monkeypatch.setattr(mod, "write_single_snr_result", lambda row, output_dir, metadata: None)

    class Args:
        snr_list = "14.0"
        snr_min = 13.5
        snr_max = 15.0
        snr_step = 0.1
        h = 1
        target_post_ber = 1e-5
        min_post_errors = 20
        max_blocks = 12
        batch_blocks = 4
        seed = 7
        output_dir = str(tmp_path)
        tag = ""
        resume = False
        resume_dir = ""
        progress = False
        plot = False
        device = "cpu"
        bch_backend = "syndrome_lut"
        parallel_mode = "mc"
        codec_mode = "batched"
        workers = 2
        device_pool = "cpu,cuda:0"

    rows = mod.run_sweep(Args(), output_dir=tmp_path)

    assert len(rows) == 1
    assert calls[0]["parallel_mode"] == "mc"
    assert calls[0]["workers"] == 2
    assert calls[0]["device_pool"] == "cpu,cuda:0"
    assert calls[0]["codec_mode"] == "batched"
