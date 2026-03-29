# Fig.3 验证与 MC 并行进展记录

## 背景
这份记录补充说明 2026-03-29 这一轮按顺序推进的两步工作：

1. 先补验证结论和 benchmark 阻塞点
2. 再实现单个 SNR 点内部的 Monte Carlo 并行模式

## 第 1 步：验证与 benchmark 收口
### 已完成
- 补跑了 `tests/test_fig3_baseline.py` 中与新并行接口直接相关的轻量测试。
- 新增并通过了 `parallel-mode=mc` 的两条测试：
  - `test_simulate_snr_point_mc_aggregates_chunk_results`
  - `test_run_sweep_parallel_mc_passes_mode_to_point`
- 重新通过了已有的轻量回归：
  - `test_parse_args_supports_parallel_and_codec_modes`
  - `test_run_sweep_parallel_snr_matches_serial_order`
  - `test_run_sweep_resume_skips_completed_points`
- 对本轮直接修改的脚本和测试做了 `python -m py_compile` 检查。

### 仍未完成
- 依赖真实 `EBCH256_239` 初始化的重型 benchmark 还没有补齐。
- 目前还没有拿到 `serial / batched / snr + batched / mc` 四组在 `13.9/14.0 dB, H=10` 下的实测对比。

### 阻塞原因
- 在当前 shell 中，`D:\Anacoda\envs\ofec-research\python.exe` 可以正常执行轻量 pytest。
- 但 `import galois`、`from ofec.codec.ebch import EBCH256_239`、以及真实 `EBCH256_239(t=2)` 初始化都会长时间卡住。
- 因此，本轮不能把“还没真正跑出来的 benchmark”写成已验证结论。

## 第 2 步：单个 SNR 点内部的 Monte Carlo 并行模式
### 已实现内容
- `scripts/reproduce_fig3_baseline.py` 新增 `--parallel-mode mc`
- `simulate_snr_point()` 新增参数：
  - `parallel_mode`
  - `workers`
  - `device_pool`
- 新增 `simulate_mc_chunk_worker()`，用于运行独立 chunk 并返回可聚合统计量。
- `run_sweep()` 在 `parallel_mode="mc"` 下会把并行参数继续传给单点模拟。
- `device_pool` 采用 round-robin 分配，`seed` 采用 `seed + chunk_index` 规则。
- `pass_through_channel()` 现在兼容 `cuda:0` 这类设备字符串。

### 当前语义
- `serial` 仍是参考路径，目标是 same-seed 精确一致。
- `mc` 是新的优化路径，目标是“统计可复现 + 单点墙钟时间下降”，不承诺 same-seed 逐字段一致。
- 当前实现把一个 SNR 点拆成多个独立 chunk；每个 chunk 自己完成编码、过信道、解码和 flush，然后由主进程聚合：
  - `total_blocks`
  - `emitted_blocks`
  - `flush_blocks`
  - `total_bits`
  - `pre_fec_errors`
  - `post_fec_errors`
  - `codec_init_sec`
  - `tx_gen_sec`
  - `channel_sec`
  - `decode_sec`
  - `flush_sec`

### 当前限制
- `mc` 模式暂不支持恢复到“单个进行中的 SNR 点中间状态”。
- 目前 resume 只保证“已经完成的 SNR 点不会重复计算”。
- 当前 chunk 仍是“独立短流”模型，后续如果要进一步贴近连续流统计，可以再加更严格的 warm-up / measurement 切分。

## 本轮已通过的命令
```bash
python -m pytest tests/test_fig3_baseline.py::test_simulate_snr_point_mc_aggregates_chunk_results tests/test_fig3_baseline.py::test_run_sweep_parallel_mc_passes_mode_to_point -q
python -m pytest tests/test_fig3_baseline.py::test_parse_args_supports_parallel_and_codec_modes tests/test_fig3_baseline.py::test_run_sweep_parallel_snr_matches_serial_order tests/test_fig3_baseline.py::test_run_sweep_resume_skips_completed_points tests/test_fig3_baseline.py::test_simulate_snr_point_mc_aggregates_chunk_results tests/test_fig3_baseline.py::test_run_sweep_parallel_mc_passes_mode_to_point -q
python -m py_compile scripts/reproduce_fig3_baseline.py tests/test_fig3_baseline.py
```

## 下一步建议
1. 在真实可用的 `ofec-research` 环境里补 `serial / batched / snr + batched / mc` 四组 benchmark。
2. 重点观察 `13.9/14.0 dB, H=10` 下 `decode_sec` 和 `elapsed_sec`。
3. 为 `mc` 模式补统计一致性测试，明确不同 `workers` 下的波动与收益。
