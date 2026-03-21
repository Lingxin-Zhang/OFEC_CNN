# Fig3 Checkpoint/Resume Design

## 背景

当前 `scripts/reproduce_fig3_baseline.py` 只有“全部 SNR 点跑完后统一写结果”的行为。对于 `--min-post-errors 500 --max-blocks 15000` 这种长时间运行参数，如果进程中断，已经累计的统计量会全部丢失，需要从头重跑。

这对当前的 CPU 本地环境尤其不友好，因为高 SNR 点明显会耗时很久。

## 目标

为 Fig.3 基线复现脚本增加可中断恢复能力，至少满足两类场景：

1. 每完成一个 SNR 点，立即把最终结果写入磁盘。
2. 在单个 SNR 点内部按 batch 增量写入 checkpoint，中断后可以从这个点的中间继续跑，而不是整点重来。

## 推荐方案

采用“两级落盘 + resume”的方案：

- 一级结果：`fig3_baseline.csv/json`
  保存已经完成的 SNR 点最终结果。
- 二级 checkpoint：`checkpoint.json`
  保存正在进行中的 SNR 点的增量累计状态，以及已完成点索引。

这样可以兼顾：

- 简单可靠的最终结果文件
- 对长时间单点仿真的中断恢复能力

## 行为设计

### 1. 输出目录

脚本仍然使用当前带时间标签的输出目录。

如果不传 `--resume-dir`，则创建新目录。
如果传 `--resume-dir`，则直接在指定目录继续跑，不再新建目录。

### 2. checkpoint 内容

`checkpoint.json` 至少包含：

- `metadata`
  当前运行参数
- `completed_results`
  已完成 SNR 点的最终结果列表
- `current_point`
  当前未完成 SNR 点的累计统计
- `next_snr_index`
  下一个待跑的 SNR 点索引

其中 `current_point` 仅保存“可恢复统计量”，不保存 encoder/decoder 内部对象状态。

### 3. 恢复策略

恢复时：

- 已完成的 SNR 点直接从 `completed_results` 读取并跳过
- 若存在 `current_point`，则从该点的累计统计继续跑

注意：

- 当前 OFEC encoder/decoder 的内部状态不做对象级序列化
- 恢复时会重新创建编解码器，并从 `current_point` 已累计的 batch 数对应的位置继续追加仿真

这意味着更稳妥的恢复边界应该放在“batch 结束后，且该 batch 已经完整累计进统计量”。

### 4. 每次何时写盘

建议两种触发：

- 每个 batch 结束后，更新 `checkpoint.json`
- 每个 SNR 点结束后，更新：
  - `checkpoint.json`
  - `fig3_baseline.csv`
  - `fig3_baseline.json`

这样即使中断，也最多丢失最后一个尚未落盘的 batch。

## 范围控制

本次不做：

- encoder/decoder 对象级快照
- 多进程并发恢复
- checkpoint 文件版本迁移

只做当前单进程脚本的可靠增量保存与恢复。

## 测试重点

需要覆盖：

1. 新建运行目录时会写 checkpoint
2. 单个 SNR 点完成后主结果文件会立即刷新
3. 存在 checkpoint 时能够跳过已完成点
4. 存在未完成点状态时，能够继续累计并得到正确结果
5. checkpoint 参数和当前 CLI 参数不一致时，明确报错
