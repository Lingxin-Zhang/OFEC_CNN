# decoder.py — 窗口式 HIHO iBDD 解码器

## 概述

单路 OFEC 窗口式 HIHO iBDD 解码器。缓冲区 = `20H + 2` 行（`H` = 硬译码迭代次数），
每次 push 一个 4096 bit 接收块，窗口满后执行 H 次硬译码（stage 0 最新 → stage H-1 最旧，Gauss-Seidel 回写），
然后 emit 顶部 2 行。`decode_stream` 末尾纯移窗 flush，确保总输出数 = 总输入数。

支持两种工作模式：
- **纯 iBDD 模式**（`refiner=None`，默认）：`output_block = ibdd_out_bits`
- **iBDD + CNN 模式**（传入 refiner 对象）：`output_block = refiner.refine(features, ibdd_out_bits)`

---

## 数据结构

### `HardStageStats`（dataclass）

| 字段 | 含义 |
|------|------|
| `stage_index` | 阶段编号（0 = 最新） |
| `front_row_range` | front 行范围 (start, end) |
| `back_row_range` | back 行范围 (start, end) |
| `component_calls` | 本阶段调用 BCH 次数 |
| `valid_count` | VALID 码字数 |
| `corrected_count` | CORRECTED 码字数 |
| `failure_count` | FAILURE 码字数 |
| `bit_flips` | 本阶段总回写翻转 bit 数 |

### `DecodeCycleResult`（dataclass）

| 字段 | 类型 | 含义 |
|------|------|------|
| `window_ready` | `bool` | 窗口是否已满并完成译码 |
| `output_block` | `ndarray(4096,) \| None` | 输出 block；纯 iBDD 模式等于 ibdd_out_bits，CNN 模式为 refine 后结果 |
| `stage_stats` | `list[HardStageStats]` | 本周期各阶段统计（flush 阶段为 []） |
| `ibdd_out_bits` | `ndarray(4096,) \| None` | iBDD 原始输出硬比特（始终保存纯 iBDD 结果） |
| `rx_hard_bits` | `ndarray(4096,) \| None` | 对应该 output block 的信道硬判决比特（通过 FIFO 队列对齐） |
| `failure_flags` | `ndarray(32,) \| None` | 最后一个 hard stage 的 failure 标记（快捷引用） |
| `all_stage_failure_flags` | `list[ndarray(32,)] \| None` | 所有 H 个 stage 的 failure 标记 |

**对齐说明**：`rx_hard_bits` 通过内部 `deque` FIFO 队列与 output block 精确对齐。每次 push 时入队，emit 时出队，确保 `decoded_blocks[i]` 对应的 `rx_hard_bits` 是最初 push 进去的第 i 个接收块。

---

## 类 `OFECSingleWindowedHIHODecoder`

构造：`OFECSingleWindowedHIHODecoder(ebch, hard_iterations, config=None, refiner=None)`

### `__init__(ebch, hard_iterations, config=None, refiner=None)`
- 初始化窗口参数（`window_rows = 20H+2`，`window_blocks = 10H+1`）及空 V 字典。
- 输入：`ebch` EBCH256_239；`hard_iterations` int≥1；`config` OFECConfig；`refiner` BlockRefiner 或 None
- `refiner=None` 为纯 iBDD 模式；传入 refiner 对象则启用 CNN 补刀

### `reset() → None`
- 清空 V 字典、filled_blocks 计数器和 rx_hard_bits FIFO 队列，回到初始状态。
- 无输入；无输出

### `push_received_output_block(y_block_bits) → DecodeCycleResult`
- 向解码器 push 一个 4096 bit 接收块，窗口满后执行 H 次硬译码并 emit 顶部块。
- 输入：`y_block_bits` shape `(4096,)` int32
- 输出：`DecodeCycleResult`（warm-up 期 `window_ready=False`）
- 内部将 `rx_block.copy()` 存入 FIFO 队列，emit 时 popleft 对齐

### `decode_stream(received_blocks) → (list[ndarray], list[DecodeCycleResult])`
- 批量处理接收块，末尾自动 flush，总输出数 = 输入数。
- 输入：`received_blocks` list of ndarray(4096,)
- 输出：`(decoded_blocks, cycle_results)`，decoded_blocks 与输入等长

### `assemble_component_codeword(R, r) → ndarray(256,)`
- 从窗口 V 中拼出 component codeword (R, r) 的 256 bit（供调试/外部调用）。
- 输入：行 `R` int，位内行 `r` int（0..15）
- 输出：`ndarray(256,)` int32

### `collect_train_sample(result, tx_truth_bits=None) → dict`（静态方法）
- 从一次 `DecodeCycleResult` 中提取训练样本所需的全部中间量。
- 输入：`result` DecodeCycleResult（须 `window_ready=True`）；`tx_truth_bits` 可选 `(4096,)`
- 输出：dict 包含：
  - `"ibdd_out_bits"`: (4096,) int32
  - `"rx_hard_bits"`: (4096,) int32
  - `"xor_diff"`: (4096,) int32 — ibdd_out XOR rx_hard
  - `"failure_flags"`: (32,) int32 — 最后一个 stage 的 failure
  - `"all_stage_failure_flags"`: list[(32,)] — 所有 stage 的 failure（仅 steady-state）
  - `"error_mask"`: (4096,) int32 — ibdd_out XOR tx_truth（仅当提供 tx_truth_bits）

---

## 私有方法

### `_as_binary_vector(bits, expected_len) → ndarray`
- 将输入转为 int32 二进制向量并校验。
- 输入：任意 array-like；`expected_len` int；输出：`ndarray(expected_len,)`

### `_get_v(R, C, r, c) → int`
- 读取 V[R,C,r,c]，越界或未定义返回 0。
- 输入：4 坐标 int；输出：0 或 1

### `_set_v(R, C, r, c, value) → None`
- 写入 V[R,C,r,c]（越界丢弃，值截断为 1 bit）。
- 输入：4 坐标 int + `value` int；无输出

### `_front_coord(R, r, k) → tuple(4)`
- 按公式(1)计算 front 第 k bit 的 V 坐标（指向窗口上方历史行）。
- 输入：`R`, `r`, `k`（0..127）；输出：坐标 tuple

### `_back_coord(R, r, j) → tuple(4)`
- 按公式(2)计算 back 第 j bit 的 V 坐标（指向当前行）。
- 输入：`R`, `r`, `j`（0..127）；输出：坐标 tuple

### `_shift_window_up_by_two_rows() → None`
- 将 V 中所有 R 减 2，丢弃 R<0 的条目（原顶部 2 行），底部空出 2 行。
- 无输入；无输出

### `_load_block_to_bottom(y_block_bits) → None`
- 将 4096 bit 接收块按 encoder 输出顺序写入窗口底部 2 行。
- 输入：`y_block_bits` shape `(4096,)`；无输出

### `_emit_top_block() → ndarray(4096,)`
- 按标准顺序读取窗口顶部 2 行并序列化为 4096 bit。
- 无输入；输出：`ndarray(4096,)` int32

### `_write_component_codeword(R, r, decoded_word) → int`
- 将译码结果回写到 V（front 和 back 各 128 bit），返回翻转 bit 数。
- 输入：`R`, `r`，`decoded_word` ndarray(256,)；输出：翻转数 int

### `_run_one_hard_stage(stage_index) → tuple[HardStageStats, ndarray(32,)]`
- 执行第 stage_index 个硬译码阶段：对 back 行 2×16 个 component codeword 依次 BCH 译码并回写。
- 输入：`stage_index` int（0=最新）
- 输出：`(HardStageStats, failure_flags)`，failure_flags 为 (32,) int32

### `_run_all_hard_stages() → tuple[list[HardStageStats], list[ndarray(32,)]]`
- 从 stage 0 到 stage H-1 依次调用 `_run_one_hard_stage`（Gauss-Seidel 顺序）。
- 无输入；输出：`(stats_list, all_failure_flags)`
- `all_failure_flags`: 长度 H 的列表，每个元素为 (32,) int32

### `_apply_refiner(ibdd_out_bits, rx_hard_bits, failure_flags) → ndarray(4096,)`
- 如果 refiner 已设置，构造 4 通道特征并调用 `refiner.refine()`；否则直接返回 `ibdd_out_bits`。
- 输入：`ibdd_out_bits` (4096,)，`rx_hard_bits` (4096,)，`failure_flags` (32,)
- 输出：`ndarray(4096,)` int32
