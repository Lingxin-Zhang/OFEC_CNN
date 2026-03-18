# 测试脚本说明

## 运行方式

```bash
# 运行全部测试
pytest tests/ -v

# 运行单个文件
pytest tests/test_bch.py -v
pytest tests/test_encoder.py -v
pytest tests/test_decoder.py -v
pytest tests/test_channel_pipeline.py -v

# 显示 print 输出（BER 对比表需要）
pytest tests/test_channel_pipeline.py::test_ofec_pipeline_ber_table -v -s
```

预期结果：**43 passed**，耗时约 120~150 秒（主要瓶颈在 galois BCH 译码和 BER 表循环）。

---

## 测试文件概览

| 文件 | 测试对象 | 测试数 | 近似耗时 |
|------|---------|--------|---------|
| [test_bch.py](#test_bchpy) | eBCH(256,239) 编解码器 | 8 | ~2s |
| [test_encoder.py](#test_encoderpy) | OFEC 单路编码器 | 4 | ~3s |
| [test_decoder.py](#test_decoderpy) | 窗口式 HIHO iBDD 解码器 | 4 | ~20s |
| [test_channel_pipeline.py](#test_channel_pipelinepy) | 端到端信道流水线 | 5 | ~70s |
| [test_cnn_refiner.py](#test_cnn_refinerpy) | CNN Refiner 模型/特征/接入/Dataset | 17 | ~20s |
| [test_e2e_sanity.py](#test_e2e_sanitypy) | 端到端通路快速验证 | 5 | ~60s |

---

## test_bch.py

**测试对象**：`ofec/codec/ebch.py` → `EBCH256_239`

eBCH(256,239) 是 BCH(255,239,t=2) 加一位整体奇偶位构成的扩展码，可纠正 t=2 以内的错误，超出则检测失败。扩展奇偶位单独翻转可被检测并纠正。

**共用 fixture**：`ebch = EBCH256_239(t=2)`，module 级别（8 个测试共用一个实例）。

### test_zero_errors

**测什么**：全零信息字无错通路。

**怎么测**：encode(全零 239 bit) → decode，不引入任何错误。

**预期输出**：
- 码字长度 = 256
- `status == VALID_CODEWORD`
- `bch_error_indicator == 0`
- `error_location` 全零（无错误位置）

---

### test_one_error

**测什么**：1 个 bit 错误，在纠错能力（t=2）以内。

**怎么测**：encode(全零) → 翻转第 42 位 → decode。

**预期输出**：
- `status == CORRECTED`
- `sum(error_location) == 1`（检出并定位了 1 个错误）

---

### test_two_errors

**测什么**：2 个 bit 错误，恰好到达纠错能力上界。

**怎么测**：encode(全零) → 翻转第 10、200 位 → decode。

**预期输出**：
- `status == CORRECTED`
- `sum(error_location) == 2`

---

### test_three_errors

**测什么**：3 个 bit 错误，超出纠错能力（t=2），应检测出失败。

**怎么测**：encode(全零) → 翻转第 1、50、150 位 → decode。

**预期输出**：
- `status == DECODE_FAILURE`

---

### test_parity_flip_only

**测什么**：仅翻转第 256 位（扩展奇偶位），BCH 部分无误，应识别为 CORRECTED。

**怎么测**：encode(全零) → 翻转 `cw[255]` → decode。

**预期输出**：
- `status == CORRECTED`
- `parity_flip == 1`（de=1，仅扩展位翻转）

---

### test_encode_decode_roundtrip_random

**测什么**：随机非零信息的编解码往返正确性。

**怎么测**：随机生成 10 组 239 bit 信息，encode → decode，无信道错误。

**预期输出**：
- 10 次全部 `status == VALID_CODEWORD`（无错通路应为合法码字）

---

### test_four_errors_may_fail

**测什么**：4 个错误（略超 t=2）的边界行为，属于 BCH 的"不保证区域"。

**怎么测**：encode(全零) → 翻转第 5、30、100、200 位 → decode。

**预期输出**：
- `status ∈ {DECODE_FAILURE, CORRECTED}`（两者均合法；实际结果取决于具体的错误模式与 BCH 多项式，**不做强断言**）
- > 注：此测试不断言具体结果，仅验证不会崩溃、返回值合法。

---

### test_ten_errors_decode_failure

**测什么**：10 个错误（远超 t=2）时，期望 DECODE_FAILURE 或至少检出错误。

**怎么测**：encode(全零) → 翻转位置 0,20,40,...,180（共 10 位，间距较大）→ decode。

**预期输出**（宽松断言，允许两种情况）：
- 若 `status == DECODE_FAILURE`：正常
- 若 `status == CORRECTED`（BCH 误纠）：允许，但要求 `total_error_estimate > 0`，即系统检测到了错误存在
- > 注：等间距错误模式在特定 BCH 多项式下可能触发误纠，此断言覆盖该边界情况。

---

## test_encoder.py

**测试对象**：`ofec/codec/encoder.py` → `OFECSingleEncoder`

OFEC 单路编码器将 3552 bit（= 32 × 111 fresh info bit）输入编码为 4096 bit（= 32 × 128）输出块。每个 component codeword 由 128 bit 历史前缀（front）+ 111 bit 新信息（fresh）+ 17 bit 奇偶（parity）= 256 bit 构成。

**共用 fixture**：`ebch = EBCH256_239(t=2)`，module 级别。

### test_ebch_encode_decode_allzero

**测什么**：eBCH 全零输入的编码正确性（独立于 encoder，为后续测试奠基）。

**怎么测**：encode(全零 239 bit) → decode，验证全零码字性质。

**预期输出**：
- 码字长 = 256
- 码字全零（全零信息 + 全零奇偶）
- `status == VALID_CODEWORD`，`bch_error_indicator == 0`

---

### test_single_encoder_allzero

**测什么**：OFEC encoder 全零输入的线性性质：全零输入应产生全零输出。

**怎么测**：构造 3552 bit 全零输入，调用 `encode_input_block`。

**预期输出**：
- 输出长度 = 4096
- 输出全零（因全零 fresh info + 全零历史 → 全零分量码字 → back 全零 → 输出全零）

---

### test_single_encoder_random_component_codewords

**测什么**：随机非零输入下，32 个分量码字的端到端编码正确性（核心正确性测试）。

**怎么测**：
1. 随机生成 3552 bit 输入
2. 调用 `encode_input_block`
3. 通过 `get_component_codeword(R, r)` 提取全部 32 个（R∈{0,1}，r∈{0..15}）分量码字
4. 每个码字用 `EBCH256_239.decode` 验证

**预期输出**：
- 输出长度 = 4096
- 输出非全零
- 32 个分量码字全部 `status == VALID_CODEWORD`（编码输出是合法 eBCH 码字）

---

### test_encoder_block_index_increments

**测什么**：`block_index` 状态管理正确性，每次 encode 后自增。

**怎么测**：连续 encode 3 次全零输入块，验证 `block_index` 分别等于 1、2、3。

**预期输出**：
- 3 次调用后 `encoder.block_index` 依次为 1、2、3

---

## test_decoder.py

**测试对象**：`ofec/codec/decoder.py` → `OFECSingleWindowedHIHODecoder`

窗口式 HIHO iBDD 解码器，缓冲区 `20H+2` 行（H=2 时为 42 行 = 21 个输出块）。每次 push 一个接收块，窗口满后执行 H=2 次硬译码，emit 顶部块。

**共用 fixture**：`cfg`、`ebch`、`tx_blocks`（module 级别，25 个编码块，供 test 1/2 共用）。

**关键参数**（H=2 时）：`window_blocks = 21`，即前 20 次 push 为 warm-up，第 21 次起开始有输出。

### test_no_error

**测什么**：无错通路下解码器的输出正确性与 flush 后输出数量。

**怎么测**：将 `tx_blocks`（25 个块，无任何错误）直接送入 `decode_stream`。

**预期输出**：
- `len(decoded_blocks) == 25`（flush 修复后输出数 = 输入数）
- 所有输出块与原始 tx 完全一致，总 bit error = 0

> **背景**：修复前 `decode_stream` 缺少 flush，只输出 `25 - 20 = 5` 个块；修复后通过纯移窗 flush 补齐最后 20 个，总输出 = 25。

---

### test_error_injection

**测什么**：人工注入少量错误后，iBDD 能纠正（输出误差 < 输入误差）。

**怎么测**：
1. 复制 tx_blocks 为 rx_blocks
2. 在 block 0 翻转位置 10；block 1 翻转 100、101；block 2 翻转 300、700、701（共 6 bit）
3. 送入 `decode_stream`，比较 pre/post error

**预期输出**：
- `pre_errors = 6`（注入的 6 个 bit 错误）
- `post_errors < 6`（iBDD 纠正了至少一部分错误）

> **注**：注入的错误分散在前 3 个 block，每个 component codeword 最多 1~2 个错误，在 BCH t=2 纠错能力范围内，实际 `post_errors` 通常为 0。

---

### test_flush_output_count

**测什么**：`decode_stream` 输出块数量严格等于输入块数量（flush 功能专项验证）。

**怎么测**：构造 `window_blocks + 3 = 24` 个 tx 块，调用 `decode_stream`。

**预期输出**：
- `len(decoded) == 24`

> **背景**：修复前只输出 `24 - 20 = 4` 个；修复后输出 24 个。

---

### test_window_ready_count

**测什么**：`DecodeCycleResult.window_ready` 标志与实际输出块的一致性。

**怎么测**：
1. 构造 26 个 tx 块（`window_blocks + 5`），调用 `decode_stream`
2. 统计 `cycle_results` 中 `window_ready=True` 的次数
3. 验证每个 `window_ready=True` 对应的 `output_block` 非空

**预期输出**：
- `window_ready == True` 的次数 = 26（等于 decoded 输出数）
- 所有 `window_ready=True` 的 `output_block is not None`

---

## test_channel_pipeline.py

**测试对象**：完整端到端流水线 `OFEC encode → 16QAM → AWGN → 硬解调 → iBDD decode`

测试分层递进：层 1/2 验证信道模块，层 3/4/5 验证全链路。

**共用 fixture**：`codec_pair = (cfg, ebch, encoder)`，module 级别。

### test_16qam_no_noise

**测什么**：16QAM 调制/解调的基本正确性（符号功率归一化 + 无噪声零误差）。

**怎么测**：随机 4000 bit → `modulate_16qam` → `demodulate_16qam_hard`，无噪声。

**预期输出**：
- 符号平均功率 ≈ 1.0（容差 1%，理论值 = 1）
- bit error = 0

---

### test_16qam_ber_high_snr

**测什么**：高 SNR 下 16QAM 原始误码率符合理论预期。

**怎么测**：400000 bit → 调制 → `awgn_channel(snr_db=20.0)` → 解调 → 统计 BER。

**预期输出**：
- BER < 1e-4（20dB 时理论 16QAM BER ≈ 3×10⁻⁶，实测通常 < 1e-5）

---

### test_ofec_pipeline_no_noise

**测什么**：全链路无噪声下，16QAM 调制/解调 + iBDD 均不引入误差。

**怎么测**：
1. 编码 25 个 tx 块
2. 拼接为 bit 序列 → `modulate_16qam` → `demodulate_16qam_hard`（无噪声）
3. 拆分为 rx_blocks，送入 iBDD `decode_stream`

**预期输出**（两个断言点）：
- 信道模块：`count_bit_errors(rx_blocks, tx_blocks) == 0`
- 全链路：`count_bit_errors(decoded_blocks, tx_blocks) == 0`

---

### test_ofec_pipeline_low_snr

**测什么**：SNR=15dB 时 iBDD 能显著减少信道误差（验证编码增益存在）。

**怎么测**：
1. 编码 41 个 tx 块（`window_blocks + 20`，保证统计显著性）
2. 经 `awgn_channel(snr_db=15.0)` 加噪
3. 解调后送 iBDD，比较 pre/post error

**预期输出**：
- `pre_errors > 0`（15dB 下有信道错误）
- `post_errors < pre_errors`（iBDD 减少了错误）

> **注**：从 BER 表看，15dB 时 OFEC 增益约 8.7x（uncoded BER ≈ 4.5e-3，coded BER ≈ 5.2e-4）。13dB 及以下 iBDD 无增益（低于译码阈值），14dB 开始有增益，15dB 稳定增益，故选择 15dB 作为断言点。

---

### test_ofec_pipeline_ber_table

**测什么**：全 SNR 扫描，打印 uncoded/coded BER 对比表，供人工审阅。

**怎么测**：在 SNR ∈ {10, 12, 13, 14, 15, 17} dB 下各跑 60 个 tx 块的端到端仿真（每个 SNR 点用独立的 encoder/decoder 避免状态干扰）。

**预期输出**（控制台打印，无强断言）：

```
=== OFEC 端到端 BER 对比表 ===
 SNR(dB)     Uncoded BER      OFEC BER      Gain
------------------------------------------------
    10.0      5.96e-02      6.28e-02       0.9x   ← 低于阈值，无增益
    12.0      2.85e-02      3.17e-02       0.9x
    13.0      1.72e-02      1.82e-02       0.9x
    14.0      9.42e-03      3.65e-03       2.6x   ← 阈值附近，增益开始
    15.0      4.51e-03      5.17e-04       8.7x
    17.0      5.21e-04      3.66e-05      14.2x   ← 高 SNR 区大增益
```

> **说明**：
> - Uncoded BER 即 16QAM 原始误码率，BER 表现符合理论曲线
> - OFEC 编码增益出现明显阈值效应：≤13dB 时 iBDD 反而略增误差（误纠超过纠正），14dB 起正向增益，15dB 以上增益显著
> - 如需更精确的 BER 曲线，需增加 `num_blocks`（当前 60 块 ≈ 24.6 万 bit，统计精度有限）

---

## 依赖关系与测试分层

```
test_bch.py          ← 最底层，仅依赖 EBCH256_239
     ↓
test_encoder.py      ← 依赖 EBCH256_239 + OFECSingleEncoder
     ↓
test_decoder.py      ← 依赖 encoder + decoder（内部用 encoder 生成 tx）
     ↓
test_channel_pipeline.py  ← 依赖全部 codec 模块 + ofec.channel.qam
     ↓
test_cnn_refiner.py       ← 依赖全部 codec + ofec.models（CNN、特征、Dataset）
     ↓
test_e2e_sanity.py        ← 依赖全部模块，端到端验证
```

建议排查问题时按此顺序逐层运行，底层通过后再跑上层。

---

## 注意事项

- **运行时间**：`test_channel_pipeline.py::test_ofec_pipeline_ber_table` 约 60 秒（每 SNR 点需对 60×21 = 1260 个输出块各执行 2×32 次 BCH 译码）；`-x` 参数可在首次失败时立即停止。
- **随机种子**：所有测试均使用固定 seed（`np.random.default_rng(seed)`），结果可复现。
- **BER 阈值**：`test_ofec_pipeline_low_snr` 使用 SNR=15dB，若需测试不同 H 值可能需调整 SNR。
- **galois 警告**：运行时出现 `DeprecationWarning: galois.Field() is deprecated` 属正常现象（galois 库版本兼容问题，不影响功能）。

---

## test_cnn_refiner.py

**测试对象**：`ofec/models/` → CNN Refiner 模型、特征构造、推理器、decoder 接入、Dataset

全面测试 CNN Refiner 的各个组件和集成点，共 17 个测试。

**共用 fixture**：`cfg`、`ebch`、`tx_blocks`（module 级别）。

### test_cnn_model_forward_shape
- 验证 `OFECCNNRefinerModel` 前向传播 shape：`[B,4,32,128] → [B,1,32,128]`，batch_size=1/2/4

### test_decoder_without_refiner_matches_ibdd
- `refiner=None` 时 `decode_stream` 无错输入 → 0 bit error

### test_zero_mask_refiner_identity
- `ZeroMaskRefiner`（永不翻转）接入 decoder 后，输出与纯 iBDD 完全一致

### test_build_input_features_shape_and_range
- `build_input_features` 输出 `(4,32,128)` float32，各通道值域 {0,1}

### test_failure_map_construction
- `build_failure_map` 将 failure codeword 整行标 1，全零/单个/全 failure 情况

### test_label_error_mask_shape
- `collect_refiner_sample` 提供 `tx_truth_bits` 时产生正确的 `error_mask`

### test_label_error_mask_none_without_tx
- 不提供 `tx_truth_bits` 时 `error_mask` 为 None

### test_cnn_refiner_inference_shape
- `CNNRefinerInference.refine()` 返回 `(4096,)` int32，值域 {0,1}

### test_decode_cycle_result_has_intermediates
- steady-state 的 `DecodeCycleResult` 包含 `ibdd_out_bits`、`rx_hard_bits`、`failure_flags`

### test_collect_train_sample / test_collect_train_sample_no_truth
- `collect_train_sample` 静态方法返回包含所有中间量的 dict

### test_cnn_model_param_count
- 默认配置参数量在 1K~100K 之间

### test_refiner_sample_xor_diff_consistency
- `RefinerSample.xor_diff == ibdd_out_bits XOR rx_hard_bits`

### test_flush_output_count_with_refiner
- 使用 refiner 时 flush 输出数 == 输入数

### test_real_cnn_refiner_in_decoder
- 真实 CNN 模型接入 decoder 后不崩溃，输出 shape 和值域正确

### test_all_stage_failure_flags_present
- steady-state 结果的 `all_stage_failure_flags` 非空，长度 == H，每个 shape (32,)

### test_failure_map_from_all_stages_modes
- `build_failure_map_from_all_stages` 的 last/any/sum 三种模式 shape 和值域正确，last 模式与单 stage 一致，any 模式为 OR 聚合

### test_refiner_dataset_from_npz / test_refiner_dataset_pos_weight / test_refiner_dataset_multi_npz
- `RefinerDataset` 从 .npz 加载后 shape 正确，pos_weight 计算合理，多文件拼接总数正确

### test_collect_train_sample_has_all_stage_flags
- `collect_train_sample` 返回的 dict 包含 `all_stage_failure_flags`

---

## test_e2e_sanity.py

**测试对象**：全通路端到端快速验证

用于快速判断整个 OFEC pipeline 是否正常工作。运行时打印关键指标，`-s` 下可看到详细输出。

**运行方式**：`pytest tests/test_e2e_sanity.py -v -s`

### test_e2e_param_consistency
- 验证各模块参数一致：N=128, B=16, block=4096, component=256

### test_e2e_noiseless
- 编码 → 无噪声 16QAM → 解码，BER 应为 0

### test_e2e_awgn_coding_gain
- 编码 → AWGN(15dB) → 解码，验证编码增益 > 1，打印 uncoded/coded BER 和增益

### test_e2e_cnn_refiner_integration
- 随机初始化 CNN 接入 decoder，decode_stream 不崩溃，输出 shape 和值域合法

### test_e2e_train_sample_export
- `collect_train_sample` 导出包含所有必要字段（ibdd_out_bits, rx_hard_bits, failure_flags, error_mask, all_stage_failure_flags）
