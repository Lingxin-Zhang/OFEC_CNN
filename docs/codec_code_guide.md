# `ofec/codec` 代码导读

这份文档是给第一次读 `ofec/codec` 的人看的。目标不是把每个函数都讲完，而是告诉你按什么顺序读，先看哪些入口，再看哪些内部模块。

## 先记住一件事

`ofec/codec` 负责的是 OFEC 的核心编码和解码链路。

- `config.py` 提供固定参数
- `ebch.py` 提供 `eBCH(256,239)` 的编码和解码
- `encoder.py` 把 3552 bit 输入变成 4096 bit OFEC 块
- `decoder.py` 把接收块送入窗口、执行 hard stage、吐出解码结果

如果你只想先建立整体印象，先看这 4 个文件，再看 `_xxx.py` 私有模块。

## 推荐阅读顺序

1. [config.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/config.py)
2. [ebch.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/ebch.py)
3. [encoder.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/encoder.py)
4. [decoder.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/decoder.py)
5. [_encoder_window.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_encoder_window.py)
6. [_decoder_window.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_decoder_window.py)
7. [_decoder_stages.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_decoder_stages.py)
8. [_decoder_types.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_decoder_types.py)
9. [_ebch_backends.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_ebch_backends.py)
10. [_ebch_lut.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_ebch_lut.py)

## 你应该先看什么

### 1. `config.py`
先看这里，是为了弄清楚固定规模参数。

- `N = 128`
- `B = 16`
- `G = 2`
- `K_component = 239`
- `N_component = 256`

这些数字会贯穿 encoder、decoder 和 eBCH。

### 2. `ebch.py`
这里是 BCH 的最小对外接口。

重点看：

- `EBCHStatus`
- `EBCHDecodeResult`
- `EBCH256_239`
- `encode()`
- `decode()`
- `encode_many()`
- `decode_many()`

你可以把它理解成：上层只管喂 239 bit 或 256 bit，这里负责返回编码结果或纠错结果。

### 3. `encoder.py`
这里把 3552 bit 输入组织成一整个 OFEC 块。

重点看：

- `OFECSingleEncoder.encode_input_block()`
- `OFECSingleEncoder.export_state()`
- `OFECSingleEncoder.import_state()`
- `OFECSingleEncoder.get_component_codeword()`

如果你想知道“一个 4096 bit 输出块是怎么拼出来的”，先看这里，再去看 `_encoder_window.py`。

### 4. `decoder.py`
这里是解码主入口。

重点看：

- `OFECSingleWindowedHIHODecoder.push_received_output_block()`
- `OFECSingleWindowedHIHODecoder.decode_stream()`
- `OFECSingleWindowedHIHODecoder.export_state()`
- `OFECSingleWindowedHIHODecoder.import_state()`

如果你想知道“接收一个块后，为什么要先 warm-up，再跑 hard stage，再 flush”，先看这里。

## 内部模块怎么理解

### `__init__.py`
这是总导出入口。它把 `config / ebch / encoder / decoder` 里的主类统一导出来，方便外部用：

```python
from ofec.codec import EBCH256_239, OFECSingleEncoder, OFECSingleWindowedHIHODecoder
```

### `_encoder_window.py`
这里是 encoder 的窗口存储和坐标工具。

你会看到这些概念：

- `front bits`
- `back bits`
- `row_base`
- `head`
- `emit_output_block()`

如果你想改 encoder 的数据布局，先看这里。

### `_decoder_window.py`
这里是 decoder 的窗口存储和坐标工具。

它负责：

- 把 4096 bit 接收块塞进窗口底部
- 组装单个 component codeword
- 批量组装 component codeword
- 写回纠错结果
- 吐出窗口顶部的 4096 bit 输出块

如果你想改 decoder 的窗口逻辑，这里是第一站。

### `_decoder_stages.py`
这里负责 hard stage 的执行顺序。

它会把一个 stage 拆成：

- 组装 component codeword
- 调 `ebch.decode()` 或 `ebch.decode_many()`
- 写回窗口
- 收集 `HardStageStats`

如果你想改“每个 stage 做什么”，就看这里。

### `_decoder_types.py`
这里是类型定义。

它只定义数据结构，不做流程控制。

- `HardStageStats`
- `DecodeCycleResult`

### `_ebch_backends.py`
这里是真正的 BCH 后端抽象层。

它提供两条路：

- `GaloisBCHBackend`，作为参考实现
- `SyndromeLUTBCHBackend`，作为快速实现

如果你想换 BCH 实现，优先看这里。

### `_ebch_lut.py`
这里是 `syndrome_lut` 的建表逻辑。

它负责：

- 计算列 syndrome
- 建 syndrome 到错误位置的查找表
- 把稀疏查表转成更适合批量处理的数组

如果你想理解为什么 `syndrome_lut` 比 `galois` 快，读这里。

## 读代码时的两个主链路

### 编码链路

```text
encoder.py: encode_input_block()
  -> _encoder_window.py: assemble_front_bits()
  -> ebch.py: encode()
  -> _encoder_window.py: write_back_bits()
  -> _encoder_window.py: emit_output_block()
```

### 解码链路

```text
decoder.py: push_received_output_block()
  -> _decoder_window.py: load_block_to_bottom()
  -> _decoder_stages.py: run_all_hard_stages()
  -> _decoder_window.py: assemble_component_codeword()
  -> ebch.py: decode()
  -> _decoder_window.py: write_component_codeword()
  -> _decoder_window.py: emit_top_block()
```

## 你可以怎么用这份导读

- 想先懂大结构，先读 `config.py -> ebch.py -> encoder.py -> decoder.py`
- 想改编码窗口，读 `_encoder_window.py`
- 想改解码窗口和 stage，读 `_decoder_window.py -> _decoder_stages.py`
- 想改 BCH 后端，读 `_ebch_backends.py -> _ebch_lut.py`

## 一句话总结

`ebch.py` 负责“码本身”，`encoder.py` 负责“怎么拼块”，`decoder.py` 负责“怎么把块解回来”，而所有 `_xxx.py` 都是在给这三层主入口提供更清晰的内部实现。
