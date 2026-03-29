# `ofec/codec` 续读指南

这份文档是给你读完 `codec_code_guide.md` 之后用的。它专门讲 `ofec/codec` 下面那些“更细的文件”应该怎么继续看，哪些是入口，哪些是内部细节，改哪里会影响什么。

## 先看模块边界

`ofec/codec` 可以分成三层。

- 第一层是对外入口：`config.py`、`ebch.py`、`encoder.py`、`decoder.py`
- 第二层是窗口和阶段实现：`_encoder_window.py`、`_decoder_window.py`、`_decoder_stages.py`
- 第三层是 BCH 细节：`_ebch_backends.py`、`_ebch_lut.py`

如果你要改功能，通常先碰第一层；如果你要优化性能，通常要下沉到第二层或第三层。

## 继续读的顺序

1. [config.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/config.py)
2. [ebch.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/ebch.py)
3. [_ebch_backends.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_ebch_backends.py)
4. [_ebch_lut.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_ebch_lut.py)
5. [encoder.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/encoder.py)
6. [_encoder_window.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_encoder_window.py)
7. [decoder.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/decoder.py)
8. [_decoder_types.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_decoder_types.py)
9. [_decoder_window.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_decoder_window.py)
10. [_decoder_stages.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/_decoder_stages.py)
11. [__init__.py](/d:/PKU/OFEC/project/ofec-0.1.0/ofec/codec/__init__.py)

## 每个文件该怎么看

### `config.py`
先看参数，再看实现。

这里的 `OFECConfig` 只定义规模常量，不负责流程。

- `N`
- `B`
- `G`
- `K_component`
- `N_component`

如果你后面看到 `128 / 16 / 2 / 239 / 256` 这些数字，不要猜，回这里查。

### `ebch.py`
这里是 BCH 对外 API。

你应该先确认：

- `EBCHStatus` 怎么表示成功、纠错、失败
- `EBCHDecodeResult` 返回哪些字段
- `EBCH256_239.encode()` 和 `decode()` 的输入输出格式
- `encode_many()` / `decode_many()` 怎么批量工作

如果你要换 BCH 后端，先别看窗口类，先看这里和 `_ebch_backends.py`。

### `_ebch_backends.py`
这里是 BCH 后端协议层。

建议先看：

- `BCHBackend`
- `GaloisBCHBackend`
- `SyndromeLUTBCHBackend`
- `build_bch_backend()`

读这份文件时，重点不是 API 名字，而是两件事：

- 哪些方法是单条路径
- 哪些方法已经支持批量路径

如果你后面想接 `AFF3CT`、`Cython`、`Numba` 或 GPU，这里最先改。

### `_ebch_lut.py`
这里是 `syndrome_lut` 的“怎么算出来”的地方。

如果你第一次读，按这个顺序看：

1. `build_galois_reference()`
2. `pack_bits_to_uint16()`
3. `_build_column_syndromes()`
4. `_build_decode_lut()`
5. `_build_dense_decode_arrays()`
6. `build_syndrome_lut_tables()`

你会看到三类核心表：

- `column_syndromes`
- `packed_to_bits`
- `decode_lut`

如果你想理解为什么快速后端是可行的，这里是最值得读的文件。

### `encoder.py`
这里是 encoder 的主逻辑。

建议关注：

- `OFECSingleEncoder.__init__()`
- `OFECSingleEncoder.encode_input_block()`
- `OFECSingleEncoder._build_component_info_bits()`
- `OFECSingleEncoder._build_component_info_bits_batch()`
- `OFECSingleEncoder.export_state()` 和 `import_state()`

如果你要改输入块格式、输出块格式、或者把更多逻辑批处理化，先看这里。

### `_encoder_window.py`
这里是 encoder 的状态窗口。

它的核心职责是：

- 存储窗口状态
- 把逻辑行映射到物理行
- 读 front bits
- 写 back bits
- 批量读写

如果你只想弄清楚“一个 4096 bit 块到底怎么被放进窗口里”，就看这里。

### `decoder.py`
这里是 decoder 主入口。

最先看这些方法：

- `__init__()`
- `reset()`
- `push_received_output_block()`
- `decode_stream()`
- `export_state()`
- `import_state()`

读这里时，重点不是细节数组，而是流程：

- 输入块怎么进入窗口
- 什么时候开始 hard stage
- 什么时候输出一个解码块
- 什么时候 flush

### `_decoder_types.py`
这里只放数据结构。

你只需要知道两个 dataclass：

- `HardStageStats`
- `DecodeCycleResult`

如果你在别的代码里看到这两个类型，就说明那段代码在记录 stage 统计或单次解码循环结果。

### `_decoder_window.py`
这里是 decoder 的状态窗口。

读这里时，先抓住四个动作：

- `load_block_to_bottom()`
- `assemble_component_codeword()`
- `write_component_codeword()`
- `emit_top_block()`

如果你想改窗口布局、行坐标、或者批量组装写回，就看这里。

### `_decoder_stages.py`
这里是 hard stage 的控制器。

重点看：

- `run_one_hard_stage()`
- `run_all_hard_stages()`

它决定了：

- 一个 stage 处理哪些行
- 什么时候调用 `ebch.decode()`
- 什么时候批量调用 `decode_many()`
- 统计如何汇总到 `HardStageStats`

如果你要研究并行化或者 batched decoder，这里很关键。

### `__init__.py`
这里不是算法文件，只是导出整理层。

它把 `codec` 的主类统一暴露出去，适合在外部代码里一把导入。

## 改代码时该去哪里

- 改参数规模，去 `config.py`
- 改 BCH 纠错逻辑，去 `ebch.py` 和 `_ebch_backends.py`
- 改 `syndrome_lut`，去 `_ebch_lut.py`
- 改 encoder 拼块方式，去 `encoder.py` 和 `_encoder_window.py`
- 改 decoder 主流程，去 `decoder.py`
- 改 stage 细节，去 `_decoder_stages.py`
- 改窗口布局，去 `_decoder_window.py`
- 改统计结构，去 `_decoder_types.py`

## 你可以如何继续往下读

如果你已经理解了总导读，下一步建议按这个节奏走：

1. 先在 `encoder.py` 里找到 `encode_input_block()`
2. 再在 `decoder.py` 里找到 `push_received_output_block()`
3. 接着看 `_encoder_window.py` 和 `_decoder_window.py`
4. 然后看 `_decoder_stages.py`
5. 最后回到 `_ebch_backends.py` 和 `_ebch_lut.py`

这样你会先理解“流程”，再理解“性能细节”。
