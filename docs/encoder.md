# encoder.py — OFEC 编码器

## 概述

单路 OFEC encoder 将 3552 bit（= 32 × 111 fresh info bit）编码为 4096 bit（= 32 × 128）的输出块。
每个 component codeword 由 128 bit 历史前缀（front）+ 111 bit 新信息（fresh）+ 17 bit 奇偶（parity）= 256 bit 构成。
`OFECFourLaneEncoder` 以 1-bit round-robin 分发到 4 路 `OFECSingleEncoder`。

---

## 类 `OFECSingleEncoder`

构造：`OFECSingleEncoder(ebch, config=None)`

### `__init__(ebch, config=None)`
- 初始化 encoder，建立空的 V 字典和 block_index 计数器。
- 输入：`ebch` EBCH256_239 实例；`config` OFECConfig（默认值）

### `encode_input_block(u_block_bits) → ndarray(4096,)`
- 编码一个 3552 bit 输入块，输出 4096 bit OFEC 输出块；内部 block_index 自增。
- 输入：`u_block_bits` shape `(3552,)` int32
- 输出：`ndarray(4096,)` int32

### `get_component_codeword(R, r) → ndarray(256,)`
- 调试用：从 V 中拼出已编码的 component codeword。
- 输入：行索引 `R` int，位内行索引 `r` int（0..15）
- 输出：`ndarray(256,)` int32

---

## 私有方法

### `_as_binary_vector(bits, expected_len) → ndarray`
- 将输入转为 int32 二进制向量并校验。
- 输入：任意 array-like；`expected_len` int
- 输出：`ndarray(expected_len,)` int32

### `_get_v(R, C, r, c) → int`
- 读取 V[R,C,r,c]，未定义时返回 0。
- 输入：4 个坐标 int；输出：0 或 1

### `_set_v(R, C, r, c, value) → None`
- 写入 V[R,C,r,c]，值截断为 1 bit。
- 输入：4 个坐标 int + `value` int；无输出

### `_front_coord(R, r, k) → tuple(4)`
- 按公式(1)计算 component codeword 前半部分第 k bit 的 V 坐标。
- 输入：行 `R`，位内行 `r`，分量位索引 `k`（0..127）
- 输出：`(R', C, r', r)` 坐标 tuple

### `_back_coord(R, r, j) → tuple(4)`
- 按公式(2)计算 component codeword 后半部分第 j bit 的 V 坐标。
- 输入：行 `R`，位内行 `r`，分量位索引 `j`（0..127）
- 输出：`(R, C, r, c')` 坐标 tuple

### `_local_input_index(p, k) → int`
- 将输入块内行号 `p` 和 fresh info 位索引 `k` 映射为输入块的线性下标。
- 输入：`p` int（0..31），`k` int（0..110）；输出：线性下标 int

### `_build_component_info_bits(u_block, R, r) → ndarray(239,)`
- 为 component codeword (R,r) 组装 239 bit 信息序列 = [front 128 | fresh 111]。
- 输入：`u_block` ndarray(3552,)，行 `R`，位内行 `r`
- 输出：`ndarray(239,)` int32

### `_emit_output_block(P) → ndarray(4096,)`
- 将 V 中第 P 个输出块（行 2P, 2P+1）按标准顺序序列化为 4096 bit。
- 输入：块索引 `P` int；输出：`ndarray(4096,)` int32

---

## 类 `OFECFourLaneEncoder`

构造：`OFECFourLaneEncoder()`

### `split_coder_block(coder_block_bits) → list[ndarray(3552,)]`
- 将 14208 bit coder block 按 1-bit round-robin 拆为 4 路 3552 bit。
- 输入：`coder_block_bits` shape `(14208,)`；输出：长度为 4 的 list

### `encode_coder_block(coder_block_bits) → list[ndarray(4096,)]`
- 编码一个 14208 bit coder block，返回 4 路各 4096 bit 输出。
- 输入：`coder_block_bits` shape `(14208,)`；输出：长度为 4 的 list
