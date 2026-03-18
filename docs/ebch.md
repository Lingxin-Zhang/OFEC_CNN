# ebch.py — eBCH(256,239) 编解码器

## 概述

eBCH(256,239) = BCH(255,239,t=2) + 1 位整体奇偶校验位。
译码采用扩展奇偶一致性校验，将三态输出（VALID / CORRECTED / DECODE_FAILURE）映射到 `EBCHStatus`。

---

## 数据结构

### `EBCHStatus`（str Enum）

三态译码状态：
- `VALID_CODEWORD`：BCH 指示 0 错误，且扩展奇偶一致（无需纠正）
- `CORRECTED`：BCH 成功纠正，或仅奇偶位翻转
- `DECODE_FAILURE`：BCH 返回 -1，或 d + de > t

### `EBCHDecodeResult`（dataclass）

| 字段 | 类型 | 含义 |
|------|------|------|
| `word` | `ndarray(256,)` | 译码后码字（失败时原样返回） |
| `error_location` | `ndarray(256,)` | 0/1 错误掩码（失败时全零） |
| `status` | `EBCHStatus` | 三态结果 |
| `bch_error_indicator` | `int` | galois 返回的错误数 0..t 或 -1 |
| `parity_flip` | `int` | 0/1，扩展奇偶位 de 是否翻转 |
| `total_error_estimate` | `int \| None` | d + de，失败时为 None |

---

## 类 `EBCH256_239`

构造：`EBCH256_239(t=2)`

### `__init__(t=2)`
- 初始化 BCH(255,239) 码，设置 GF(2) 域。
- 入参 `t`：纠错能力（默认 2）

### `encode(info_bits) → ndarray(256,)`
- 对 239 bit 信息序列编码为 256 bit eBCH 码字。
- 输入：`info_bits` shape `(239,)` int32 {0,1}
- 输出：`[BCH_255bit | parity_1bit]` shape `(256,)` int32

### `decode(codeword) → EBCHDecodeResult`
- 对 256 bit 接收码字译码，返回三态结果。
- 输入：`codeword` shape `(256,)` int32 {0,1}
- 输出：`EBCHDecodeResult`，含校正后码字、错误掩码、状态

---

## 私有方法

### `_as_binary_vector(bits, expected_len) → ndarray`
- 将任意输入转为 int32 二进制向量并校验长度与取值范围。
- 输入：`bits` 任意 array-like；`expected_len` int
- 输出：`ndarray(expected_len,)` int32

### `_parity_bit(bits) → int`
- 计算 bits 序列的整体奇偶位（所有 bit 之和 mod 2）。
- 输入：`bits` ndarray
- 输出：`0` 或 `1`
