# syndrome_lut BCH 技术说明

## 1. 这份文档回答什么问题
这份文档专门解释当前项目中的 `syndrome_lut` BCH 后端：
- `syndrome` 是什么
- 为什么这里可以把它压成一个 16 bit 整数
- `column_syndromes / packed_to_bits / decode_lut` 三张表分别存什么
- 这三张表如何配合完成编码和解码
- 为什么这种方法在 `BCH(255,239,t=2)` 上特别有效

对应实现文件：
- `ofec/codec/ebch.py`

## 2. 什么是 syndrome
对线性分组码来说，收到一个比特向量 `r` 后，可以用校验矩阵 `H` 计算：

```text
s = H * r^T
```

这里的运算都在 `GF(2)` 上，也就是按位异或。

可以把 syndrome 理解成：

- 如果 `r` 是合法码字，那么 `s = 0`
- 如果 `r` 里有错误，那么 `s != 0`
- `s` 不只是“报错”，它还携带了“错误模式”的指纹信息

直观上：
- 无错：`syndrome = 0`
- 单错：`syndrome = 那一位对应的列`
- 双错：`syndrome = 两列的异或`

这就是查表解码能成立的根本原因。

## 3. 为什么这里的 syndrome 恰好是 16 bit
当前内部 BCH 是：

```text
BCH(255,239,t=2)
```

因此：

- 码长 `n = 255`
- 信息位数 `k = 239`
- 冗余位数 `n-k = 16`

对这个 BCH 码来说，syndrome 的维数就是 `16`。  
所以当前实现里可以直接把 syndrome 打包成一个 `uint16` 整数。

例如：

```text
syndrome = 5
```

写成二进制是：

```text
0000 0000 0000 0101
```

它展开后对应的 syndrome bit 向量就是：

```text
[1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

当前代码里 `packed_to_bits[5]` 就是这个结果。

## 4. 三张表分别是什么

### 4.1 `column_syndromes`
含义：
- 长度为 `255`
- 第 `i` 项表示“第 `i` 个 BCH 比特发生单错时，对应的 syndrome”

当前实现里：
- 类型：`np.ndarray(shape=(255,), dtype=np.uint16)`
- 实际数据量：`255 * 2 bytes = 510 bytes`

它相当于校验矩阵 `H` 的每一列，只不过列向量被压成了一个 `uint16`。

几个真实样例：

```text
column_syndromes[0]   = 36333
column_syndromes[1]   = 38455
column_syndromes[2]   = 41347
column_syndromes[239] = 1
column_syndromes[240] = 2
column_syndromes[254] = 32768
```

最后这几个值非常关键：
- `239..254` 正好是最后 16 个 BCH parity 位
- 它们对应的 syndrome 分别是 `1, 2, 4, ..., 32768`
- 这说明系统码的最后 16 列正好就是单位阵列

### 4.2 `packed_to_bits`
含义：
- 把一个 `uint16` 形式的 syndrome 展开成 16 个 bit

当前实现里：
- 类型：`np.ndarray(shape=(65536, 16), dtype=np.uint8)`
- 实际数据量约：`1 MB`

例如：

```text
packed_to_bits[5]    = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
packed_to_bits[4660] = [0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
```

它主要服务于编码阶段：  
先算出 syndrome，再直接把 syndrome 还原成 16 个 parity bit。

### 4.3 `decode_lut`
含义：
- 从 syndrome 直接查回错误位置

当前实现形式可以理解为：

```python
decode_lut = {
    0: (),
    syndrome_of_bit_0: (0,),
    syndrome_of_bit_1: (1,),
    syndrome_of_bits_0_1: (0, 1),
    ...
}
```

其中：
- `()` 表示无错
- `(i,)` 表示第 `i` 位单错
- `(i, j)` 表示第 `i, j` 位双错

当前条目数：

```text
1 + C(255,1) + C(255,2)
= 1 + 255 + 32385
= 32641
```

当前 Python `dict` 实现里，量级大约是几 MB，完全可以接受。

几个真实样例：

```text
decode_lut[0]     = ()
decode_lut[36333] = (0,)
decode_lut[38455] = (1,)
decode_lut[41347] = (2,)
decode_lut[7130]  = (0, 1)
decode_lut[11374] = (0, 2)
decode_lut[14260] = (1, 2)
```

其中：

```text
7130 = 36333 XOR 38455
```

也就是说：
- 如果 syndrome 等于 bit0 那一列和 bit1 那一列的异或
- 那么错误模式就是 `(0, 1)`

## 5. 三张表如何配合
下面这张 ASCII 示意图对应当前实现的核心数据流。

```text
                     +----------------------+
                     |  column_syndromes    |
                     |  长度 255            |
                     |  第 i 项 = 第 i 列   |
                     |  syndrome(uint16)    |
                     +----------+-----------+
                                |
               +----------------+----------------+
               |                                 |
               | 编码路径                         | 解码路径
               |                                 |
               v                                 v
     取所有 info=1 的列做 XOR              取所有 rx_bit=1 的列做 XOR
               |                                 |
               v                                 v
        syndrome(uint16)                   syndrome(uint16)
               |                                 |
               |                                 +--------------------+
               |                                                      |
               v                                                      v
  +--------------------------+                           +--------------------------+
  |  packed_to_bits          |                           |  decode_lut             |
  |  65536 x 16              |                           |  syndrome -> 错误位置   |
  |  syndrome -> 16 parity   |                           |  () / (i,) / (i,j)     |
  +-------------+------------+                           +-------------+------------+
                |                                                          |
                v                                                          v
      得到 16 个 BCH parity bit                                 翻转对应错误位，得到纠正结果
                |
                v
    拼成 [239 info | 16 BCH parity]
```

## 6. 建表过程是怎么做的
对应函数：
- `_build_syndrome_lut_tables()`

建表分成 4 步。

### 第 1 步：先拿 `galois` 当参考
这里不是运行时每次都依赖 `galois` 解码，而是：
- 只在初始化时借助 `galois` 生成一次参考 BCH 结构
- 然后把当前固定码型需要的 syndrome 信息抽出来

也就是说：
- `galois` 负责“离线建表”
- `syndrome_lut` 负责“在线高速运行”

### 第 2 步：生成 `column_syndromes`
对每个信息位 `idx = 0..238`：

1. 构造一个单位信息向量 `basis`
2. 只让第 `idx` 位为 `1`
3. 用 `galois` 做一次 `BCH(255,239)` 编码
4. 取编码结果最后 `16` 位 parity
5. 把这 16 个 parity bit 打包成一个 `uint16`

为什么这样就得到“第 idx 列的 syndrome”？

因为对系统码 `G = [I | P]` 而言，校验矩阵可写成：

```text
H = [P^T | I]
```

所以：
- 每个信息位对应的 syndrome，正好就是它引出的那一行 parity
- 每个 parity 位对应的 syndrome，就是单位阵的一列

### 第 3 步：补上最后 16 列
对 `239..254` 这些 parity 位，代码直接写：

```text
1, 2, 4, 8, ..., 32768
```

这对应 16 个标准基向量。

### 第 4 步：生成 `decode_lut`
先插入：

```text
0 -> ()
```

然后枚举：
- 所有单错位置 `i`
- 所有双错位置 `(i, j)`

把它们的 syndrome 都登记进去。

因为这里 `t=2`，所以“0 错 / 1 错 / 2 错”就是全部可纠错模式。

## 7. 编码阶段到底在做什么
对应函数：
- `SyndromeLUTBCHBackend.encode()`

输入：
- `239` 个信息 bit

流程：

1. 找出哪些信息位为 `1`
2. 从 `column_syndromes[:239]` 里取出这些列
3. 把这些列全部 XOR 起来
4. 得到一个 `16 bit syndrome`
5. 用 `packed_to_bits[syndrome]` 把它展开成 16 个 parity bit
6. 拼成：

```text
[239 个信息位 | 16 个 BCH parity 位]
```

这里看起来像是在“算 syndrome”，其实等价于直接求系统码的 parity。

## 8. 解码阶段到底在做什么
对应函数：
- `_compute_syndrome()`
- `SyndromeLUTBCHBackend.decode()`

输入：
- 一个接收的 `255 bit` BCH 码字

流程：

1. 找出哪些位置是 `1`
2. 取这些位置对应的 `column_syndromes`
3. 全部 XOR，得到接收码字的 syndrome
4. 用这个 syndrome 去 `decode_lut` 里查

分三种情况：

### 情况 1：查到 `()`
表示 syndrome 为 0，没有检测到可纠错误。

### 情况 2：查到 `(i,)`
表示第 `i` 位单错，翻转这一位即可。

### 情况 3：查到 `(i, j)`
表示第 `i, j` 位双错，翻转这两位即可。

### 情况 4：查不到
说明这个 syndrome 不属于 0/1/2 错可纠模式：
- 要么错误数超过 2
- 要么不是当前有界距离解码能处理的模式

这时返回解码失败。

## 9. 为什么它这么快
因为它把“运行时复杂算法”改成了“运行时轻量查表”。

传统通用 BCH 解码通常需要：
- syndrome 计算
- Berlekamp-Massey 或类似过程
- Chien search
- 更通用的 Galois 域运算

而当前 `syndrome_lut` 在线阶段基本只剩：
- 少量 XOR
- 一次哈希查表
- 0/1/2 次翻位

因此在当前固定参数下会非常快。

## 10. 为什么它不是通用方案
这套方法之所以成立，是因为当前参数非常友好：

- 固定码型：`BCH(255,239,t=2)`
- syndrome 只有 `16 bit`
- 只需要支持 `0/1/2` 错

如果改成更一般的参数，比如：
- 更大的 `t`
- 更长的 BCH
- 更大的 syndrome 维数

那么查表规模会迅速变大。

例如 `t=3` 时，仅三错模式数就会变成：

```text
C(255,3) = 2,731,135
```

这时就不再像现在这样轻巧。

## 11. 和外层 eBCH(256,239) 的关系
当前 `syndrome_lut` 只负责里面那层：

```text
BCH(255,239)
```

外层 `eBCH(256,239)` 的最后 1 位全局奇偶校验并没有消失，仍由 `EBCH256_239` 负责：
- `encode()`：在 BCH 255 位码字外再补 1 位整体 parity
- `decode()`：在 BCH 内层纠错之后，再结合外层 parity 做最终状态判定

所以：
- `syndrome_lut` 不是整个 eBCH 的全部
- 它替代的是内层 BCH 的 encode/decode 核心热点

## 12. 一句话总结
`syndrome_lut` 的本质是：

> 针对固定 `BCH(255,239,t=2)`，把所有可纠错模式的 syndrome 预先离线建表，运行时把 BCH 编码/解码问题降成 “XOR + 查表 + 翻位”。

这也是它能在当前项目里大幅提速的核心原因。
