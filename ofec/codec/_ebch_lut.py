from __future__ import annotations

"""`syndrome_lut` BCH 后端所需的查表数据构建逻辑。

这里专门负责：
- 用 `galois` 作为参考后端生成固定码型的列 syndrome
- 构造 syndrome 打包/展开表
- 构造 0/1/2 错模式对应的 decode 查找表

运行期的高频 encode/decode 不在这里做，避免把“初始化建表”和“在线运行”混在一起。
"""

from dataclasses import dataclass
from functools import lru_cache

import galois
import numpy as np


@dataclass(frozen=True)
class SyndromeLUTTables:
    """`syndrome_lut` 后端运行时需要持有的三张核心表。"""

    column_syndromes: np.ndarray
    column_syndrome_bits: np.ndarray
    packed_to_bits: np.ndarray
    decode_lut: dict[int, tuple[int, ...]]
    decode_counts: np.ndarray
    decode_positions: np.ndarray


def pack_bits_to_uint16(bits: np.ndarray) -> np.uint16:
    packed = 0
    for idx, bit in enumerate(np.asarray(bits, dtype=np.int32).reshape(-1)):
        packed |= (int(bit) & 1) << idx
    return np.uint16(packed)


def xor_reduce_uint16(values: np.ndarray) -> np.uint16:
    if values.size == 0:
        return np.uint16(0)
    return np.bitwise_xor.reduce(values.astype(np.uint16, copy=False), dtype=np.uint16)


@lru_cache(maxsize=None)
def build_galois_reference(n_bch: int, k: int) -> tuple[object, object]:
    gf2 = galois.GF(2)
    bch = galois.BCH(n_bch, k)
    return gf2, bch


def _build_column_syndromes(n_bch: int, k: int) -> np.ndarray:
    """构造长度为 `n_bch` 的列 syndrome 数组。

    前 `k` 列来自系统码信息位的参考编码结果；
    后 `n_bch-k` 列对应 parity 位，本身就是单位阵列。
    """
    _, bch = build_galois_reference(n_bch, k)
    parity_bits = n_bch - k
    column_syndromes = np.zeros(n_bch, dtype=np.uint16)
    basis = np.zeros(k, dtype=np.int32)

    for idx in range(k):
        basis.fill(0)
        basis[idx] = 1
        codeword = np.asarray(bch.encode(basis), dtype=np.int32)
        column_syndromes[idx] = pack_bits_to_uint16(codeword[k:])

    for parity_idx in range(parity_bits):
        column_syndromes[k + parity_idx] = np.uint16(1 << parity_idx)

    return column_syndromes


def _build_packed_to_bits(parity_bits: int) -> np.ndarray:
    """构造 `uint16 syndrome -> parity bit 向量` 的展开表。"""
    packed_to_bits = np.zeros((1 << parity_bits, parity_bits), dtype=np.uint8)
    for packed in range(1 << parity_bits):
        for bit_idx in range(parity_bits):
            packed_to_bits[packed, bit_idx] = (packed >> bit_idx) & 1
    return packed_to_bits


def _build_column_syndrome_bits(column_syndromes: np.ndarray, parity_bits: int) -> np.ndarray:
    """展开成 `n_bch x parity_bits` 的 syndrome bit 矩阵，供批量 GF(2) 乘法使用。"""
    return _build_packed_to_bits(parity_bits)[column_syndromes.astype(np.int32)]


def _build_decode_lut(column_syndromes: np.ndarray) -> dict[int, tuple[int, ...]]:
    """构造 `syndrome -> 错误位置` 查找表。

    当前只覆盖 0 错、1 错、2 错模式，因为目标 BCH 是 `t=2`。
    """
    n_bch = int(column_syndromes.size)
    decode_lut: dict[int, tuple[int, ...]] = {0: ()}

    for idx in range(n_bch):
        syndrome = int(column_syndromes[idx])
        if syndrome in decode_lut:
            raise RuntimeError(f"Unexpected single-error syndrome collision at bit {idx}.")
        decode_lut[syndrome] = (idx,)

    for first in range(n_bch):
        first_syndrome = int(column_syndromes[first])
        for second in range(first + 1, n_bch):
            syndrome = first_syndrome ^ int(column_syndromes[second])
            if syndrome in decode_lut:
                raise RuntimeError(
                    f"Unexpected double-error syndrome collision at bits {(first, second)}."
                )
            decode_lut[syndrome] = (first, second)

    return decode_lut


def _build_dense_decode_arrays(
    decode_lut: dict[int, tuple[int, ...]],
    parity_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """把 Python dict 形式的 decode LUT 展开成定长数组，便于批量查找。"""
    size = 1 << parity_bits
    counts = np.full(size, fill_value=-1, dtype=np.int16)
    positions = np.full((size, 2), fill_value=-1, dtype=np.int16)

    for syndrome, error_positions in decode_lut.items():
        counts[syndrome] = len(error_positions)
        for idx, pos in enumerate(error_positions[:2]):
            positions[syndrome, idx] = pos
    return counts, positions


@lru_cache(maxsize=None)
def build_syndrome_lut_tables(n_bch: int, k: int) -> SyndromeLUTTables:
    """按固定 BCH 参数构造并缓存三张 LUT。"""
    parity_bits = n_bch - k
    if parity_bits > 16:
        raise ValueError("Syndrome LUT backend currently supports at most 16 parity bits.")

    column_syndromes = _build_column_syndromes(n_bch, k)
    column_syndrome_bits = _build_column_syndrome_bits(column_syndromes, parity_bits)
    packed_to_bits = _build_packed_to_bits(parity_bits)
    decode_lut = _build_decode_lut(column_syndromes)
    decode_counts, decode_positions = _build_dense_decode_arrays(decode_lut, parity_bits)
    return SyndromeLUTTables(
        column_syndromes=column_syndromes,
        column_syndrome_bits=column_syndrome_bits,
        packed_to_bits=packed_to_bits,
        decode_lut=decode_lut,
        decode_counts=decode_counts,
        decode_positions=decode_positions,
    )
