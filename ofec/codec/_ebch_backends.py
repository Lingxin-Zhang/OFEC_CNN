from __future__ import annotations

"""BCH 后端实现集合。

这个模块的职责是把“如何做 BCH encode/decode”从 `EBCH256_239` 主入口里拆出来：
- `GaloisBCHBackend` 负责参考实现
- `SyndromeLUTBCHBackend` 负责当前项目中的高速固定参数实现
"""

from typing import Protocol

import numpy as np

from ofec.codec._ebch_lut import (
    build_galois_reference,
    build_syndrome_lut_tables,
    xor_reduce_uint16,
)


class BCHBackend(Protocol):
    """BCH 后端协议，便于 `EBCH256_239` 统一调用。"""

    def encode(self, info: np.ndarray) -> np.ndarray:
        ...

    def decode(self, rx_base: np.ndarray) -> tuple[np.ndarray, int]:
        ...

    def encode_many(self, info_batch: np.ndarray) -> np.ndarray:
        ...

    def decode_many(self, rx_base_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ...


class GaloisBCHBackend:
    """Reference BCH backend backed by the galois package."""

    def __init__(self, n_bch: int, k: int):
        self._gf2, self._bch = build_galois_reference(n_bch, k)

    def encode(self, info: np.ndarray) -> np.ndarray:
        return np.asarray(self._bch.encode(info), dtype=np.int32)

    def decode(self, rx_base: np.ndarray) -> tuple[np.ndarray, int]:
        rx_base_gf = self._gf2(rx_base)
        try:
            corrected_base_gf, error_indicator = self._bch.decode(
                rx_base_gf, output="codeword", errors=True
            )
            corrected_base = np.asarray(corrected_base_gf, dtype=np.int32)
        except TypeError:
            decoded_msg_gf, error_indicator = self._bch.decode(
                rx_base_gf, errors=True
            )
            if error_indicator == -1:
                corrected_base = rx_base.copy()
            else:
                corrected_base = np.asarray(
                    self._bch.encode(np.asarray(decoded_msg_gf, dtype=np.int32)),
                    dtype=np.int32,
                )
        return corrected_base, int(error_indicator)

    def encode_many(self, info_batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(info_batch, dtype=np.int32)
        return np.stack([self.encode(info) for info in batch], axis=0)

    def decode_many(self, rx_base_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        batch = np.asarray(rx_base_batch, dtype=np.int32)
        corrected_words = []
        indicators = []
        for word in batch:
            corrected, indicator = self.decode(word)
            corrected_words.append(corrected)
            indicators.append(indicator)
        return np.stack(corrected_words, axis=0), np.asarray(indicators, dtype=np.int32)


class SyndromeLUTBCHBackend:
    """Fast BCH(255,239,t=2) backend using a bounded-distance syndrome lookup table."""

    def __init__(self, n_bch: int, k: int):
        self._k = k
        self._parity_bits = n_bch - k
        self._pack_weights = (1 << np.arange(self._parity_bits, dtype=np.uint16)).astype(np.uint16)
        self._tables = build_syndrome_lut_tables(n_bch, k)

    def _compute_syndrome(self, word: np.ndarray) -> int:
        """把一个 255 bit BCH 码字压成 `uint16` syndrome。"""
        mask = np.asarray(word, dtype=np.int32).reshape(-1).astype(bool, copy=False)
        return int(xor_reduce_uint16(self._tables.column_syndromes[mask]))

    def _compute_syndromes_many(self, words: np.ndarray) -> np.ndarray:
        batch = np.asarray(words, dtype=np.int32)
        syndrome_bits = (batch @ self._tables.column_syndrome_bits) & 1
        return (syndrome_bits.astype(np.uint16) * self._pack_weights).sum(axis=1, dtype=np.uint16)

    def encode(self, info: np.ndarray) -> np.ndarray:
        """系统码编码：先求 syndrome，再直接展开成 parity。"""
        info_bits = np.asarray(info, dtype=np.int32).reshape(-1)
        syndrome = int(
            xor_reduce_uint16(
                self._tables.column_syndromes[: self._k][
                    info_bits.astype(bool, copy=False)
                ]
            )
        )
        parity = self._tables.packed_to_bits[syndrome].astype(np.int32, copy=False)
        return np.concatenate([info_bits.copy(), parity])

    def encode_many(self, info_batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(info_batch, dtype=np.int32)
        syndrome_bits = (batch @ self._tables.column_syndrome_bits[: self._k]) & 1
        parity = syndrome_bits.astype(np.int32, copy=False)
        return np.concatenate([batch.copy(), parity], axis=1)

    def decode(self, rx_base: np.ndarray) -> tuple[np.ndarray, int]:
        """有界距离查表解码。

        - 命中 `()` 表示无错
        - 命中 `(i,)` 或 `(i,j)` 表示对应的 1/2 错位置
        - 未命中表示当前 syndrome 不属于可纠模式
        """
        corrected = np.asarray(rx_base, dtype=np.int32).reshape(-1).copy()
        syndrome = self._compute_syndrome(corrected)
        error_positions = self._tables.decode_lut.get(syndrome)
        if error_positions is None:
            return corrected, -1
        if error_positions:
            corrected[np.asarray(error_positions, dtype=np.int32)] ^= 1
        return corrected, len(error_positions)

    def decode_many(self, rx_base_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        batch = np.asarray(rx_base_batch, dtype=np.int32)
        corrected = batch.copy()
        syndromes = self._compute_syndromes_many(corrected)
        counts = self._tables.decode_counts[syndromes.astype(np.int32)].astype(np.int32, copy=False)
        positions = self._tables.decode_positions[syndromes.astype(np.int32)]

        one_error = counts == 1
        if np.any(one_error):
            row_idx = np.nonzero(one_error)[0]
            corrected[row_idx, positions[one_error, 0]] ^= 1

        two_error = counts == 2
        if np.any(two_error):
            row_idx = np.nonzero(two_error)[0]
            corrected[row_idx, positions[two_error, 0]] ^= 1
            corrected[row_idx, positions[two_error, 1]] ^= 1

        indicators = counts.copy()
        indicators[counts < 0] = -1
        return corrected, indicators


def build_bch_backend(backend: str | BCHBackend | None, n_bch: int, k: int) -> BCHBackend:
    """根据配置名或现成对象返回 BCH 后端实例。"""
    if backend is None:
        backend = "syndrome_lut"
    if isinstance(backend, str):
        if backend == "galois":
            return GaloisBCHBackend(n_bch, k)
        if backend == "syndrome_lut":
            return SyndromeLUTBCHBackend(n_bch, k)
        raise ValueError(f"Unsupported BCH backend {backend!r}")
    return backend
