from __future__ import annotations

"""eBCH(256,239) 对外入口。

这个文件保留：
- eBCH 的状态枚举和结果 dataclass
- 外层 256 位 eBCH 的语义封装
- 对不同 BCH 后端的统一调用入口

具体的 LUT 构造和 BCH 后端实现已经拆到私有模块，便于阅读和后续维护。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ofec.codec._ebch_backends import (
    BCHBackend,
    GaloisBCHBackend,
    SyndromeLUTBCHBackend,
    build_bch_backend,
)


class EBCHStatus(str, Enum):
    VALID_CODEWORD = "valid_codeword"
    CORRECTED = "corrected"
    DECODE_FAILURE = "decode_failure"


@dataclass
class EBCHDecodeResult:
    """一次 eBCH 解码的结构化结果。"""

    word: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    error_location: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    status: EBCHStatus
    bch_error_indicator: int
    parity_flip: int
    total_error_estimate: int | None


class EBCH256_239:
    """eBCH(256,239): BCH(255,239,t=2) plus one global parity bit."""

    def __init__(self, t: int = 2, backend: str | BCHBackend | None = None):
        self.n_bch = 255
        self.k = 239
        self.n_ebch = 256
        self.t = t
        self.backend = build_bch_backend(backend, self.n_bch, self.k)

    @staticmethod
    def _as_binary_vector(bits, expected_len: int) -> np.ndarray[tuple[int, ...], np.dtype[np.int32]]:
        arr = np.asarray(bits, dtype=np.int32).reshape(-1)
        if arr.size != expected_len:
            raise ValueError(f"Expected length {expected_len}, got {arr.size}")
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("Input must be a binary vector of 0/1")
        return arr

    @staticmethod
    def _parity_bit(bits: np.ndarray[tuple[int, ...], np.dtype[np.int32]]) -> int:
        return int(np.sum(bits) % 2)

    def _decode_inner_bch(
        self,
        cw: np.ndarray[tuple[int, ...], np.dtype[np.int32]],
    ) -> tuple[np.ndarray, np.ndarray, int, int, int | None]:
        """执行内层 `BCH(255,239)` 解码并补上外层 parity 判定所需信息。"""
        rx_base = cw[: self.n_bch]
        rx_ext = int(cw[self.n_bch])
        corrected_base, error_indicator = self.backend.decode(rx_base)

        if error_indicator == -1:
            return cw.copy(), np.zeros(self.n_ebch, dtype=np.int32), -1, 0, None

        error_poly = corrected_base ^ rx_base
        d = int(np.sum(error_poly))
        de = int((d + int(np.sum(cw))) % 2)
        total_error_estimate = d + de

        if total_error_estimate > self.t:
            return cw.copy(), np.zeros(self.n_ebch, dtype=np.int32), error_indicator, de, total_error_estimate

        out = np.zeros(self.n_ebch, dtype=np.int32)
        out[: self.n_bch] = corrected_base
        out[self.n_bch] = rx_ext ^ de

        error_location = np.zeros(self.n_ebch, dtype=np.int32)
        error_location[: self.n_bch] = error_poly
        error_location[self.n_bch] = de
        return out, error_location, error_indicator, de, total_error_estimate

    def encode(
        self, info_bits: Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.int32]]:
        """先做 255 位 BCH 编码，再补 1 位整体奇偶校验。"""
        info = self._as_binary_vector(info_bits, self.k)
        bch_codeword = self.backend.encode(info)
        p = self._parity_bit(bch_codeword)
        return np.concatenate([bch_codeword, np.array([p], dtype=np.int32)])

    def encode_many(
        self,
        info_batch: Sequence[Sequence[int]] | np.ndarray,
    ) -> np.ndarray:
        batch = np.asarray(info_batch, dtype=np.int32)
        if batch.ndim != 2 or batch.shape[1] != self.k:
            raise ValueError(f"Expected shape (batch, {self.k}), got {batch.shape}")
        if not np.all((batch == 0) | (batch == 1)):
            raise ValueError("Input must be a binary matrix of 0/1")

        bch_codewords = self.backend.encode_many(batch)
        parity = (np.sum(bch_codewords, axis=1, keepdims=True) & 1).astype(np.int32)
        return np.concatenate([bch_codewords, parity], axis=1)

    def decode(
        self, codeword: Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    ) -> EBCHDecodeResult:
        """解 256 位 eBCH 码字，并输出三态解码结果。"""
        cw = self._as_binary_vector(codeword, self.n_ebch)
        word, error_location, error_indicator, parity_flip, total_error_estimate = self._decode_inner_bch(cw)

        if error_indicator == -1 or (
            total_error_estimate is not None and total_error_estimate > self.t
        ):
            return EBCHDecodeResult(
                word=word,
                error_location=error_location,
                status=EBCHStatus.DECODE_FAILURE,
                bch_error_indicator=error_indicator,
                parity_flip=parity_flip,
                total_error_estimate=total_error_estimate,
            )

        status = (
            EBCHStatus.VALID_CODEWORD
            if error_indicator == 0 and parity_flip == 0
            else EBCHStatus.CORRECTED
        )
        return EBCHDecodeResult(
            word=word,
            error_location=error_location,
            status=status,
            bch_error_indicator=error_indicator,
            parity_flip=parity_flip,
            total_error_estimate=total_error_estimate,
        )

    def decode_many(
        self,
        codeword_batch: Sequence[Sequence[int]] | np.ndarray,
    ) -> list[EBCHDecodeResult]:
        batch = np.asarray(codeword_batch, dtype=np.int32)
        if batch.ndim != 2 or batch.shape[1] != self.n_ebch:
            raise ValueError(f"Expected shape (batch, {self.n_ebch}), got {batch.shape}")
        if not np.all((batch == 0) | (batch == 1)):
            raise ValueError("Input must be a binary matrix of 0/1")

        corrected_base_batch, indicators = self.backend.decode_many(batch[:, : self.n_bch])
        results: list[EBCHDecodeResult] = []
        for idx in range(batch.shape[0]):
            cw = batch[idx]
            error_indicator = int(indicators[idx])
            if error_indicator == -1:
                results.append(
                    EBCHDecodeResult(
                        word=cw.copy(),
                        error_location=np.zeros(self.n_ebch, dtype=np.int32),
                        status=EBCHStatus.DECODE_FAILURE,
                        bch_error_indicator=-1,
                        parity_flip=0,
                        total_error_estimate=None,
                    )
                )
                continue

            corrected_base = corrected_base_batch[idx]
            error_poly = corrected_base ^ cw[: self.n_bch]
            d = int(np.sum(error_poly))
            de = int((d + int(np.sum(cw))) % 2)
            total_error_estimate = d + de

            if total_error_estimate > self.t:
                results.append(
                    EBCHDecodeResult(
                        word=cw.copy(),
                        error_location=np.zeros(self.n_ebch, dtype=np.int32),
                        status=EBCHStatus.DECODE_FAILURE,
                        bch_error_indicator=error_indicator,
                        parity_flip=de,
                        total_error_estimate=total_error_estimate,
                    )
                )
                continue

            word = np.zeros(self.n_ebch, dtype=np.int32)
            word[: self.n_bch] = corrected_base
            word[self.n_bch] = int(cw[self.n_bch]) ^ de

            error_location = np.zeros(self.n_ebch, dtype=np.int32)
            error_location[: self.n_bch] = error_poly
            error_location[self.n_bch] = de
            status = (
                EBCHStatus.VALID_CODEWORD
                if error_indicator == 0 and de == 0
                else EBCHStatus.CORRECTED
            )
            results.append(
                EBCHDecodeResult(
                    word=word,
                    error_location=error_location,
                    status=status,
                    bch_error_indicator=error_indicator,
                    parity_flip=de,
                    total_error_estimate=total_error_estimate,
                )
            )
        return results


__all__ = [
    "BCHBackend",
    "GaloisBCHBackend",
    "SyndromeLUTBCHBackend",
    "build_bch_backend",
    "EBCHStatus",
    "EBCHDecodeResult",
    "EBCH256_239",
]
