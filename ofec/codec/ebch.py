from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import galois


class EBCHStatus(str, Enum):
    VALID_CODEWORD = "valid_codeword"
    CORRECTED = "corrected"
    DECODE_FAILURE = "decode_failure"


@dataclass
class EBCHDecodeResult:
    word: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    error_location: np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    status: EBCHStatus
    bch_error_indicator: int
    parity_flip: int
    total_error_estimate: int | None


class EBCH256_239:
    """eBCH(256,239)：BCH(255,239,t=2) + 1 位整体奇偶位，三态译码输出。"""

    def __init__(self, t: int = 2):
        self.n_bch = 255
        self.k = 239
        self.n_ebch = 256
        self.t = t
        self.GF2 = galois.GF(2)
        self.bch = galois.BCH(self.n_bch, self.k)

    @staticmethod
    def _as_binary_vector(bits, expected_len: int) -> np.ndarray[tuple[int, ...], np.dtype[np.int32]]:
        """校验并转换为 int32 二进制向量。输入任意 array-like + 期望长度，输出 ndarray(expected_len,)。"""
        arr = np.asarray(bits, dtype=np.int32).reshape(-1)
        if arr.size != expected_len:
            raise ValueError(f"Expected length {expected_len}, got {arr.size}")
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("Input must be a binary vector of 0/1")
        return arr

    @staticmethod
    def _parity_bit(bits: np.ndarray[tuple[int, ...], np.dtype[np.int32]]) -> int:
        """计算整体奇偶位（所有 bit 之和 mod 2）。输入 ndarray，输出 0 或 1。"""
        return int(np.sum(bits) % 2)

    def encode(
        self, info_bits: Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.int32]]:
        """编码 239 bit 信息为 256 bit eBCH 码字。输入 ndarray(239,)，输出 ndarray(256,)。"""
        info = self._as_binary_vector(info_bits, self.k)
        bch_codeword = np.asarray(self.bch.encode(info), dtype=np.int32)
        p = self._parity_bit(bch_codeword)
        return np.concatenate([bch_codeword, np.array([p], dtype=np.int32)])

    def decode(
        self, codeword: Sequence[int] | np.ndarray[tuple[int, ...], np.dtype[np.int32]]
    ) -> EBCHDecodeResult:
        """译码 256 bit 接收码字，返回三态 EBCHDecodeResult。输入 ndarray(256,)，输出 EBCHDecodeResult。"""
        cw = self._as_binary_vector(codeword, self.n_ebch)

        rx_base = cw[: self.n_bch]
        rx_ext = int(cw[self.n_bch])

        rx_base_gf = self.GF2(rx_base)

        try:
            corrected_base_gf, error_indicator = self.bch.decode(
                rx_base_gf, output="codeword", errors=True
            )
            corrected_base = np.asarray(corrected_base_gf, dtype=np.int32)
        except TypeError:
            decoded_msg_gf, error_indicator = self.bch.decode(
                rx_base_gf, errors=True
            )
            if error_indicator == -1:
                corrected_base = rx_base.copy()
            else:
                corrected_base = np.asarray(
                    self.bch.encode(np.asarray(decoded_msg_gf, dtype=np.int32)),
                    dtype=np.int32,
                )  # type: ignore[misc]

        if int(error_indicator) == -1:
            return EBCHDecodeResult(
                word=cw.copy(),
                error_location=np.zeros(self.n_ebch, dtype=np.int32),
                status=EBCHStatus.DECODE_FAILURE,
                bch_error_indicator=-1,
                parity_flip=0,
                total_error_estimate=None,
            )

        error_poly = corrected_base ^ rx_base
        d = int(np.sum(error_poly))
        de = int((d + int(np.sum(cw))) % 2)

        if d + de > self.t:
            return EBCHDecodeResult(
                word=cw.copy(),
                error_location=np.zeros(self.n_ebch, dtype=np.int32),
                status=EBCHStatus.DECODE_FAILURE,
                bch_error_indicator=int(error_indicator),
                parity_flip=de,
                total_error_estimate=d + de,
            )

        out = np.zeros(self.n_ebch, dtype=np.int32)
        out[: self.n_bch] = corrected_base
        out[self.n_bch] = rx_ext ^ de

        error_location = np.zeros(self.n_ebch, dtype=np.int32)
        error_location[: self.n_bch] = error_poly
        error_location[self.n_bch] = de

        if int(error_indicator) == 0 and de == 0:
            status = EBCHStatus.VALID_CODEWORD
        else:
            status = EBCHStatus.CORRECTED

        return EBCHDecodeResult(
            word=out,
            error_location=error_location,
            status=status,
            bch_error_indicator=int(error_indicator),
            parity_flip=de,
            total_error_estimate=d + de,
        )
