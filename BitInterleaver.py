"""BitInterleaver -- LDPC QAM-order bit interleaver / deinterleaver (block B05).

3GPP TS 38.212 clause 5.4.2.2 (bit interleaving).
For each code block of rate-matched length E (a multiple of modulation order Q_m):
  TX: f_{i + j*Q_m} = e_{i*(E/Q_m) + j},  i = 0..Q_m-1,  j = 0..E/Q_m-1
      (reshapes e as (Q_m, E/Q_m) row-major and reads out column-major).
  RX: inverse transpose on float64 soft LLRs (or hard bits).

6G-open parameters: supported modulation orders Q_m (NR: {1, 2, 4, 6, 8, 10} for
pi/2-BPSK, QPSK, 16QAM, 64QAM, 256QAM, 1024QAM; 6G may add 4096QAM Q_m=12 or non-uniform
BICM bit-to-symbol mappings).
"""
from __future__ import annotations
import numpy as np


class BitInterleaver:
    VALID_QM = (1, 2, 4, 6, 8, 10, 12)

    def __init__(self, Qm: int):
        if not isinstance(Qm, (int, np.integer)) or Qm not in self.VALID_QM:
            raise ValueError(f"Qm must be one of {self.VALID_QM}, got {Qm}")
        self.Qm = int(Qm)

    def _check_len(self, n: int) -> int:
        if n <= 0 or n % self.Qm != 0:
            raise ValueError(f"length E={n} must be a positive multiple of Qm={self.Qm}")
        return n // self.Qm

    # --- TX -------------------------------------------------------------------
    def interleave(self, e: np.ndarray) -> np.ndarray:
        """TX single CB: e (E uint8 bits) -> f (E uint8 bits)."""
        arr = np.asarray(e, dtype=np.uint8)
        if arr.ndim != 1:
            raise ValueError(f"expected 1-D array, got {arr.shape}")
        cols = self._check_len(arr.size)
        return arr.reshape(self.Qm, cols).T.reshape(-1).copy()

    def interleave_cbs(self, cbs: list[np.ndarray]) -> list[np.ndarray]:
        """TX list of C rate-matched code blocks -> list of C interleaved code blocks."""
        return [self.interleave(cb) for cb in cbs]

    # --- RX -------------------------------------------------------------------
    def deinterleave(self, f_llr: np.ndarray) -> np.ndarray:
        """RX single CB: f_llr (E float LLRs) -> e_llr (E float64 LLRs)."""
        arr = np.asarray(f_llr, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"expected 1-D LLR array, got {arr.shape}")
        cols = self._check_len(arr.size)
        return arr.reshape(cols, self.Qm).T.reshape(-1).copy()

    def deinterleave_cbs(self, cbs_llr: list[np.ndarray]) -> list[np.ndarray]:
        """RX list of C interleaved LLR blocks -> list of C deinterleaved LLR blocks."""
        return [self.deinterleave(llr) for llr in cbs_llr]
