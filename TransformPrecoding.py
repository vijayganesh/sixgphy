"""TransformPrecoding -- 3GPP NR DFT-s-OFDM transform precoding (block B15).

3GPP TS 38.211 clause 6.3.1.4 (transform precoding for PUSCH).
Applies unitary DFT of size M_sc per OFDM symbol per layer:
  y(l*M_sc + k) = (1 / sqrt(M_sc)) * sum_{m=0}^{M_sc-1} x(l*M_sc + m) * exp(-j*2*pi*m*k/M_sc)
RX applies the inverse unitary IDFT.

6G-open parameters: Medium (DFT-s-OFDM vs CP-OFDM waveform selection).
"""
from __future__ import annotations
import numpy as np


class TransformPrecoding:
    def __init__(self, m_sc: int):
        if m_sc <= 0 or m_sc % 12 != 0:
            raise ValueError(f"m_sc must be a positive multiple of 12, got {m_sc}")
        self.m_sc = int(m_sc)
        self._scale = np.sqrt(float(self.m_sc))

    # --- TX -------------------------------------------------------------------
    def precode(self, x: np.ndarray) -> np.ndarray:
        """TX: (..., N_sym * m_sc) complex128 -> unitary DFT along blocks of m_sc."""
        arr = np.asarray(x, dtype=np.complex128)
        if arr.shape[-1] == 0 or arr.shape[-1] % self.m_sc != 0:
            raise ValueError(f"last dim {arr.shape[-1]} must be > 0 and divisible by {self.m_sc}")
        n_sym = arr.shape[-1] // self.m_sc
        blk = arr.reshape(*arr.shape[:-1], n_sym, self.m_sc)
        out = np.fft.fft(blk, axis=-1) / self._scale
        return out.reshape(arr.shape)

    # --- RX -------------------------------------------------------------------
    def deprecode(self, y: np.ndarray) -> np.ndarray:
        """RX: (..., N_sym * m_sc) complex128 -> unitary IDFT along blocks of m_sc."""
        arr = np.asarray(y, dtype=np.complex128)
        if arr.shape[-1] == 0 or arr.shape[-1] % self.m_sc != 0:
            raise ValueError(f"last dim {arr.shape[-1]} must be > 0 and divisible by {self.m_sc}")
        n_sym = arr.shape[-1] // self.m_sc
        blk = arr.reshape(*arr.shape[:-1], n_sym, self.m_sc)
        out = np.fft.ifft(blk, axis=-1) * self._scale
        return out.reshape(arr.shape)
