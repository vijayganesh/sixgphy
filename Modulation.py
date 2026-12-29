"""Modulation -- 3GPP NR QAM/BPSK mapper and soft LLR demapper (block B13).

3GPP TS 38.211 clause 5.1 (modulation mapper):
  - Qm = 1: pi/2-BPSK (5.1.1)
  - Qm = 2: QPSK (5.1.2)
  - Qm = 4: 16QAM (5.1.3)
  - Qm = 6: 64QAM (5.1.4)
  - Qm = 8: 256QAM (5.1.5)
All constellations are Gray-mapped and normalized to unit average symbol power (E[|s|^2] = 1).
RX demapper computes float64 LLRs: ln(P(b=0|y) / P(b=1|y)), where >0 = bit 0, <0 = bit 1.

6G-open parameters: supported modulation orders Qm (6G may add 1024QAM Qm=10 or 4096QAM Qm=12
and non-uniform / geometric shaping constellations).
"""
from __future__ import annotations
import numpy as np


def _pam_level(b: np.ndarray) -> np.ndarray:
    """Recursive Gray-coded PAM amplitude for bits b[..., 0..m-1] -> odd integers."""
    m = b.shape[-1]
    s = 1.0 - 2.0 * b[..., 0].astype(np.float64)
    if m == 1:
        return s
    return s * ((1 << (m - 1)) - _pam_level(b[..., 1:]))


class Modulation:
    VALID_QM = (1, 2, 4, 6, 8)
    NORM = {1: np.sqrt(2.0), 2: np.sqrt(2.0), 4: np.sqrt(10.0), 6: np.sqrt(42.0), 8: np.sqrt(170.0)}

    def __init__(self, Qm: int):
        if not isinstance(Qm, (int, np.integer)) or int(Qm) not in self.VALID_QM:
            raise ValueError(f"Qm must be one of {self.VALID_QM}, got {Qm}")
        self.Qm = int(Qm)
        self.norm = self.NORM[self.Qm]
        if self.Qm >= 2:
            # Precompute constellation lookup table (2^Qm points) and bit masks for soft demap
            n_pts = 1 << self.Qm
            bits = ((np.arange(n_pts)[:, None] >> np.arange(self.Qm - 1, -1, -1)) & 1).astype(np.uint8)
            self._lut = self._bits_to_syms(bits)
            self._bit_masks = [bits[:, k] == 0 for k in range(self.Qm)]

    def _bits_to_syms(self, b: np.ndarray) -> np.ndarray:
        """Map shape (..., Qm) uint8 bits -> complex128 symbols (for Qm >= 2)."""
        i_bits = b[..., 0::2]
        q_bits = b[..., 1::2]
        return (_pam_level(i_bits) + 1j * _pam_level(q_bits)) / self.norm

    # --- TX -------------------------------------------------------------------
    def map(self, bits: np.ndarray) -> np.ndarray:
        """TX: 1-D uint8 bits (length multiple of Qm) -> complex128 symbols."""
        arr = np.asarray(bits, dtype=np.uint8)
        if arr.ndim != 1 or arr.size == 0 or arr.size % self.Qm != 0:
            raise ValueError(f"bits must be 1-D with length > 0 and multiple of Qm={self.Qm}")
        if self.Qm == 1:
            s = 1.0 - 2.0 * arr.astype(np.float64)
            phase = np.where((np.arange(arr.size) & 1) == 1, 1j, 1.0)
            return phase * (s + 1j * s) / self.norm
        return self._bits_to_syms(arr.reshape(-1, self.Qm))

    # --- RX -------------------------------------------------------------------
    def demap(self, syms: np.ndarray, noise_var: float = 1.0, method: str = "maxlog") -> np.ndarray:
        """RX: complex128 symbols -> float64 LLRs (length len(syms) * Qm)."""
        y = np.asarray(syms, dtype=np.complex128)
        if y.ndim != 1 or y.size == 0:
            raise ValueError(f"expected non-empty 1-D symbol array, got {y.shape}")
        if noise_var <= 0:
            raise ValueError(f"noise_var must be positive, got {noise_var}")
        if method not in ("maxlog", "exact"):
            raise ValueError(f"method must be 'maxlog' or 'exact', got {method}")

        if self.Qm == 1:
            rot = np.where((np.arange(y.size) & 1) == 1, -1j, 1.0)
            y_derot = y * rot
            # d = (1 - 2*b) * (1 + j) / sqrt(2) -> projection onto (1+j)/sqrt(2) is (Re + Im)/sqrt(2)
            proj = (y_derot.real + y_derot.imag) / np.sqrt(2.0)
            return 4.0 * proj / noise_var

        # Distance squared |y - s|^2 for all constellation points: shape (N_sym, 2^Qm)
        d2 = np.abs(y[:, None] - self._lut[None, :]) ** 2
        llrs = np.empty((y.size, self.Qm), dtype=np.float64)
        inv_var = 1.0 / noise_var

        if method == "maxlog":
            for k in range(self.Qm):
                m0 = self._bit_masks[k]
                d2_0 = np.min(d2[:, m0], axis=1)
                d2_1 = np.min(d2[:, ~m0], axis=1)
                llrs[:, k] = (d2_1 - d2_0) * inv_var
        else:
            scaled = -d2 * inv_var
            for k in range(self.Qm):
                m0 = self._bit_masks[k]
                s0 = scaled[:, m0]
                s1 = scaled[:, ~m0]
                max0 = np.max(s0, axis=1, keepdims=True)
                max1 = np.max(s1, axis=1, keepdims=True)
                l0 = max0[:, 0] + np.log(np.sum(np.exp(s0 - max0), axis=1))
                l1 = max1[:, 0] + np.log(np.sum(np.exp(s1 - max1), axis=1))
                llrs[:, k] = l0 - l1

        return llrs.reshape(-1)
