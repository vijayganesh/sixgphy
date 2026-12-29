"""HARQ -- Soft LLR buffer combining for incremental redundancy / chase combining (block B19).

3GPP TS 38.212 clause 5.4.2 (RX only).
Accumulates float64 rate-recovered LLRs of length N = (Nb-2)*Zc per code block across
HARQ transmissions/retransmissions (RV 0..3). Filler positions (+inf) remain +inf.

6G-open parameters: soft-buffer compression / quantization (6-8 bit fixed-point in RTL).
"""
from __future__ import annotations
import numpy as np
from RateMatching import RateMatching


class HARQ:
    def __init__(self, N: int, C: int = 1):
        if N <= 0 or C <= 0:
            raise ValueError(f"N and C must be positive, got N={N}, C={C}")
        self.N = int(N)
        self.C = int(C)
        self.buffer = np.zeros((self.C, self.N), dtype=np.float64)

    @classmethod
    def from_rm(cls, rm: RateMatching, C: int = 1) -> "HARQ":
        return cls(rm.N, C=C)

    def reset(self) -> None:
        """Clear soft LLR buffer (e.g., on ACK or new transport block)."""
        self.buffer.fill(0.0)

    def combine(self, rx_d_llr: np.ndarray, cb_idx: int = 0) -> np.ndarray:
        """Accumulate single-CB rate-recovered LLRs into buffer[cb_idx] and return combined LLRs."""
        arr = np.asarray(rx_d_llr, dtype=np.float64)
        if arr.shape != (self.N,):
            raise ValueError(f"expected LLR shape ({self.N},), got {arr.shape}")
        if not (0 <= cb_idx < self.C):
            raise ValueError(f"cb_idx {cb_idx} out of range 0..{self.C - 1}")
        # Avoid inf + (-inf) if filler is +inf on both; filler is always +inf or 0.0
        self.buffer[cb_idx] = np.where(np.isposinf(arr), np.inf, self.buffer[cb_idx] + arr)
        return self.buffer[cb_idx].copy()

    def combine_cbs(self, rx_d_llrs: list[np.ndarray]) -> list[np.ndarray]:
        """Accumulate list of C rate-recovered LLR arrays and return combined list."""
        if len(rx_d_llrs) != self.C:
            raise ValueError(f"expected {self.C} CBs, got {len(rx_d_llrs)}")
        return [self.combine(llr, cb_idx=r) for r, llr in enumerate(rx_d_llrs)]
