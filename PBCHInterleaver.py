"""PBCHInterleaver -- 3GPP NR PBCH payload interleaver (block B11).

3GPP TS 38.212 clause 7.1.1, Table 7.1.1-1 (A = 32 bits).
Permutes the 32-bit PBCH payload (MIB + SFN/half-frame/SSB_idx bits) before
PBCH scrambling and CRC24C attachment.

6G-open parameters: Medium (PBCH payload size A=32 and interleaver pattern).
"""
from __future__ import annotations
import numpy as np

# TS 38.212 Table 7.1.1-1: G(j) for j = 0..31 (0-indexed)
_PBCH_G = (
    16, 23, 18, 17, 8, 30, 10, 6, 24, 7, 0, 5, 3, 2, 1, 4,
    9, 11, 12, 13, 14, 15, 19, 20, 21, 22, 25, 26, 27, 28, 29, 31,
)


class PBCHInterleaver:
    A = 32

    def __init__(self):
        self.perm = np.array(_PBCH_G, dtype=np.int32)
        self.inv_perm = np.argsort(self.perm).astype(np.int32)

    # --- TX -------------------------------------------------------------------
    def interleave(self, a: np.ndarray) -> np.ndarray:
        """TX: 32-bit PBCH payload a -> interleaved 32-bit a_bar."""
        arr = np.asarray(a, dtype=np.uint8)
        if arr.shape != (self.A,):
            raise ValueError(f"expected shape ({self.A},), got {arr.shape}")
        return arr[self.perm].copy()

    # --- RX -------------------------------------------------------------------
    def deinterleave(self, a_bar: np.ndarray) -> np.ndarray:
        """RX: interleaved 32-bit a_bar -> original 32-bit PBCH payload a."""
        arr = np.asarray(a_bar)
        if arr.shape != (self.A,):
            raise ValueError(f"expected shape ({self.A},), got {arr.shape}")
        return arr[self.inv_perm].copy()
