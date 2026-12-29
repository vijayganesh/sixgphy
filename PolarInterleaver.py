"""PolarInterleaver -- 3GPP NR Polar input bit interleaver (block B07).

3GPP TS 38.212 clause 5.3.1.1, Table 5.3.1.1-1 (K_IL_max = 164).
Used when I_IL = True (downlink PDCCH, PBCH) to distribute CRC bits for early
termination in Successive Cancellation List (SCL) decoding.
When I_IL = False (uplink PUCCH), acts as identity.

6G-open parameters: K_IL_max (164 in NR) and interleaver table.
"""
from __future__ import annotations
import numpy as np

# TS 38.212 Table 5.3.1.1-1: Pi_IL_max(0..163)
_PI_IL_MAX = (
    0, 2, 4, 7, 9, 14, 19, 20, 24, 25, 26, 28, 31, 34, 42, 45, 49, 50, 51, 53,
    54, 56, 58, 59, 61, 62, 65, 66, 67, 69, 70, 71, 72, 76, 77, 81, 82, 83, 87, 88,
    89, 91, 93, 95, 98, 101, 104, 106, 108, 110, 111, 113, 115, 118, 119, 120, 122, 123, 126, 127,
    129, 132, 134, 138, 139, 140, 1, 3, 5, 8, 10, 15, 21, 27, 29, 32, 35, 43, 46, 52,
    55, 57, 60, 63, 68, 73, 78, 84, 90, 92, 94, 96, 99, 102, 105, 107, 109, 112, 114, 116,
    121, 124, 128, 130, 133, 135, 141, 6, 11, 16, 22, 30, 33, 36, 44, 47, 64, 74, 79, 85,
    97, 100, 103, 117, 125, 131, 136, 142, 12, 17, 23, 37, 48, 75, 80, 86, 137, 143, 13, 18,
    38, 144, 39, 145, 40, 146, 41, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
    160, 161, 162, 163,
)


class PolarInterleaver:
    K_IL_MAX = 164

    def __init__(self, K: int, enable: bool = True):
        if not (1 <= K <= self.K_IL_MAX):
            raise ValueError(f"K must be in 1..{self.K_IL_MAX}, got {K}")
        self.K = int(K)
        self.enable = bool(enable)
        if self.enable:
            offset = self.K_IL_MAX - self.K
            self.perm = np.array([v - offset for v in _PI_IL_MAX if v >= offset], dtype=np.int32)
            self.inv_perm = np.argsort(self.perm).astype(np.int32)
        else:
            self.perm = np.arange(self.K, dtype=np.int32)
            self.inv_perm = self.perm

    # --- TX -------------------------------------------------------------------
    def interleave(self, c: np.ndarray) -> np.ndarray:
        """TX: c (K uint8 bits) -> c_prime (K uint8 bits)."""
        arr = np.asarray(c, dtype=np.uint8)
        if arr.shape != (self.K,):
            raise ValueError(f"expected shape ({self.K},), got {arr.shape}")
        return arr[self.perm].copy()

    # --- RX -------------------------------------------------------------------
    def deinterleave(self, c_prime: np.ndarray) -> np.ndarray:
        """RX: c_prime (K uint8 bits or float64 LLRs) -> c (same dtype)."""
        arr = np.asarray(c_prime)
        if arr.shape != (self.K,):
            raise ValueError(f"expected shape ({self.K},), got {arr.shape}")
        return arr[self.inv_perm].copy()
