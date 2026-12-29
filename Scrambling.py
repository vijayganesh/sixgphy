"""Scrambling -- 3GPP NR Gold-sequence bit scrambling and soft LLR descrambling (block B12).

3GPP TS 38.211 clause 5.2.1 (pseudo-random sequence generation) and 7.3.1.1 / 6.3.1.1
(PDSCH / PUSCH scrambling).
TX: b_tilde(i) = (b(i) + c(i)) mod 2, uint8 0/1 array.
RX: llr_out(i) = llr_in(i) * (1 - 2*c(i)), float64 LLR array.

6G-open parameters: Gold sequence length-31 polynomials, N_C = 1600 offset, and c_init
seed formula.
"""
from __future__ import annotations
import numpy as np


class Scrambling:
    NC = 1600

    def __init__(self, c_init: int):
        if not isinstance(c_init, (int, np.integer)) or not (0 <= int(c_init) < (1 << 31)):
            raise ValueError(f"c_init must be in 0..2^31-1, got {c_init}")
        self.c_init = int(c_init)

    @classmethod
    def for_pdsch(cls, n_rnti: int, n_id: int, q: int = 0) -> "Scrambling":
        """TS 38.211 7.3.1.1 / 6.3.1.1: c_init = n_RNTI * 2^15 + q * 2^14 + n_ID."""
        if not (0 <= n_rnti <= 0xFFFF):
            raise ValueError(f"n_rnti must be 0..65535, got {n_rnti}")
        if not (0 <= n_id <= 1023):
            raise ValueError(f"n_id must be 0..1023, got {n_id}")
        if q not in (0, 1):
            raise ValueError(f"codeword index q must be 0 or 1, got {q}")
        return cls((n_rnti << 15) + (q << 14) + n_id)

    def sequence(self, length: int) -> np.ndarray:
        """Generate Gold sequence c(0..length-1) of uint8 0/1 bits (TS 38.211 5.2.1)."""
        if length < 0:
            raise ValueError(f"length must be non-negative, got {length}")
        if length == 0:
            return np.empty(0, dtype=np.uint8)

        total = self.NC + length
        x1 = np.zeros(total, dtype=np.uint8)
        x2 = np.zeros(total, dtype=np.uint8)
        x1[0] = 1
        for i in range(31):
            x2[i] = (self.c_init >> i) & 1

        for n in range(total - 31):
            x1[n + 31] = x1[n + 3] ^ x1[n]
            x2[n + 31] = x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]

        return (x1[self.NC:] ^ x2[self.NC:]).astype(np.uint8)

    # --- TX -------------------------------------------------------------------
    def scramble(self, bits: np.ndarray) -> np.ndarray:
        """TX: XOR uint8 0/1 bits with Gold sequence c."""
        arr = np.asarray(bits, dtype=np.uint8)
        if arr.ndim != 1:
            raise ValueError(f"expected 1-D bit array, got {arr.shape}")
        return arr ^ self.sequence(arr.size)

    # --- RX -------------------------------------------------------------------
    def descramble(self, llr: np.ndarray) -> np.ndarray:
        """RX: flip LLR sign where c(i) == 1 (float64)."""
        arr = np.asarray(llr, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"expected 1-D LLR array, got {arr.shape}")
        sign = 1.0 - 2.0 * self.sequence(arr.size).astype(np.float64)
        return arr * sign
