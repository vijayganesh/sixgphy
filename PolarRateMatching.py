"""PolarRateMatching -- 3GPP NR Polar sub-block interleaver and rate matching (block B09).

3GPP TS 38.212 clause 5.4.1 (rate matching for Polar codes):
  - Sub-block interleaving (5.4.1.1, Table 5.4.1.1-1, 32 sub-blocks).
  - Bit selection (5.4.1.2): repetition (E >= N), puncturing (K/E <= 7/16), or shortening.
  - RX: soft LLR rate recovery (sums repeated LLRs, 0.0 for punctured, +inf for shortened).

6G-open parameters: Low (32-sub-block interleaver pattern, 7/16 puncturing threshold).
"""
from __future__ import annotations
import numpy as np

# TS 38.212 Table 5.4.1.1-1
_P_SB = (
    0, 1, 2, 4, 3, 5, 6, 7, 8, 16, 9, 17, 10, 18, 11, 19,
    12, 20, 13, 21, 14, 22, 15, 23, 24, 25, 26, 28, 27, 29, 30, 31,
)


class PolarRateMatching:
    def __init__(self, K: int, E: int, N: int):
        if K <= 0 or E <= 0 or N <= 0 or (N & (N - 1)) != 0 or N < 32:
            raise ValueError(f"require K, E > 0 and N = 2^n >= 32, got K={K}, E={E}, N={N}")
        self.K = int(K)
        self.E = int(E)
        self.N = int(N)

        # Sub-block interleaver permutation J(0..N-1)
        blk = self.N // 32
        j_idx = np.empty(self.N, dtype=np.int32)
        for n in range(self.N):
            i = (32 * n) // self.N
            j_idx[n] = _P_SB[i] * blk + (n % blk)
        self.sb_perm = j_idx
        self.sb_inv = np.argsort(j_idx).astype(np.int32)

        if self.E >= self.N:
            self.mode = "repetition"
        elif (self.K / self.E) <= (7.0 / 16.0):
            self.mode = "puncturing"
        else:
            self.mode = "shortening"

    # --- TX -------------------------------------------------------------------
    def match(self, d: np.ndarray) -> np.ndarray:
        """TX: d (N uint8 mother-code bits) -> e (E uint8 rate-matched bits)."""
        arr = np.asarray(d, dtype=np.uint8)
        if arr.shape != (self.N,):
            raise ValueError(f"expected shape ({self.N},), got {arr.shape}")
        y = arr[self.sb_perm]
        if self.mode == "repetition":
            return y[np.arange(self.E) % self.N].copy()
        if self.mode == "puncturing":
            return y[self.N - self.E:].copy()
        return y[:self.E].copy()

    # --- RX -------------------------------------------------------------------
    def recover(self, e_llr: np.ndarray) -> np.ndarray:
        """RX: e_llr (E float64 LLRs) -> d_llr (N float64 LLRs)."""
        llr = np.asarray(e_llr, dtype=np.float64)
        if llr.shape != (self.E,):
            raise ValueError(f"expected LLR shape ({self.E},), got {llr.shape}")
        y_llr = np.zeros(self.N, dtype=np.float64)
        if self.mode == "repetition":
            np.add.at(y_llr, np.arange(self.E) % self.N, llr)
        elif self.mode == "puncturing":
            y_llr[self.N - self.E:] = llr
        else:
            y_llr[:self.E] = llr
            y_llr[self.E:] = np.inf
        return y_llr[self.sb_inv].copy()
