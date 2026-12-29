"""SmallBlockCode -- 3GPP NR small-block codes for 1-11 UCI bits (block B10).

3GPP TS 38.212 clause 5.3.3:
  - K = 1: repetition (5.3.3.1)
  - K = 2: (3, 2) simplex code (5.3.3.2)
  - 3 <= K <= 11: (32, K) Reed-Muller code (5.3.3.3, Table 5.3.3.3-1)
RX: exact Maximum-Likelihood (ML) soft LLR correlation decoder over all 2^K codewords.

6G-open parameters: Low (1-11 bit threshold and 32-bit RM basis).
"""
from __future__ import annotations
import numpy as np

# TS 38.212 Table 5.3.3.3-1: 11 basis sequences M_{i,n} (32 rows x 11 cols, stored as 11 x 32)
_RM_BASIS = np.array([
    [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],  # M_{i,0}
    [0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1],  # M_{i,1}
    [0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1],  # M_{i,2}
    [0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1],  # M_{i,3}
    [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],  # M_{i,4}
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],  # M_{i,5}
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],  # M_{i,6}
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,1,1,0],  # M_{i,7}
    [0,0,0,0,0,0,0,1,0,0,0,0,0,1,1,0,0,0,0,1,0,1,1,0,0,1,1,0,1,0,0,0],  # M_{i,8}
    [0,0,0,1,0,1,1,0,0,1,1,0,1,0,0,0,0,1,1,0,1,0,0,0,1,0,0,0,0,0,0,0],  # M_{i,9}
    [0,1,1,0,1,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],  # M_{i,10}
], dtype=np.uint8)


class SmallBlockCode:
    def __init__(self, K: int, E: int):
        if not (1 <= K <= 11):
            raise ValueError(f"K must be in 1..11, got {K}")
        if E <= 0:
            raise ValueError(f"E must be positive, got {E}")
        self.K = int(K)
        self.E = int(E)

        if self.K == 1:
            self.G = np.array([[1]], dtype=np.uint8)
            self.base_len = 1
        elif self.K == 2:
            self.G = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
            self.base_len = 3
        else:
            self.G = _RM_BASIS[:self.K]
            self.base_len = 32

        # Precompute all 2^K codewords (max 2048 x 32) for exact ML decoding
        msgs = ((np.arange(1 << self.K)[:, None] >> np.arange(self.K - 1, -1, -1)) & 1).astype(np.uint8)
        self._msgs = msgs
        self._codewords_bipolar = 1.0 - 2.0 * ((msgs @ self.G) & 1).astype(np.float64)

    # --- TX -------------------------------------------------------------------
    def encode(self, c: np.ndarray) -> np.ndarray:
        """TX: c (K uint8 bits) -> e (E uint8 coded bits)."""
        arr = np.asarray(c, dtype=np.uint8)
        if arr.shape != (self.K,):
            raise ValueError(f"expected shape ({self.K},), got {arr.shape}")
        base = (arr @ self.G) & 1
        return base[np.arange(self.E) % self.base_len].astype(np.uint8)

    # --- RX -------------------------------------------------------------------
    def decode(self, e_llr: np.ndarray) -> np.ndarray:
        """RX: e_llr (E float64 LLRs) -> c_hat (K uint8 bits) via exact ML correlation."""
        llr = np.asarray(e_llr, dtype=np.float64)
        if llr.shape != (self.E,):
            raise ValueError(f"expected LLR shape ({self.E},), got {llr.shape}")
        base_llr = np.zeros(self.base_len, dtype=np.float64)
        np.add.at(base_llr, np.arange(self.E) % self.base_len, llr)
        scores = self._codewords_bipolar @ base_llr
        return self._msgs[int(np.argmax(scores))].copy()
