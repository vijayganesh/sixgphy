"""Concatenation -- code block concatenation and soft LLR splitting (block B06).

3GPP TS 38.212 clause 5.5 (code block concatenation).
TX: sequentially concatenates C interleaved code blocks f_0..f_(C-1) of lengths E_0..E_(C-1)
    into codeword g0..g(G'-1) of uint8 bits (where G' = sum(E_r) <= G).
RX: splits codeword LLR vector g_llr into C per-CB float64 LLR arrays matching E_0..E_(C-1).

6G-open parameters: Low (pure sequential concatenation; CB interleaving across frequency/time
is a candidate 6G study topic).
"""
from __future__ import annotations
import numpy as np


class Concatenation:
    def __init__(self, E_list: list[int] | tuple[int, ...]):
        es = tuple(int(e) for e in E_list)
        if not es or any(e <= 0 for e in es):
            raise ValueError(f"E_list must be non-empty positive integers, got {E_list}")
        self.E_list = es
        self.C = len(es)
        self.G = sum(es)
        self._splits = np.cumsum(es[:-1]).tolist()

    # --- TX -------------------------------------------------------------------
    def concat(self, cbs: list[np.ndarray]) -> np.ndarray:
        """TX: list of C uint8 arrays with lengths E_0..E_(C-1) -> 1-D uint8 array of length G."""
        if len(cbs) != self.C:
            raise ValueError(f"expected {self.C} code blocks, got {len(cbs)}")
        arrays = []
        for r, (cb, e) in enumerate(zip(cbs, self.E_list)):
            arr = np.asarray(cb, dtype=np.uint8)
            if arr.shape != (e,):
                raise ValueError(f"CB {r} length {arr.shape} != expected ({e},)")
            arrays.append(arr)
        return np.concatenate(arrays)

    # --- RX -------------------------------------------------------------------
    def deconcat(self, g_llr: np.ndarray) -> list[np.ndarray]:
        """RX: 1-D LLR array of length >= G -> list of C float64 LLR arrays of lengths E_0..E_(C-1)."""
        arr = np.asarray(g_llr, dtype=np.float64)
        if arr.ndim != 1 or arr.size < self.G:
            raise ValueError(f"expected 1-D LLR array of length >= {self.G}, got {arr.shape}")
        trimmed = arr[:self.G]
        return [blk.copy() for blk in np.split(trimmed, self._splits)]
