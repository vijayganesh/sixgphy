"""LayerMapping -- 3GPP NR MIMO layer mapping and demapping (block B14).

3GPP TS 38.211 clause 7.3.1.3 (DL) and 6.3.1.3 (UL).
Maps 1 codeword (1-4 layers) or 2 codewords (5-8 layers) of complex128 modulation
symbols onto (N_layers, M_symb_layer) complex128 array.

6G-open parameters: High (max layers 8 in NR; 6G may extend to 16+ layers).
"""
from __future__ import annotations
import numpy as np


class LayerMapping:
    def __init__(self, n_layers: int, n_cw: int = 1):
        if n_cw not in (1, 2):
            raise ValueError(f"n_cw must be 1 or 2, got {n_cw}")
        if n_cw == 1 and not (1 <= n_layers <= 4):
            raise ValueError(f"for n_cw=1, n_layers must be 1..4, got {n_layers}")
        if n_cw == 2 and not (5 <= n_layers <= 8):
            raise ValueError(f"for n_cw=2, n_layers must be 5..8, got {n_layers}")
        self.n_layers = int(n_layers)
        self.n_cw = int(n_cw)

    # --- TX -------------------------------------------------------------------
    def map(self, codewords: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """TX: 1 or 2 codeword symbol arrays -> (n_layers, M_symb_layer) complex128."""
        cws = [codewords] if isinstance(codewords, np.ndarray) else list(codewords)
        if len(cws) != self.n_cw:
            raise ValueError(f"expected {self.n_cw} codeword(s), got {len(cws)}")

        if self.n_cw == 1:
            d0 = np.asarray(cws[0], dtype=np.complex128)
            if d0.ndim != 1 or d0.size == 0 or d0.size % self.n_layers != 0:
                raise ValueError(f"cw0 length {d0.size} must be > 0 and divisible by {self.n_layers}")
            return d0.reshape(-1, self.n_layers).T.copy()

        l0 = self.n_layers // 2
        l1 = self.n_layers - l0
        d0 = np.asarray(cws[0], dtype=np.complex128)
        d1 = np.asarray(cws[1], dtype=np.complex128)
        if d0.size % l0 != 0 or d1.size % l1 != 0 or (d0.size // l0) != (d1.size // l1):
            raise ValueError("codeword lengths incompatible with layer split")
        x0 = d0.reshape(-1, l0).T
        x1 = d1.reshape(-1, l1).T
        return np.vstack([x0, x1]).copy()

    # --- RX -------------------------------------------------------------------
    def demap(self, layers: np.ndarray) -> np.ndarray | list[np.ndarray]:
        """RX: (n_layers, M_symb_layer) -> 1 array (n_cw=1) or list of 2 arrays (n_cw=2)."""
        x = np.asarray(layers, dtype=np.complex128)
        if x.ndim != 2 or x.shape[0] != self.n_layers:
            raise ValueError(f"expected shape ({self.n_layers}, M), got {x.shape}")
        if self.n_cw == 1:
            return x.T.reshape(-1).copy()
        l0 = self.n_layers // 2
        return [x[:l0].T.reshape(-1).copy(), x[l0:].T.reshape(-1).copy()]
