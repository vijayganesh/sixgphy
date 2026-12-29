"""Precoding -- 3GPP NR MIMO antenna-port precoding and linear equalization (block B16).

3GPP TS 38.211 clause 7.3.1.4 (DL) and 6.3.1.5 (UL).
TX: y = W @ x, where W has shape (n_ports, n_layers) and x has shape (n_layers, M).
RX: ZF or MMSE linear equalization given effective channel H_eff = H @ W.

6G-open parameters: High (massive MIMO / cell-free precoding matrices).
"""
from __future__ import annotations
import numpy as np


class Precoding:
    def __init__(self, W: np.ndarray):
        w = np.asarray(W, dtype=np.complex128)
        if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
            raise ValueError(f"W must be non-empty 2-D (n_ports, n_layers), got {w.shape}")
        self.W = w
        self.n_ports, self.n_layers = w.shape

    @classmethod
    def identity(cls, n_layers: int) -> "Precoding":
        return cls(np.eye(n_layers, dtype=np.complex128))

    # --- TX -------------------------------------------------------------------
    def precode(self, x: np.ndarray) -> np.ndarray:
        """TX: (n_layers, M) -> (n_ports, M) complex128."""
        arr = np.asarray(x, dtype=np.complex128)
        if arr.ndim != 2 or arr.shape[0] != self.n_layers:
            raise ValueError(f"expected shape ({self.n_layers}, M), got {arr.shape}")
        return self.W @ arr

    # --- RX -------------------------------------------------------------------
    def equalize(self, y: np.ndarray, H: np.ndarray | None = None,
                 noise_var: float = 0.0, method: str = "mmse") -> np.ndarray:
        """RX: (n_rx, M) -> (n_layers, M) complex128 via ZF or MMSE."""
        rx = np.asarray(y, dtype=np.complex128)
        if rx.ndim != 2:
            raise ValueError(f"expected 2-D (n_rx, M), got {rx.shape}")
        h_eff = self.W if H is None else np.asarray(H, dtype=np.complex128) @ self.W
        if h_eff.shape[0] != rx.shape[0] or h_eff.shape[1] != self.n_layers:
            raise ValueError(f"H_eff shape {h_eff.shape} incompatible with rx {rx.shape}")

        gram = h_eff.conj().T @ h_eff
        if method == "mmse" and noise_var > 0.0:
            gram = gram + noise_var * np.eye(self.n_layers, dtype=np.complex128)
        elif method not in ("zf", "mmse"):
            raise ValueError(f"method must be 'zf' or 'mmse', got {method}")
        g_inv = np.linalg.inv(gram) @ h_eff.conj().T
        return g_inv @ rx
