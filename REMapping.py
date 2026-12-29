"""REMapping -- 3GPP NR Resource Element (RE) grid mapper and demapper (block B18).

3GPP TS 38.211 clause 7.3.1.5 (mapping to physical resources).
Maps precoded data symbols (n_ports, M_data) and DMRS pilots onto a 3-D resource
grid (n_ports, n_subcarriers, n_symbols) in frequency-first, symbol-second order.

6G-open parameters: High (subcarrier/symbol grid dimensions and DMRS RE patterns).
"""
from __future__ import annotations
import numpy as np


class REMapping:
    def __init__(self, n_ports: int, n_sc: int, n_sym: int, dmrs_syms: tuple[int, ...] = (2,)):
        if n_ports <= 0 or n_sc <= 0 or n_sym <= 0:
            raise ValueError("n_ports, n_sc, n_sym must be positive")
        self.n_ports = int(n_ports)
        self.n_sc = int(n_sc)
        self.n_sym = int(n_sym)
        self.dmrs_syms = tuple(int(s) for s in dmrs_syms)

        # DMRS occupies even subcarriers on dmrs_syms; data occupies all other REs
        dmrs_mask = np.zeros((self.n_sc, self.n_sym), dtype=bool)
        for s in self.dmrs_syms:
            if not (0 <= s < self.n_sym):
                raise ValueError(f"dmrs_sym {s} out of range 0..{self.n_sym - 1}")
            dmrs_mask[0::2, s] = True
        self.dmrs_mask = dmrs_mask
        self.data_mask = ~dmrs_mask
        self.n_dmrs_re = int(np.sum(dmrs_mask))
        self.n_data_re = int(np.sum(self.data_mask))

    # --- TX -------------------------------------------------------------------
    def map(self, data: np.ndarray, dmrs: np.ndarray | None = None) -> np.ndarray:
        """TX: data (n_ports, n_data_re) + optional dmrs (n_ports, n_dmrs_re) -> (n_ports, n_sc, n_sym)."""
        d = np.asarray(data, dtype=np.complex128)
        if d.shape != (self.n_ports, self.n_data_re):
            raise ValueError(f"expected data shape ({self.n_ports}, {self.n_data_re}), got {d.shape}")

        # Transpose (n_sym, n_sc) so flat boolean indexing is frequency-first, symbol-second
        grid_t = np.zeros((self.n_ports, self.n_sym, self.n_sc), dtype=np.complex128)
        data_mask_t = self.data_mask.T
        dmrs_mask_t = self.dmrs_mask.T
        for p in range(self.n_ports):
            grid_t[p, data_mask_t] = d[p]
            if dmrs is not None:
                p_dmrs = np.asarray(dmrs, dtype=np.complex128)
                grid_t[p, dmrs_mask_t] = p_dmrs[p] if p_dmrs.ndim == 2 else p_dmrs
        return grid_t.transpose(0, 2, 1).copy()

    # --- RX -------------------------------------------------------------------
    def demap(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """RX: (n_ports, n_sc, n_sym) -> (data (n_ports, n_data_re), dmrs (n_ports, n_dmrs_re))."""
        g = np.asarray(grid, dtype=np.complex128)
        if g.shape != (self.n_ports, self.n_sc, self.n_sym):
            raise ValueError(f"expected grid shape ({self.n_ports}, {self.n_sc}, {self.n_sym}), got {g.shape}")
        grid_t = g.transpose(0, 2, 1)
        data_mask_t = self.data_mask.T
        dmrs_mask_t = self.dmrs_mask.T
        data = np.stack([grid_t[p, data_mask_t] for p in range(self.n_ports)], axis=0)
        dmrs = np.stack([grid_t[p, dmrs_mask_t] for p in range(self.n_ports)], axis=0)
        return data, dmrs
