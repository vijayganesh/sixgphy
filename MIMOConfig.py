"""MIMOConfig -- 3GPP NR MIMO configuration and codebook precoder builder.

3GPP TS 38.211 clauses 6.3.1.5 (UL codebook precoding) and 7.3.1.4 (DL precoding).
Builds typed MIMO configurations (n_layers, n_ports, n_cw, precoding matrix W) and
instantiates matching LayerMapping (B14), Precoding (B16), and REMapping (B18) blocks.

6G-open parameters: High (max layers > 8, cell-free / ELAA precoding codebooks).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from LayerMapping import LayerMapping
from Precoding import Precoding
from REMapping import REMapping


@dataclass(frozen=True)
class MIMOConfig:
    n_layers: int
    n_ports: int
    n_cw: int
    W: np.ndarray

    @classmethod
    def from_layers(cls, n_layers: int, n_ports: int | None = None,
                    tpmi: int = 0) -> "MIMOConfig":
        """Build MIMOConfig for 1-8 layers and >= n_layers ports (unitary columns)."""
        ports = n_layers if n_ports is None else int(n_ports)
        if not (1 <= n_layers <= 8):
            raise ValueError(f"n_layers must be 1..8, got {n_layers}")
        if ports < n_layers:
            raise ValueError(f"n_ports={ports} must be >= n_layers={n_layers}")
        n_cw = 1 if n_layers <= 4 else 2
        w = cls.codebook_w(ports, n_layers, tpmi=tpmi)
        return cls(n_layers=n_layers, n_ports=ports, n_cw=n_cw, W=w)

    @staticmethod
    def codebook_w(n_ports: int, n_layers: int, tpmi: int = 0) -> np.ndarray:
        """3GPP-style unitary-column precoding matrix W of shape (n_ports, n_layers)."""
        if n_ports == n_layers:
            return np.eye(n_ports, dtype=np.complex128)
        # DFT-based codebook (covers TS 38.211 6.3.1.5 2-port/4-port and general N-port)
        p = np.arange(n_ports, dtype=np.float64)[:, None]
        l = (np.arange(n_layers, dtype=np.float64) + tpmi)[None, :]
        return np.exp(1j * 2.0 * np.pi * p * l / n_ports) / np.sqrt(float(n_ports))

    def layer_mapper(self) -> LayerMapping:
        return LayerMapping(self.n_layers, self.n_cw)

    def precoder(self) -> Precoding:
        return Precoding(self.W)

    def re_mapper(self, n_sc: int, n_sym: int, dmrs_syms: tuple[int, ...] = (2,)) -> REMapping:
        return REMapping(self.n_ports, n_sc, n_sym, dmrs_syms=dmrs_syms)
