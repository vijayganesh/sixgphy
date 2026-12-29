"""UCIMultiplexing -- 3GPP NR UCI multiplexing on PUSCH (block B20).

3GPP TS 38.212 clause 6.2.7 (data and control multiplexing on PUSCH).
Multiplexes UL-SCH data bits with HARQ-ACK and CSI Part 1 control bits onto
a PUSCH codeword of total length G_total (a multiple of Qm * Nl).
RX demultiplexes soft float64 LLRs back into (ulsch_llr, ack_llr, csi1_llr).

6G-open parameters: Medium (UCI-on-PUSCH RE-offset spacing and puncturing vs rate-matching).
"""
from __future__ import annotations
import numpy as np


class UCIMultiplexing:
    def __init__(self, G_total: int, G_ack: int = 0, G_csi1: int = 0, Qm: int = 2, Nl: int = 1):
        if G_total <= 0 or Qm <= 0 or Nl <= 0:
            raise ValueError("G_total, Qm, Nl must be positive")
        unit = Qm * Nl
        if G_total % unit != 0 or G_ack % unit != 0 or G_csi1 % unit != 0:
            raise ValueError(f"G_total, G_ack, G_csi1 must be multiples of Qm*Nl={unit}")
        if G_ack < 0 or G_csi1 < 0 or (G_ack + G_csi1) > G_total:
            raise ValueError("invalid UCI bit lengths")

        self.G_total = int(G_total)
        self.G_ack = int(G_ack)
        self.G_csi1 = int(G_csi1)
        self.G_ulsch = self.G_total - self.G_ack - self.G_csi1
        self.unit = unit

        # Allocate evenly spaced symbol-group indices for ACK, then CSI1, then UL-SCH
        n_sym_total = self.G_total // unit
        n_ack_sym = self.G_ack // unit
        n_csi_sym = self.G_csi1 // unit
        avail = np.arange(n_sym_total, dtype=np.int32)

        def _pick_even(pool: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
            if count == 0:
                return np.empty(0, dtype=np.int32), pool
            sel_pos = np.linspace(0, pool.size - 1, count, dtype=np.int32)
            chosen = pool[sel_pos]
            mask = np.ones(pool.size, dtype=bool)
            mask[sel_pos] = False
            return chosen, pool[mask]

        ack_syms, avail = _pick_even(avail, n_ack_sym)
        csi_syms, ulsch_syms = _pick_even(avail, n_csi_sym)

        def _expand(syms: np.ndarray) -> np.ndarray:
            if syms.size == 0:
                return np.empty(0, dtype=np.int32)
            return (syms[:, None] * unit + np.arange(unit)[None, :]).reshape(-1)

        self.ack_idx = _expand(ack_syms)
        self.csi1_idx = _expand(csi_syms)
        self.ulsch_idx = _expand(ulsch_syms)

    # --- TX -------------------------------------------------------------------
    def multiplex(self, g_ulsch: np.ndarray, g_ack: np.ndarray | None = None,
                  g_csi1: np.ndarray | None = None) -> np.ndarray:
        """TX: multiplex UL-SCH + optional ACK/CSI1 uint8 bits -> 1-D uint8 array of length G_total."""
        u = np.asarray(g_ulsch, dtype=np.uint8)
        if u.shape != (self.G_ulsch,):
            raise ValueError(f"expected g_ulsch shape ({self.G_ulsch},), got {u.shape}")
        out = np.empty(self.G_total, dtype=np.uint8)
        out[self.ulsch_idx] = u

        if self.G_ack > 0:
            if g_ack is None:
                raise ValueError(f"g_ack required (G_ack={self.G_ack})")
            a = np.asarray(g_ack, dtype=np.uint8)
            if a.shape != (self.G_ack,):
                raise ValueError(f"expected g_ack shape ({self.G_ack},), got {a.shape}")
            out[self.ack_idx] = a

        if self.G_csi1 > 0:
            if g_csi1 is None:
                raise ValueError(f"g_csi1 required (G_csi1={self.G_csi1})")
            c = np.asarray(g_csi1, dtype=np.uint8)
            if c.shape != (self.G_csi1,):
                raise ValueError(f"expected g_csi1 shape ({self.G_csi1},), got {c.shape}")
            out[self.csi1_idx] = c

        return out

    # --- RX -------------------------------------------------------------------
    def demultiplex(self, g_llr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """RX: split G_total float64 LLRs -> (ulsch_llr, ack_llr or None, csi1_llr or None)."""
        arr = np.asarray(g_llr, dtype=np.float64)
        if arr.shape != (self.G_total,):
            raise ValueError(f"expected LLR shape ({self.G_total},), got {arr.shape}")
        ulsch_llr = arr[self.ulsch_idx].copy()
        ack_llr = arr[self.ack_idx].copy() if self.G_ack > 0 else None
        csi1_llr = arr[self.csi1_idx].copy() if self.G_csi1 > 0 else None
        return ulsch_llr, ack_llr, csi1_llr
