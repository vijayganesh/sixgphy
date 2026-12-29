"""ReferenceSignals -- 3GPP NR DMRS / reference signal generator (block B17).

3GPP TS 38.211 clause 7.4.1 (DMRS for PDSCH/PDCCH/PBCH):
  r(m) = (1 / sqrt(2)) * ((1 - 2*c(2m)) + j*(1 - 2*c(2m + 1)))
where c(n) is the length-31 Gold sequence from clause 5.2.1.

6G-open parameters: High (DMRS patterns, pilot density, and sequence initialization).
"""
from __future__ import annotations
import numpy as np
from Scrambling import Scrambling


class ReferenceSignals:
    def __init__(self, n_id: int = 0, n_scid: int = 0):
        if not (0 <= n_id <= 65535):
            raise ValueError(f"n_id must be 0..65535, got {n_id}")
        if n_scid not in (0, 1):
            raise ValueError(f"n_scid must be 0 or 1, got {n_scid}")
        self.n_id = int(n_id)
        self.n_scid = int(n_scid)

    def c_init(self, slot: int, sym: int) -> int:
        """TS 38.211 7.4.1.1.1 DMRS seed: (2^17*(14*slot + sym + 1)*(2*N_ID + 1) + 2*N_ID + n_SCID) mod 2^31."""
        return ((1 << 17) * (14 * slot + sym + 1) * (2 * self.n_id + 1) + 2 * self.n_id + self.n_scid) & ((1 << 31) - 1)

    def dmrs(self, length: int, slot: int = 0, sym: int = 2) -> np.ndarray:
        """Generate DMRS QPSK sequence r(0..length-1) of unit-power complex128."""
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        c = Scrambling(self.c_init(slot, sym)).sequence(2 * length)
        re = 1.0 - 2.0 * c[0::2].astype(np.float64)
        im = 1.0 - 2.0 * c[1::2].astype(np.float64)
        return (re + 1j * im) / np.sqrt(2.0)
