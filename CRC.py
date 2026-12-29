"""CRC -- all CRC logic for the 6G PHY (block B01), bit-true reference model.

3GPP TS 38.212 clause 5.1 plus NR variants (DCI 24-ones prefix, RNTI mask, 7.3.2).
Bits are numpy uint8 arrays of 0/1, MSB-first, in spec order a0, a1, ...
"""
from __future__ import annotations
import numpy as np


class CRC:
    # Generator polynomials (38.212 5.1), without the leading D^L term.
    POLYS = {
        "24A": (24, 0x864CFB), "24B": (24, 0x800063), "24C": (24, 0xB2B117),
        "16": (16, 0x1021), "11": (11, 0x621), "6": (6, 0x21),
    }

    def __init__(self, poly: str, dci_prefix: bool = False, rnti: int | None = None):
        if poly not in self.POLYS:
            raise ValueError(f"unknown CRC polynomial {poly}")
        self.poly, self.dci_prefix, self.rnti = poly, dci_prefix, rnti
        self.L, self.g = self.POLYS[poly]

    # --- core -----------------------------------------------------------------
    def parity_raw(self, bits: np.ndarray) -> np.ndarray:
        """Plain LFSR parity p0..p(L-1), no prefix and no RNTI mask."""
        L, g = self.L, self.g
        reg, top, mask = 0, 1 << (L - 1), (1 << L) - 1
        for b in np.asarray(bits, dtype=np.uint8):
            fb = ((reg & top) != 0) ^ bool(b)
            reg = (reg << 1) & mask
            if fb:
                reg ^= g
        return np.array([(reg >> (L - 1 - i)) & 1 for i in range(L)], dtype=np.uint8)

    def parity(self, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8)
        data = np.concatenate([np.ones(24, np.uint8), bits]) if self.dci_prefix else bits
        p = self.parity_raw(data)
        if self.rnti is not None:
            p[-16:] ^= np.array([(self.rnti >> (15 - i)) & 1 for i in range(16)], np.uint8)
        return p

    def attach(self, bits: np.ndarray) -> np.ndarray:
        """TX: a0..a(A-1) -> message followed by parity."""
        bits = np.asarray(bits, dtype=np.uint8)
        return np.concatenate([bits, self.parity(bits)])

    def check(self, bits_with_crc: np.ndarray) -> tuple[np.ndarray, bool]:
        """RX: returns (payload, crc_ok)."""
        b = np.asarray(bits_with_crc, dtype=np.uint8)
        payload, rx = b[:-self.L], b[-self.L:]
        return payload, bool(np.array_equal(self.parity(payload), rx))

    # --- NR configurators -----------------------------------------------------
    @classmethod
    def for_tb(cls, tbs: int) -> "CRC":          # 7.2.1 / 6.2.1
        return cls("24A" if tbs > 3824 else "16")

    @classmethod
    def for_code_block(cls) -> "CRC":            # 5.2.2
        return cls("24B")

    @classmethod
    def for_pbch(cls) -> "CRC":                  # 7.1.3
        return cls("24C")

    @classmethod
    def for_dci(cls, rnti: int) -> "CRC":        # 7.3.2
        return cls("24C", dci_prefix=True, rnti=rnti)

    @classmethod
    def for_uci(cls, a: int) -> "CRC | None":    # 6.3.1.2.1
        if a < 12:
            return None
        return cls("6" if a <= 19 else "11")
