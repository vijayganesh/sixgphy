"""Segmentation -- LDPC base graph selection and code block segmentation (block B02).

3GPP TS 38.212 clause 7.2.2 / 6.2.2 (base graph) and 5.2.2 (segmentation + CB CRC).
Input b0..b(B-1) is the transport block with its TB CRC. Filler bits (<NULL>)
sit at positions K'..K-1 of each code block, carried as 0; their count is F.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from CRC import CRC


@dataclass(frozen=True)
class SegInfo:
    bg: int; B: int; C: int; L: int; Kp: int; Kb: int; Zc: int; iLS: int; K: int; F: int


class Segmentation:
    KCB = {1: 8448, 2: 3840}
    CB_CRC_LEN = 24
    # Lifting sizes Zc = a*2^j <= 384 with set index iLS (Table 5.3.2-1)
    LIFTING = sorted((a << j, i) for i, a in enumerate((2, 3, 5, 7, 9, 11, 13, 15))
                     for j in range(8) if (a << j) <= 384)

    def __init__(self, bg: int):
        if bg not in (1, 2):
            raise ValueError("base graph must be 1 or 2")
        self.bg = bg
        self.cb_crc = CRC.for_code_block()

    @classmethod
    def from_tb(cls, A: int, R: float) -> "Segmentation":
        return cls(cls.select_base_graph(A, R))

    @staticmethod
    def select_base_graph(A: int, R: float) -> int:
        """7.2.2: A = TBS without CRC, R = target code rate."""
        return 2 if (A <= 292 or (A <= 3824 and R <= 0.67) or R <= 0.25) else 1

    def params(self, B: int) -> SegInfo:
        kcb = self.KCB[self.bg]
        if B <= kcb:
            L, C, Bp = 0, 1, B
        else:
            L = self.CB_CRC_LEN
            C = math.ceil(B / (kcb - L))
            Bp = B + C * L
        if Bp % C:
            raise ValueError(f"B'={Bp} not divisible by C={C}: not a valid NR TBS+CRC")
        Kp = Bp // C
        if self.bg == 1:
            Kb = 22
        else:
            Kb = 10 if B > 640 else 9 if B > 560 else 8 if B > 192 else 6
        Zc, iLS = next((z, i) for z, i in self.LIFTING if Kb * z >= Kp)
        K = (22 if self.bg == 1 else 10) * Zc
        return SegInfo(self.bg, B, C, L, Kp, Kb, Zc, iLS, K, K - Kp)

    def segment(self, b: np.ndarray) -> tuple[list[np.ndarray], SegInfo]:
        """TX: b -> C code blocks of K bits (CB CRC24B when C>1, filler 0 at tail)."""
        b = np.asarray(b, dtype=np.uint8)
        info = self.params(b.size)
        n = info.Kp - info.L
        cbs = []
        for r in range(info.C):
            cb = b[r * n:(r + 1) * n]
            if info.C > 1:
                cb = self.cb_crc.attach(cb)
            cbs.append(np.concatenate([cb, np.zeros(info.F, np.uint8)]))
        return cbs, info

    def desegment(self, cbs: list[np.ndarray], info: SegInfo) -> tuple[np.ndarray, list[bool]]:
        """RX: hard-decision CBs -> (b, per-CB CRC ok). C==1 has no CB CRC (flag True)."""
        out, oks = [], []
        for cb in cbs:
            cb = np.asarray(cb, dtype=np.uint8)[:info.Kp]
            if info.C > 1:
                cb, ok = self.cb_crc.check(cb)
            else:
                ok = True
            out.append(cb); oks.append(ok)
        return np.concatenate(out), oks
