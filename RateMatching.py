"""RateMatching -- LDPC rate matching and soft LLR rate recovery (block B04).

3GPP TS 38.212 clause 5.4.2.1 (bit selection and pruning of filler bits), Tables 5.4.2.1-1/2.
TX: d0..d(N-1) per code block -> e0..e(E_r-1) uint8 bits, skipping filler positions
    K'-2*Zc .. K-2*Zc-1 inside the circular buffer of size N_cb.
RX: e_llr0..e_llr(E_r-1) per code block -> d_llr0..d_llr(N-1) float64 LLRs, summing
    repeated positions (chase combining across wrap-around), setting filler positions
    to +inf (known 0 bit, LLR = log P(0)/P(1) > 0), and unvisited positions to 0.0.
    Also provides prepend_punctured() to insert 2*Zc zeros at front for full Nb*Zc decoder input.

6G-open parameters: RV starting-position coefficients, LBRM reference code rate (R_LBRM = 2/3),
and per-CB output length allocation rule.
"""
from __future__ import annotations
import math
import numpy as np
from Segmentation import SegInfo


class RateMatching:
    # Table 5.4.2.1-2: k0 = floor(coeff * N_cb / N) * Zc, where N = 66*Zc (BG1) or 50*Zc (BG2)
    RV_COEFFS = {1: (0, 17, 33, 56), 2: (0, 13, 25, 43)}
    NCOLS = {1: 66, 2: 50}
    R_LBRM = 2 / 3

    def __init__(self, bg: int, Zc: int, Kp: int, K: int, N_ref: int | None = None):
        if bg not in (1, 2):
            raise ValueError("base graph must be 1 or 2")
        if Zc <= 0 or Kp < 2 * Zc or K < Kp:
            raise ValueError(f"invalid (Zc={Zc}, Kp={Kp}, K={K}); require 2*Zc <= Kp <= K")
        if N_ref is not None and N_ref <= 0:
            raise ValueError("N_ref must be positive when LBRM is enabled")
        self.bg, self.Zc, self.Kp, self.K, self.N_ref = bg, Zc, Kp, K, N_ref
        self.N = self.NCOLS[bg] * Zc
        self.N_cb = min(self.N, N_ref) if N_ref is not None else self.N
        self.filler_start = Kp - 2 * Zc
        self.filler_end = K - 2 * Zc

        # Valid (non-filler) indices inside circular buffer 0..N_cb-1
        all_idx = np.arange(self.N_cb, dtype=np.int32)
        valid_mask = (all_idx < self.filler_start) | (all_idx >= self.filler_end)
        self._valid_idx = all_idx[valid_mask]
        if self._valid_idx.size == 0:
            raise ValueError("circular buffer contains no non-filler bits")

    @classmethod
    def from_seg(cls, info: SegInfo, tbs_lbrm: int | None = None) -> "RateMatching":
        n_ref = None
        if tbs_lbrm is not None:
            n_ref = math.floor(tbs_lbrm / (info.C * cls.R_LBRM))
        return cls(info.bg, info.Zc, info.Kp, info.K, N_ref=n_ref)

    def k0(self, rv: int) -> int:
        """Starting position k0 in circular buffer 0..N_cb-1 (Table 5.4.2.1-2)."""
        if rv not in (0, 1, 2, 3):
            raise ValueError(f"rv must be in 0..3, got {rv}")
        coeff = self.RV_COEFFS[self.bg][rv]
        return (coeff * self.N_cb // self.N) * self.Zc

    @staticmethod
    def cb_output_lengths(G: int, C: int, Qm: int, Nl: int = 1) -> list[int]:
        """TS 38.212 5.4.2.1: per-CB rate-matched bit lengths E_0..E_(C-1) summing to <= G."""
        if C <= 0 or Qm <= 0 or Nl <= 0:
            raise ValueError("C, Qm, Nl must be positive")
        unit = Nl * Qm
        if G < C * unit:
            raise ValueError(f"G={G} too small for C={C} code blocks with Nl*Qm={unit}")
        total_sym = G // unit
        gamma = total_sym % C
        e_low = unit * (G // (unit * C))
        e_high = unit * math.ceil(G / (unit * C))
        # Spec: E_r = e_low if r <= C - gamma - 1 else e_high
        return [e_low if r <= C - gamma - 1 else e_high for r in range(C)]

    def selection_indices(self, E: int, rv: int = 0) -> np.ndarray:
        """Exact circular-buffer indices in d[0..N-1] selected for E output bits."""
        if E <= 0:
            raise ValueError(f"output length E must be positive, got {E}")
        start_pos = int(np.searchsorted(self._valid_idx, self.k0(rv), side="left"))
        if start_pos == self._valid_idx.size:
            start_pos = 0
        seq = (start_pos + np.arange(E, dtype=np.int64)) % self._valid_idx.size
        return self._valid_idx[seq]

    # --- TX -------------------------------------------------------------------
    def match(self, d: np.ndarray, E: int, rv: int = 0) -> np.ndarray:
        """TX single CB: d (N uint8 bits) -> e (E uint8 bits)."""
        arr = np.asarray(d, dtype=np.uint8)
        if arr.shape != (self.N,):
            raise ValueError(f"expected d of shape ({self.N},), got {arr.shape}")
        return arr[self.selection_indices(E, rv)]

    def match_cbs(self, cbs: list[np.ndarray], E_list: list[int] | int, rv: int = 0) -> list[np.ndarray]:
        """TX list of C code blocks -> list of C rate-matched bit arrays."""
        es = [E_list] * len(cbs) if isinstance(E_list, int) else list(E_list)
        if len(es) != len(cbs):
            raise ValueError(f"E_list length {len(es)} != number of CBs {len(cbs)}")
        return [self.match(cb, e, rv) for cb, e in zip(cbs, es)]

    # --- RX -------------------------------------------------------------------
    def recover(self, e_llr: np.ndarray, rv: int = 0, filler_llr: float = np.inf) -> np.ndarray:
        """RX single CB: e_llr (E float LLRs) -> d_llr (N float64 LLRs)."""
        llr = np.asarray(e_llr, dtype=np.float64)
        if llr.ndim != 1 or llr.size == 0:
            raise ValueError(f"expected non-empty 1-D LLR array, got {llr.shape}")
        out = np.zeros(self.N, dtype=np.float64)
        np.add.at(out, self.selection_indices(llr.size, rv), llr)
        if self.filler_end > self.filler_start:
            out[self.filler_start:self.filler_end] = filler_llr
        return out

    def recover_cbs(self, cbs_llr: list[np.ndarray], rv: int = 0,
                    filler_llr: float = np.inf) -> list[np.ndarray]:
        """RX list of C rate-matched LLR arrays -> list of C recovered LLR arrays of length N."""
        return [self.recover(llr, rv=rv, filler_llr=filler_llr) for llr in cbs_llr]

    def prepend_punctured(self, d_llr: np.ndarray) -> np.ndarray:
        """Prepend 2*Zc zero LLRs (punctured systematic columns) -> full Nb*Zc decoder buffer."""
        arr = np.asarray(d_llr, dtype=np.float64)
        if arr.shape[-1] != self.N:
            raise ValueError(f"expected last dimension {self.N}, got {arr.shape}")
        pad_shape = arr.shape[:-1] + (2 * self.Zc,)
        return np.concatenate([np.zeros(pad_shape, dtype=np.float64), arr], axis=-1)
