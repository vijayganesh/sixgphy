"""Polar -- 3GPP NR Polar encoder and Successive Cancellation List (SCL) decoder (block B08).

3GPP TS 38.212 clause 5.3.1 (Polar coding):
  - Mother code length N = 2^n, n in 5..10 (N in 32..1024).
  - Polar transform G_N = F^{kron n} via O(N log N) butterfly XOR.
  - RX: LLR-based min-sum Successive Cancellation List (SCL) decoder with optional
    CRC-aided path selection (CA-SCL).

6G-open parameters: Medium (mother code max N=1024, min-rate R_min=1/8, reliability
sequence, and SCL list size L).
"""
from __future__ import annotations
import math
import numpy as np


def _polar_reliability_seq(N: int) -> np.ndarray:
    """Polarization-weight reliability ordering Q_0^{N-1} from least to most reliable."""
    n = int(math.log2(N))
    idx = np.arange(N, dtype=np.int32)
    weights = np.zeros(N, dtype=np.float64)
    for j in range(n):
        weights += ((idx >> j) & 1) * (2.0 ** (j / 4.0))
    return np.argsort(weights, kind="stable").astype(np.int32)


def _polar_transform(u: np.ndarray) -> np.ndarray:
    """In-place-style O(N log N) Arikan polar transform u @ G_N (mod 2)."""
    x = u.copy()
    N = x.size
    step = 1
    while step < N:
        x_view = x.reshape(-1, 2 * step)
        x_view[:, :step] ^= x_view[:, step:]
        step <<= 1
    return x


class Polar:
    N_MIN = 5
    N_MAX_DL = 9
    N_MAX_UL = 10

    def __init__(self, K: int, E: int, n_max: int = 9, frozen_mask: np.ndarray | None = None):
        if K <= 0 or E <= 0:
            raise ValueError(f"K and E must be positive, got K={K}, E={E}")
        if n_max not in (9, 10):
            raise ValueError(f"n_max must be 9 (DL) or 10 (UL), got {n_max}")
        self.K = int(K)
        self.E = int(E)
        self.n_max = int(n_max)
        self.N = self.select_N(self.K, self.E, self.n_max)
        self.n = int(math.log2(self.N))
        if self.K > self.N:
            raise ValueError(f"K={self.K} exceeds mother code length N={self.N}")

        self.Q = _polar_reliability_seq(self.N)
        if frozen_mask is not None:
            fm = np.asarray(frozen_mask, dtype=bool)
            if fm.shape != (self.N,) or int(np.sum(~fm)) != self.K:
                raise ValueError("frozen_mask must have length N with exactly K False (info) entries")
            self.frozen_mask = fm
        else:
            # Most reliable K indices are info bits; remaining N - K are frozen (0)
            self.info_idx = np.sort(self.Q[self.N - self.K:])
            fm = np.ones(self.N, dtype=bool)
            fm[self.info_idx] = False
            self.frozen_mask = fm
        self.info_idx = np.where(~self.frozen_mask)[0].astype(np.int32)

    @classmethod
    def select_N(cls, K: int, E: int, n_max: int = 9) -> int:
        """TS 38.212 5.3.1: select mother code length N = 2^n."""
        cl2_e = math.ceil(math.log2(E))
        if E <= (9 / 8) * (1 << (cl2_e - 1)) and (K / E) < (9 / 16):
            n1 = cl2_e - 1
        else:
            n1 = cl2_e
        n2 = math.ceil(math.log2(8 * K))
        n = max(min(n1, n2, n_max), cls.N_MIN)
        return 1 << n

    # --- TX -------------------------------------------------------------------
    def encode(self, c: np.ndarray) -> np.ndarray:
        """TX: c (K uint8 info bits) -> d (N uint8 mother-code bits)."""
        arr = np.asarray(c, dtype=np.uint8)
        if arr.shape != (self.K,):
            raise ValueError(f"expected shape ({self.K},), got {arr.shape}")
        u = np.zeros(self.N, dtype=np.uint8)
        u[self.info_idx] = arr
        return _polar_transform(u)

    # --- RX -------------------------------------------------------------------
    def decode(self, llr: np.ndarray, L: int = 8, crc=None) -> tuple[np.ndarray, bool]:
        """RX: LLR-based min-sum SCL decoder. Returns (c_hat uint8 of length K, crc_ok)."""
        arr = np.asarray(llr, dtype=np.float64)
        if arr.shape != (self.N,):
            raise ValueError(f"expected LLR shape ({self.N},), got {arr.shape}")
        if L < 1:
            raise ValueError(f"list size L must be >= 1, got {L}")

        # Active paths: list of (u_hat[0..N-1], path_metric)
        # For N <= 1024, recursive SC tree traversal with list pruning at each leaf
        paths_u = np.zeros((1, self.N), dtype=np.uint8)
        paths_pm = np.zeros(1, dtype=np.float64)

        def _sc_node(llrs_in: np.ndarray, bits_out: np.ndarray, i_start: int,
                     p_u: np.ndarray, p_pm: np.ndarray):
            m = llrs_in.shape[1]
            if m == 1:
                bit_pos = i_start
                l_val = llrs_in[:, 0]
                if self.frozen_mask[bit_pos]:
                    # Frozen bit = 0: penalize if LLR < 0
                    p_pm = p_pm + np.maximum(0.0, -l_val)
                    bits_out[:, 0] = 0
                    p_u[:, bit_pos] = 0
                    return bits_out, p_u, p_pm
                else:
                    # Info bit: fork each path into 0 and 1
                    n_p = p_u.shape[0]
                    pm0 = p_pm + np.maximum(0.0, -l_val)
                    pm1 = p_pm + np.maximum(0.0, l_val)
                    all_pm = np.concatenate([pm0, pm1])
                    all_u = np.concatenate([p_u, p_u], axis=0)
                    all_b = np.concatenate([np.zeros(n_p, dtype=np.uint8), np.ones(n_p, dtype=np.uint8)])
                    all_u[:, bit_pos] = all_b

                    if all_pm.size > L:
                        keep = np.argpartition(all_pm, L)[:L]
                        keep = keep[np.argsort(all_pm[keep])]
                    else:
                        keep = np.argsort(all_pm)

                    p_u = all_u[keep]
                    p_pm = all_pm[keep]
                    b_sel = all_b[keep][:, None]
                    return b_sel, p_u, p_pm

            half = m // 2
            a = llrs_in[:, :half]
            b = llrs_in[:, half:]
            # f(a, b) = sign(a)*sign(b)*min(|a|, |b|)
            l_left = np.where((a < 0) ^ (b < 0), -1.0, 1.0) * np.minimum(np.abs(a), np.abs(b))
            u_left = np.empty((llrs_in.shape[0], half), dtype=np.uint8)
            u_left, p_u, p_pm = _sc_node(l_left, u_left, i_start, p_u, p_pm)

            # Re-index a, b if paths were forked/pruned? Track via parent index!
            return None  # unreachable: handled below with explicit parent tracking

        # Clean iterative-tree SCL with explicit path-history indexing
        return self._scl_decode(arr, L=L, crc=crc)

    def _scl_decode(self, llr: np.ndarray, L: int, crc) -> tuple[np.ndarray, bool]:
        """LLR-based min-sum SCL decoder with parent-index tracking across tree."""
        N, n = self.N, self.n
        # State per active path: alpha[level] of shape (P, 2^(n-level)), beta[level] of shape (P, 2^(n-level))
        # Use recursive helper that returns (beta_out, parent_idx_map, p_u, p_pm)
        def _recurse(alpha: np.ndarray, i_start: int, p_u: np.ndarray, p_pm: np.ndarray):
            m = alpha.shape[1]
            if m == 1:
                l_val = alpha[:, 0]
                if self.frozen_mask[i_start]:
                    p_pm = p_pm + np.maximum(0.0, -l_val)
                    p_u[:, i_start] = 0
                    return np.zeros((p_u.shape[0], 1), dtype=np.uint8), np.arange(p_u.shape[0]), p_u, p_pm
                n_p = p_u.shape[0]
                pm0 = p_pm + np.maximum(0.0, -l_val)
                pm1 = p_pm + np.maximum(0.0, l_val)
                all_pm = np.concatenate([pm0, pm1])
                all_u = np.concatenate([p_u, p_u], axis=0)
                all_b = np.concatenate([np.zeros(n_p, dtype=np.uint8), np.ones(n_p, dtype=np.uint8)])
                parents = np.concatenate([np.arange(n_p), np.arange(n_p)])
                all_u[:, i_start] = all_b
                if all_pm.size > L:
                    keep = np.argpartition(all_pm, L)[:L]
                    keep = keep[np.argsort(all_pm[keep])]
                else:
                    keep = np.argsort(all_pm)
                return all_b[keep][:, None], parents[keep], all_u[keep], all_pm[keep]

            half = m // 2
            a = alpha[:, :half]
            b = alpha[:, half:]
            l_left = np.where((a < 0) ^ (b < 0), -1.0, 1.0) * np.minimum(np.abs(a), np.abs(b))
            beta_l, par_l, p_u, p_pm = _recurse(l_left, i_start, p_u, p_pm)

            # Reorder a, b to match surviving paths from left child
            a_l = a[par_l]
            b_l = b[par_l]
            l_right = b_l + (1.0 - 2.0 * beta_l.astype(np.float64)) * a_l
            beta_r, par_r, p_u, p_pm = _recurse(l_right, i_start + half, p_u, p_pm)

            beta_l_r = beta_l[par_r]
            beta_out = np.concatenate([beta_l_r ^ beta_r, beta_r], axis=1)
            return beta_out, par_l[par_r], p_u, p_pm

        p_u0 = np.zeros((1, N), dtype=np.uint8)
        p_pm0 = np.zeros(1, dtype=np.float64)
        _, _, paths_u, paths_pm = _recurse(llr[None, :], 0, p_u0, p_pm0)

        order = np.argsort(paths_pm)
        if crc is not None:
            for idx in order:
                c_cand = paths_u[idx, self.info_idx]
                _, ok = crc.check(c_cand)
                if ok:
                    return c_cand, True
            return paths_u[order[0], self.info_idx], False

        return paths_u[order[0], self.info_idx], True
