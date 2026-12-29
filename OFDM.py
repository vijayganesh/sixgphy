"""OFDM -- 3GPP NR OFDM modulator and demodulator (IFFT + Cyclic Prefix) to AFE boundary.

3GPP TS 38.211 clause 5.3.1 (OFDM baseband signal generation).
TX: (n_ports, n_sc, n_sym) frequency-domain RE grid -> (n_ports, n_samples) time-domain I/Q.
    Centers n_sc subcarriers around DC in an N_fft-point unitary IFFT and prepends CP.
RX: (n_ports, n_samples) time-domain I/Q -> removes CP, applies unitary FFT -> (n_ports, n_sc, n_sym).

6G-open parameters: N_fft, subcarrier spacing, and CP length ratios.
"""
from __future__ import annotations
import numpy as np


class OFDM:
    def __init__(self, n_sc: int, n_fft: int = 256, cp_len: int = 18):
        if n_sc <= 0 or n_fft < n_sc or (n_fft & (n_fft - 1)) != 0:
            raise ValueError(f"require power-of-2 n_fft >= n_sc > 0, got n_sc={n_sc}, n_fft={n_fft}")
        if cp_len < 0 or cp_len >= n_fft:
            raise ValueError(f"cp_len must be in 0..{n_fft - 1}, got {cp_len}")
        self.n_sc = int(n_sc)
        self.n_fft = int(n_fft)
        self.cp_len = int(cp_len)
        self.sym_len = self.n_fft + self.cp_len
        self._scale = np.sqrt(float(self.n_fft))

        # Map n_sc centered subcarriers (skipping DC at 0) into shifted FFT bins
        half = self.n_sc // 2
        self._sc_bins = np.r_[self.n_fft - half : self.n_fft, 1 : self.n_sc - half + 1]

    # --- TX -------------------------------------------------------------------
    def modulate(self, grid: np.ndarray) -> np.ndarray:
        """TX: (n_ports, n_sc, n_sym) -> (n_ports, n_sym * (n_fft + cp_len)) complex128."""
        g = np.asarray(grid, dtype=np.complex128)
        if g.ndim != 3 or g.shape[1] != self.n_sc:
            raise ValueError(f"expected shape (n_ports, {self.n_sc}, n_sym), got {g.shape}")
        n_ports, _, n_sym = g.shape
        fft_in = np.zeros((n_ports, n_sym, self.n_fft), dtype=np.complex128)
        fft_in[:, :, self._sc_bins] = g.transpose(0, 2, 1)
        time_syms = np.fft.ifft(fft_in, axis=-1) * self._scale
        if self.cp_len > 0:
            time_syms = np.concatenate([time_syms[:, :, -self.cp_len:], time_syms], axis=-1)
        return time_syms.reshape(n_ports, n_sym * self.sym_len)

    # --- RX -------------------------------------------------------------------
    def demodulate(self, iq: np.ndarray) -> np.ndarray:
        """RX: (n_ports, n_sym * (n_fft + cp_len)) -> (n_ports, n_sc, n_sym) complex128."""
        x = np.asarray(iq, dtype=np.complex128)
        if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % self.sym_len != 0:
            raise ValueError(f"expected shape (n_ports, k*{self.sym_len}), got {x.shape}")
        n_ports = x.shape[0]
        n_sym = x.shape[1] // self.sym_len
        blocks = x.reshape(n_ports, n_sym, self.sym_len)[:, :, self.cp_len:]
        freq = np.fft.fft(blocks, axis=-1) / self._scale
        return freq[:, :, self._sc_bins].transpose(0, 2, 1).copy()
