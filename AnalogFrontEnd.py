"""AnalogFrontEnd -- RF / Analog Front-End (AFE) impairment model for real-time validation.

Models DAC/ADC quantization, PA nonlinearity (Rapp model), I/Q imbalance,
Carrier Frequency Offset (CFO), Wiener phase noise, and AWGN thermal noise
on time-domain complex128 baseband I/Q samples (n_ports, n_samples).
"""
from __future__ import annotations
import numpy as np


class AnalogFrontEnd:
    def __init__(
        self,
        sample_rate: float = 30.72e6,
        snr_db: float | None = 25.0,
        cfo_hz: float = 0.0,
        phase_noise_std: float = 0.0,
        pa_sat: float | None = None,
        pa_p: float = 2.0,
        iq_gain_imb: float = 0.0,
        iq_phase_imb_rad: float = 0.0,
        adc_bits: int | None = None,
    ):
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if adc_bits is not None and not (4 <= adc_bits <= 16):
            raise ValueError("adc_bits must be in 4..16")
        self.fs = float(sample_rate)
        self.snr_db = snr_db
        self.cfo_hz = float(cfo_hz)
        self.phase_noise_std = float(phase_noise_std)
        self.pa_sat = pa_sat
        self.pa_p = float(pa_p)
        self.iq_gain_imb = float(iq_gain_imb)
        self.iq_phase_imb_rad = float(iq_phase_imb_rad)
        self.adc_bits = adc_bits

    def _apply_pa(self, x: np.ndarray) -> np.ndarray:
        if self.pa_sat is None:
            return x
        mag = np.abs(x)
        return x / np.power(1.0 + np.power(mag / self.pa_sat, 2.0 * self.pa_p), 1.0 / (2.0 * self.pa_p))

    def _apply_iq_imbalance(self, x: np.ndarray) -> np.ndarray:
        if self.iq_gain_imb == 0.0 and self.iq_phase_imb_rad == 0.0:
            return x
        g = 1.0 + self.iq_gain_imb
        phi = self.iq_phase_imb_rad
        i_out = x.real
        q_out = g * (x.imag * np.cos(phi) - x.real * np.sin(phi))
        return i_out + 1j * q_out

    def _apply_adc(self, x: np.ndarray) -> np.ndarray:
        if self.adc_bits is None:
            return x
        peak = max(float(np.max(np.abs(x.real))), float(np.max(np.abs(x.imag))), 1e-12)
        levels = float((1 << (self.adc_bits - 1)) - 1)
        re_q = np.clip(np.round(x.real / peak * levels), -levels, levels) * (peak / levels)
        im_q = np.clip(np.round(x.imag / peak * levels), -levels, levels) * (peak / levels)
        return re_q + 1j * im_q

    def pass_through(self, tx_iq: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Pass (n_ports, n_samples) complex128 TX I/Q through AFE impairments -> RX I/Q."""
        x = np.asarray(tx_iq, dtype=np.complex128)
        if x.ndim != 2:
            raise ValueError(f"expected 2-D (n_ports, n_samples), got {x.shape}")
        if rng is None:
            rng = np.random.default_rng(0)

        y = self._apply_pa(x)
        y = self._apply_iq_imbalance(y)

        n_samples = y.shape[1]
        if self.cfo_hz != 0.0:
            t = np.arange(n_samples, dtype=np.float64) / self.fs
            y = y * np.exp(1j * 2.0 * np.pi * self.cfo_hz * t)[None, :]

        if self.phase_noise_std > 0.0:
            pn = np.cumsum(rng.normal(0.0, self.phase_noise_std, size=y.shape), axis=1)
            y = y * np.exp(1j * pn)

        if self.snr_db is not None:
            sig_pow = float(np.mean(np.abs(y) ** 2))
            nvar = sig_pow * (10.0 ** (-self.snr_db / 10.0))
            noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
            y = y + noise

        return self._apply_adc(y)

    def compensate_cfo(self, rx_iq: np.ndarray) -> np.ndarray:
        """Ideal CFO derotation helper for RX verification."""
        if self.cfo_hz == 0.0:
            return rx_iq
        t = np.arange(rx_iq.shape[1], dtype=np.float64) / self.fs
        return rx_iq * np.exp(-1j * 2.0 * np.pi * self.cfo_hz * t)[None, :]
