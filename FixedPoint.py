"""FixedPoint -- Signed 6-8 bit fixed-point LLR quantizer for VLSI/RTL verification.

Plan Rule 2: Soft values are float LLRs in the golden model and signed fixed-point
(6 to 8 bits) in hardware. Preserves +inf (filler) as max positive integer.
"""
from __future__ import annotations
import numpy as np


class FixedPoint:
    def __init__(self, bits: int = 8, frac_bits: int = 3):
        if not (4 <= bits <= 16) or not (0 <= frac_bits < bits):
            raise ValueError(f"invalid fixed-point format Q({bits - frac_bits}.{frac_bits})")
        self.bits = int(bits)
        self.frac_bits = int(frac_bits)
        self.scale = float(1 << self.frac_bits)
        self.q_max = (1 << (self.bits - 1)) - 1
        self.q_min = -(1 << (self.bits - 1))

    def quantize_int(self, llr: np.ndarray) -> np.ndarray:
        """Quantize float64 LLRs to signed integer array (int8 for <=8 bits, int16 otherwise)."""
        arr = np.asarray(llr, dtype=np.float64)
        scaled = np.round(np.where(np.isposinf(arr), self.q_max, arr * self.scale))
        clipped = np.clip(scaled, self.q_min, self.q_max)
        dtype = np.int8 if self.bits <= 8 else np.int16
        return clipped.astype(dtype)

    def dequantize(self, q_llr: np.ndarray) -> np.ndarray:
        """Convert quantized integer LLRs back to float64 for golden-model comparison."""
        return np.asarray(q_llr, dtype=np.float64) / self.scale

    def quantize(self, llr: np.ndarray) -> np.ndarray:
        """Round-trip quantize+dequantize to simulate RTL fixed-point precision in float64."""
        return self.dequantize(self.quantize_int(llr))
