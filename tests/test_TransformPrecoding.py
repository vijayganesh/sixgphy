"""Tests for TransformPrecoding.py (block B15)."""
import numpy as np
import pytest
from TransformPrecoding import TransformPrecoding


def test_unitary_dft_power_and_round_trip():
    tp = TransformPrecoding(m_sc=24)
    rng = np.random.default_rng(15)
    x = rng.standard_normal((2, 24 * 5)) + 1j * rng.standard_normal((2, 24 * 5))
    y = tp.precode(x)
    assert y.shape == x.shape and y.dtype == np.complex128
    # Parseval's theorem: unitary DFT preserves total energy
    assert np.isclose(np.sum(np.abs(y) ** 2), np.sum(np.abs(x) ** 2))
    assert np.allclose(tp.deprecode(y), x)


def test_validation_errors():
    with pytest.raises(ValueError):
        TransformPrecoding(10)  # not multiple of 12
    with pytest.raises(ValueError):
        TransformPrecoding(12).precode(np.zeros(14, dtype=np.complex128))
