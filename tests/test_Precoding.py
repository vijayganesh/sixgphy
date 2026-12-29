"""Tests for Precoding.py (block B16)."""
import numpy as np
import pytest
from Precoding import Precoding


def test_precoding_and_zf_mmse_equalization():
    rng = np.random.default_rng(16)
    W = (rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))) / np.sqrt(8.0)
    H = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(8.0)
    pc = Precoding(W)
    x = (rng.standard_normal((2, 50)) + 1j * rng.standard_normal((2, 50))) / np.sqrt(2.0)

    y = H @ pc.precode(x)
    assert np.allclose(pc.equalize(y, H=H, method="zf"), x, atol=1e-10)
    assert np.allclose(pc.equalize(y, H=H, noise_var=1e-6, method="mmse"), x, atol=1e-4)


def test_validation_errors():
    with pytest.raises(ValueError):
        Precoding(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        Precoding.identity(2).equalize(np.zeros((2, 10)), method="bad")
