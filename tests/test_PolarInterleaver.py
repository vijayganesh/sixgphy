"""Tests for PolarInterleaver.py (block B07)."""
import numpy as np
import pytest
from PolarInterleaver import PolarInterleaver


@pytest.mark.parametrize("K", [1, 32, 64, 164])
def test_interleave_deinterleave_round_trip(K):
    rng = np.random.default_rng(K)
    c = rng.integers(0, 2, K, dtype=np.uint8)
    pi = PolarInterleaver(K, enable=True)
    cp = pi.interleave(c)
    assert cp.shape == (K,) and cp.dtype == np.uint8
    assert np.array_equal(pi.deinterleave(cp), c)

    # Soft LLR deinterleave
    llr = (1.0 - 2.0 * cp.astype(np.float64)) * 3.0
    rec_llr = pi.deinterleave(llr)
    assert np.array_equal((rec_llr < 0).astype(np.uint8), c)


def test_identity_when_disabled():
    c = np.array([1, 0, 1, 1, 0], dtype=np.uint8)
    pi = PolarInterleaver(5, enable=False)
    assert np.array_equal(pi.interleave(c), c)
    assert np.array_equal(pi.deinterleave(c), c)


def test_validation_errors():
    with pytest.raises(ValueError):
        PolarInterleaver(0)
    with pytest.raises(ValueError):
        PolarInterleaver(165)
    with pytest.raises(ValueError):
        PolarInterleaver(10).interleave(np.zeros(9, dtype=np.uint8))
