"""Tests for PBCHInterleaver.py (block B11)."""
import numpy as np
import pytest
from PBCHInterleaver import PBCHInterleaver


def test_pbch_interleave_deinterleave():
    rng = np.random.default_rng(32)
    a = rng.integers(0, 2, 32, dtype=np.uint8)
    pi = PBCHInterleaver()
    a_bar = pi.interleave(a)
    assert a_bar.shape == (32,) and a_bar.dtype == np.uint8
    assert not np.array_equal(a_bar, a)
    assert np.array_equal(pi.deinterleave(a_bar), a)


def test_validation_errors():
    with pytest.raises(ValueError):
        PBCHInterleaver().interleave(np.zeros(31, dtype=np.uint8))
    with pytest.raises(ValueError):
        PBCHInterleaver().deinterleave(np.zeros(33, dtype=np.uint8))
