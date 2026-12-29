"""Tests for PolarRateMatching.py (block B09)."""
import numpy as np
import pytest
from PolarRateMatching import PolarRateMatching


@pytest.mark.parametrize("K,E,N,expected_mode", [
    (36, 128, 128, "repetition"),
    (36, 200, 128, "repetition"),
    (36, 100, 128, "puncturing"),   # 36/100 = 0.36 <= 7/16
    (60, 100, 128, "shortening"),   # 60/100 = 0.60 > 7/16
])
def test_all_three_modes_round_trip(K, E, N, expected_mode):
    rm = PolarRateMatching(K, E, N)
    assert rm.mode == expected_mode
    rng = np.random.default_rng(K + E)
    d = rng.integers(0, 2, N, dtype=np.uint8)
    e = rm.match(d)
    assert e.shape == (E,) and e.dtype == np.uint8

    e_llr = (1.0 - 2.0 * e.astype(np.float64)) * 4.0
    d_llr = rm.recover(e_llr)
    assert d_llr.shape == (N,) and d_llr.dtype == np.float64
    if expected_mode == "repetition":
        assert np.array_equal((d_llr < 0).astype(np.uint8), d)
    elif expected_mode == "shortening":
        assert np.sum(np.isposinf(d_llr)) == N - E
    else:
        assert np.sum(d_llr == 0.0) == N - E


def test_validation_errors():
    with pytest.raises(ValueError):
        PolarRateMatching(10, 20, 30)  # N not power of 2
    rm = PolarRateMatching(36, 100, 128)
    with pytest.raises(ValueError):
        rm.match(np.zeros(64, dtype=np.uint8))
    with pytest.raises(ValueError):
        rm.recover(np.zeros(50, dtype=np.float64))
