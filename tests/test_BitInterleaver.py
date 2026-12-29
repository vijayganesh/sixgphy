"""Tests for BitInterleaver.py (block B05). Run: python -m pytest -q test_BitInterleaver.py"""
import numpy as np
import pytest
from BitInterleaver import BitInterleaver


@pytest.mark.parametrize("Qm", [1, 2, 4, 6, 8, 10, 12])
def test_matches_spec_formula_and_round_trip(Qm):
    """TS 38.212 5.4.2.2: f_{i + j*Q_m} = e_{i*(E/Q_m) + j}."""
    E = Qm * 37
    rng = np.random.default_rng(Qm * 13)
    e = rng.integers(0, 2, E, dtype=np.uint8)
    bi = BitInterleaver(Qm)
    f = bi.interleave(e)
    assert f.shape == (E,) and f.dtype == np.uint8

    # Direct index-by-index spec check
    expected = np.empty(E, dtype=np.uint8)
    cols = E // Qm
    for j in range(cols):
        for i in range(Qm):
            expected[i + j * Qm] = e[i * cols + j]
    assert np.array_equal(f, expected)

    # Soft LLR deinterleaver exact inverse
    f_llr = rng.standard_normal(E)
    # Apply same forward permutation to floats via indices
    idx_perm = bi.interleave(np.arange(E, dtype=np.int64)) if E < 256 else None
    e_llr = (1.0 - 2.0 * e) * np.arange(1, E + 1, dtype=np.float64)
    f_llr_from_e = e_llr.reshape(Qm, cols).T.reshape(-1)
    recovered = bi.deinterleave(f_llr_from_e)
    assert recovered.dtype == np.float64 and np.array_equal(recovered, e_llr)
    if idx_perm is not None:
        assert np.array_equal(f, e[idx_perm])


def test_multi_cb_helpers():
    bi = BitInterleaver(6)  # 64QAM
    rng = np.random.default_rng(5)
    cbs = [rng.integers(0, 2, 120, dtype=np.uint8), rng.integers(0, 2, 126, dtype=np.uint8)]
    inter = bi.interleave_cbs(cbs)
    llrs = [(1.0 - 2.0 * f.astype(np.float64)) * 4.0 for f in inter]
    deinter = bi.deinterleave_cbs(llrs)
    for orig, rec_llr in zip(cbs, deinter):
        assert np.array_equal((rec_llr < 0).astype(np.uint8), orig)


def test_validation_errors():
    with pytest.raises(ValueError):
        BitInterleaver(3)
    with pytest.raises(ValueError):
        BitInterleaver(5)
    bi = BitInterleaver(4)
    with pytest.raises(ValueError):
        bi.interleave(np.zeros(10, dtype=np.uint8))  # not divisible by Qm=4
    with pytest.raises(ValueError):
        bi.deinterleave(np.zeros(0, dtype=np.float64))
