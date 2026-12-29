"""Tests for Scrambling.py (block B12). Run: python -m pytest -q test_Scrambling.py"""
import numpy as np
import pytest
from Scrambling import Scrambling


def test_pdsch_c_init_formula():
    sc = Scrambling.for_pdsch(n_rnti=0x4601, n_id=42, q=1)
    assert sc.c_init == (0x4601 << 15) + (1 << 14) + 42


def test_gold_sequence_matches_independent_lfsr():
    """Verify Gold sequence against an independent bit-by-bit LFSR for c_init=0 and non-zero."""
    for c_init in (0, 0x1234567):
        sc = Scrambling(c_init)
        seq = sc.sequence(200)
        assert seq.shape == (200,) and seq.dtype == np.uint8

        x1 = [1] + [0] * 30
        x2 = [(c_init >> i) & 1 for i in range(31)]
        expected = []
        for n in range(1600 + 200):
            if n >= 1600:
                expected.append(x1[0] ^ x2[0])
            nx1 = x1[3] ^ x1[0]
            nx2 = x2[3] ^ x2[2] ^ x2[1] ^ x2[0]
            x1 = x1[1:] + [nx1]
            x2 = x2[1:] + [nx2]
        assert np.array_equal(seq, np.array(expected, dtype=np.uint8))


def test_scramble_descramble_round_trip():
    rng = np.random.default_rng(12)
    bits = rng.integers(0, 2, 1024, dtype=np.uint8)
    sc = Scrambling.for_pdsch(n_rnti=100, n_id=0)
    scrambled = sc.scramble(bits)
    assert scrambled.dtype == np.uint8 and not np.array_equal(scrambled, bits)

    # Soft LLR descrambling (+5.0 for 0, -5.0 for 1)
    rx_llr = (1.0 - 2.0 * scrambled.astype(np.float64)) * 5.0
    descrambled_llr = sc.descramble(rx_llr)
    assert descrambled_llr.dtype == np.float64
    assert np.array_equal((descrambled_llr < 0).astype(np.uint8), bits)


def test_validation_errors():
    with pytest.raises(ValueError):
        Scrambling(-1)
    with pytest.raises(ValueError):
        Scrambling(1 << 31)
    with pytest.raises(ValueError):
        Scrambling.for_pdsch(70000, 0)
    with pytest.raises(ValueError):
        Scrambling.for_pdsch(0, 1024)
    with pytest.raises(ValueError):
        Scrambling.for_pdsch(0, 0, q=2)
