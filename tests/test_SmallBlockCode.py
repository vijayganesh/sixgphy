"""Tests for SmallBlockCode.py (block B10) and PUCCH 1-11 bit chain."""
import numpy as np
import pytest
from SmallBlockCode import SmallBlockCode
from Scrambling import Scrambling
from Modulation import Modulation


@pytest.mark.parametrize("K,E", [(1, 12), (2, 18), (3, 32), (6, 48), (11, 64)])
def test_small_block_encode_and_ml_decode(K, E):
    rng = np.random.default_rng(K * 17 + E)
    c = rng.integers(0, 2, K, dtype=np.uint8)
    sbc = SmallBlockCode(K, E)
    e = sbc.encode(c)
    assert e.shape == (E,) and e.dtype == np.uint8

    # PUCCH QPSK + Scrambling + AWGN (4 dB)
    sc = Scrambling.for_pdsch(n_rnti=0x100, n_id=5)
    mod = Modulation(2)
    tx_syms = mod.map(sc.scramble(e))
    nvar = 10 ** (-4.0 / 10.0)
    noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
    rx_llr = sc.descramble(mod.demap(tx_syms + noise, nvar))
    c_hat = sbc.decode(rx_llr)
    assert np.array_equal(c_hat, c)


def test_validation_errors():
    with pytest.raises(ValueError):
        SmallBlockCode(0, 10)
    with pytest.raises(ValueError):
        SmallBlockCode(12, 32)
    with pytest.raises(ValueError):
        SmallBlockCode(4, 32).encode(np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        SmallBlockCode(4, 32).decode(np.zeros(30, dtype=np.float64))
