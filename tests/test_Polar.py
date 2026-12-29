"""Tests for Polar.py (block B08) and PDCCH/PBCH/PUCCH Polar chains."""
import numpy as np
import pytest
from CRC import CRC
from PolarInterleaver import PolarInterleaver
from Polar import Polar
from PolarRateMatching import PolarRateMatching
from PBCHInterleaver import PBCHInterleaver
from Scrambling import Scrambling
from Modulation import Modulation


def test_select_N_bounds():
    assert Polar.select_N(K=36, E=108, n_max=9) == 128
    assert Polar.select_N(K=64, E=864, n_max=9) == 512
    assert Polar.select_N(K=12, E=20, n_max=9) == 32


@pytest.mark.parametrize("K,E", [(20, 64), (48, 128), (64, 256)])
def test_polar_encode_and_scl_decode(K, E):
    rng = np.random.default_rng(K + E)
    c = rng.integers(0, 2, K, dtype=np.uint8)
    pol = Polar(K, E, n_max=9)
    d = pol.encode(c)
    assert d.shape == (pol.N,) and d.dtype == np.uint8

    # Noisy LLR input
    llr = (1.0 - 2.0 * d.astype(np.float64)) * 4.0 + rng.normal(0.0, 0.7, pol.N)
    c_hat, ok = pol.decode(llr, L=8)
    assert ok and np.array_equal(c_hat, c)


def test_step6_pdcch_chain_awgn():
    """PDCCH: B01 (CRC24C+RNTI) -> B07 -> B08 -> B09 -> B12 -> B13 -> AWGN -> RX."""
    A, E, rnti = 40, 216, 0x4601
    rng = np.random.default_rng(101)
    dci = rng.integers(0, 2, A, dtype=np.uint8)

    b01 = CRC.for_dci(rnti)
    c = b01.attach(dci)
    K = c.size  # 64
    b07 = PolarInterleaver(K, enable=True)
    b08 = Polar(K, E, n_max=9)
    b09 = PolarRateMatching(K, E, b08.N)
    b12 = Scrambling.for_pdsch(rnti, n_id=10)
    b13 = Modulation(2)  # QPSK

    # TX
    e = b09.match(b08.encode(b07.interleave(c)))
    tx_syms = b13.map(b12.scramble(e))

    # AWGN (6 dB)
    nvar = 10 ** (-6.0 / 10.0)
    noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
    rx_llr = b12.descramble(b13.demap(tx_syms + noise, nvar))
    d_llr = b09.recover(rx_llr)

    # CA-SCL with CRC check
    c_prime_hat, ok = b08.decode(d_llr, L=8)
    c_hat = b07.deinterleave(c_prime_hat)
    dci_hat, crc_ok = b01.check(c_hat)
    assert ok and crc_ok and np.array_equal(dci_hat, dci)


def test_step6_pbch_chain_awgn():
    """PBCH: B11 -> B01 (CRC24C) -> B07 -> B08 -> B09 -> B12 -> B13 -> AWGN -> RX."""
    E = 864
    rng = np.random.default_rng(202)
    mib = rng.integers(0, 2, 32, dtype=np.uint8)

    b11 = PBCHInterleaver()
    b01 = CRC.for_pbch()
    c = b01.attach(b11.interleave(mib))
    K = c.size  # 56
    b07 = PolarInterleaver(K, enable=True)
    b08 = Polar(K, E, n_max=9)
    b09 = PolarRateMatching(K, E, b08.N)
    b12 = Scrambling(c_init=123)
    b13 = Modulation(2)

    e = b09.match(b08.encode(b07.interleave(c)))
    tx_syms = b13.map(b12.scramble(e))
    nvar = 10 ** (-5.0 / 10.0)
    noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
    d_llr = b09.recover(b12.descramble(b13.demap(tx_syms + noise, nvar)))
    c_hat = b07.deinterleave(b08.decode(d_llr, L=8)[0])
    a_bar_hat, crc_ok = b01.check(c_hat)
    assert crc_ok and np.array_equal(b11.deinterleave(a_bar_hat), mib)
