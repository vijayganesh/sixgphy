"""Tests for Modulation.py (block B13) and Step 4 AWGN loopback."""
import numpy as np
import pytest
from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Concatenation import Concatenation
from Scrambling import Scrambling
from Modulation import Modulation


@pytest.mark.parametrize("Qm", [1, 2, 4, 6, 8])
def test_unit_average_power_and_noiseless_demap(Qm):
    mod = Modulation(Qm)
    rng = np.random.default_rng(Qm * 101)
    bits = rng.integers(0, 2, Qm * 2000, dtype=np.uint8)
    syms = mod.map(bits)
    assert syms.dtype == np.complex128 and syms.shape == (2000,)
    assert np.isclose(np.mean(np.abs(syms) ** 2), 1.0, atol=0.08)

    for method in ("maxlog", "exact"):
        if Qm == 1 and method == "exact":
            continue
        llr = mod.demap(syms, noise_var=0.005, method=method)
        assert llr.dtype == np.float64 and llr.shape == bits.shape
        assert np.array_equal((llr < 0).astype(np.uint8), bits)


def test_known_qpsk_and_16qam_points():
    qpsk = Modulation(2)
    pts = qpsk.map(np.array([0, 0, 0, 1, 1, 0, 1, 1], dtype=np.uint8))
    expected = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2.0)
    assert np.allclose(pts, expected)

    qam16 = Modulation(4)
    # 0000 -> (+1 + 1j)/sqrt(10), 0011 -> (+3 + 3j)/sqrt(10)
    pts16 = qam16.map(np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.uint8))
    assert np.allclose(pts16, np.array([(1 + 1j) / np.sqrt(10.0), (3 + 3j) / np.sqrt(10.0)]))


@pytest.mark.parametrize("Qm", [2, 4, 6, 8])
def test_step4_awgn_loopback_full_chain(Qm):
    """Step 4 milestone: B01..B06 + B12 + B13 -> high-SNR AWGN -> soft demap -> descramble -> recover."""
    A, G, Nl, rv = 1024, 2400, 1, 0
    rng = np.random.default_rng(700 + Qm)
    tb = rng.integers(0, 2, A, dtype=np.uint8)

    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, A / G)
    cbs, info = b02.segment(b01.attach(tb))
    b03 = LDPC.from_seg(info)
    b04 = RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
    b05 = BitInterleaver(Qm)
    b06 = Concatenation(e_list)
    b12 = Scrambling.for_pdsch(n_rnti=0x1234, n_id=15)
    b13 = Modulation(Qm)

    # TX
    g = b06.concat(b05.interleave_cbs(b04.match_cbs(b03.encode(cbs), e_list, rv)))
    tx_syms = b13.map(b12.scramble(g))

    # AWGN channel (SNR = 32 dB -> zero uncoded bit errors up to 256QAM)
    noise_var = 10 ** (-32.0 / 10.0)
    noise = np.sqrt(noise_var / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
    rx_syms = tx_syms + noise

    # RX soft chain
    rx_llr = b13.demap(rx_syms, noise_var=noise_var, method="maxlog")
    rx_g_llr = b12.descramble(rx_llr)
    rx_d_llr = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(rx_g_llr)), rv=rv)

    # Verify recovered hard decisions match transmitted g
    assert np.array_equal((rx_g_llr < 0).astype(np.uint8), g)
    assert rx_d_llr[0].shape == (b03.N,)


def test_validation_errors():
    with pytest.raises(ValueError):
        Modulation(3)
    m = Modulation(4)
    with pytest.raises(ValueError):
        m.map(np.zeros(6, dtype=np.uint8))
    with pytest.raises(ValueError):
        m.demap(np.ones(2, dtype=np.complex128), noise_var=0.0)
    with pytest.raises(ValueError):
        m.demap(np.ones(2, dtype=np.complex128), method="bad")
