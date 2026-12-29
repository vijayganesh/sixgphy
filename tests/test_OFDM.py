"""Tests for OFDM.py, FixedPoint.py, and full B01-to-AFE end-to-end loopback."""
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
from MIMOConfig import MIMOConfig
from ReferenceSignals import ReferenceSignals
from OFDM import OFDM
from FixedPoint import FixedPoint


def test_ofdm_round_trip():
    ofdm = OFDM(n_sc=24, n_fft=64, cp_len=6)
    rng = np.random.default_rng(1)
    grid = rng.standard_normal((2, 24, 14)) + 1j * rng.standard_normal((2, 24, 14))
    iq = ofdm.modulate(grid)
    assert iq.shape == (2, 14 * 70)
    assert np.allclose(ofdm.demodulate(iq), grid)


def test_full_b01_to_afe_and_int8_llr_loopback():
    """Full VLSI chain: B01..B06 -> B12 -> B13 -> MIMO -> B18 -> OFDM (AFE) -> RX int8 LLR -> B01."""
    A, Qm, n_layers, n_ports, n_sc, n_sym = 512, 4, 2, 2, 24, 14
    rng = np.random.default_rng(888)
    tb = rng.integers(0, 2, A, dtype=np.uint8)

    mimo = MIMOConfig.from_layers(n_layers=n_layers, n_ports=n_ports)
    re_map = mimo.re_mapper(n_sc=n_sc, n_sym=n_sym, dmrs_syms=(2,))
    G = n_layers * re_map.n_data_re * Qm

    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, A / G)
    cbs, info = b02.segment(b01.attach(tb))
    b03 = LDPC.from_seg(info)
    b04 = RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, n_layers)
    b05 = BitInterleaver(Qm)
    b06 = Concatenation(e_list)
    b12 = Scrambling.for_pdsch(0x4601, 15)
    b13 = Modulation(Qm)
    b17 = ReferenceSignals(15, 0)
    ofdm = OFDM(n_sc=n_sc, n_fft=64, cp_len=6)
    fxp = FixedPoint(bits=8, frac_bits=3)

    # TX to AFE
    g = b06.concat(b05.interleave_cbs(b04.match_cbs(b03.encode(cbs), e_list, rv=0)))
    syms = b13.map(b12.scramble(g))
    ports = mimo.precoder().precode(mimo.layer_mapper().map(syms))
    grid = re_map.map(ports, dmrs=b17.dmrs(re_map.n_dmrs_re))
    tx_iq = ofdm.modulate(grid)

    # AWGN at AFE (15 dB)
    nvar = 10 ** (-15.0 / 10.0)
    noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_iq.shape) + 1j * rng.standard_normal(tx_iq.shape))
    rx_grid = ofdm.demodulate(tx_iq + noise)

    # RX with 8-bit fixed-point LLR quantization
    rx_ports, _ = re_map.demap(rx_grid)
    rx_syms = mimo.layer_mapper().demap(mimo.precoder().equalize(rx_ports, method="zf"))
    rx_llr_int8 = fxp.quantize(b13.demap(rx_syms, noise_var=nvar))
    rx_d_llr = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(rx_llr_int8))), rv=0)
    dec_cbs, _ = b03.decode_cbs(rx_d_llr, max_iter=25)
    b_hat, _ = b02.desegment(dec_cbs, info)
    tb_hat, ok = b01.check(b_hat)
    assert ok and np.array_equal(tb_hat, tb)
