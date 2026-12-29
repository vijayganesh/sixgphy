"""Tests for AnalogFrontEnd.py and full real-time B01-to-AFE scenario."""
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
from AnalogFrontEnd import AnalogFrontEnd


def test_afe_impairments_and_cfo_compensation():
    rng = np.random.default_rng(1)
    afe = AnalogFrontEnd(sample_rate=30.72e6, snr_db=None, cfo_hz=1500.0,
                         pa_sat=None, adc_bits=10)
    tx = (rng.standard_normal((2, 512)) + 1j * rng.standard_normal((2, 512))) * 0.5
    rx = afe.pass_through(tx, rng=rng)
    assert rx.shape == tx.shape
    rx_comp = afe.compensate_cfo(rx)
    assert np.allclose(rx_comp, tx, atol=0.01)


def test_full_realtime_b01_to_afe_scenario():
    """End-to-end real-time scenario: B01..B18 -> OFDM -> AFE (PA+IQ+CFO+ADC+AWGN) -> RX -> B01."""
    A, Qm, n_layers, n_ports, n_sc, n_sym = 512, 4, 2, 2, 24, 14
    rng = np.random.default_rng(999)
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
    afe = AnalogFrontEnd(sample_rate=30.72e6, snr_db=18.0, cfo_hz=500.0,
                         phase_noise_std=0.002, pa_sat=3.5, iq_gain_imb=0.01,
                         iq_phase_imb_rad=0.01, adc_bits=10)

    # TX
    g = b06.concat(b05.interleave_cbs(b04.match_cbs(b03.encode(cbs), e_list, rv=0)))
    syms = b13.map(b12.scramble(g))
    ports = mimo.precoder().precode(mimo.layer_mapper().map(syms))
    grid = re_map.map(ports, dmrs=b17.dmrs(re_map.n_dmrs_re))
    tx_iq = ofdm.modulate(grid)

    # Real-time AFE channel
    rx_iq = afe.compensate_cfo(afe.pass_through(tx_iq, rng=rng))

    # RX
    rx_grid = ofdm.demodulate(rx_iq)
    rx_ports, _ = re_map.demap(rx_grid)
    rx_syms = mimo.layer_mapper().demap(mimo.precoder().equalize(rx_ports, method="zf"))
    nvar = 10 ** (-18.0 / 10.0)
    rx_llr_int8 = fxp.quantize(b13.demap(rx_syms, noise_var=nvar))
    rx_d_llr = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(rx_llr_int8))), rv=0)
    dec_cbs, _ = b03.decode_cbs(rx_d_llr, max_iter=25)
    b_hat, _ = b02.desegment(dec_cbs, info)
    tb_hat, ok = b01.check(b_hat)
    assert ok and np.array_equal(tb_hat, tb)
