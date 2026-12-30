"""Scenario 3: VLSI fixed-point (int8 vs float64), LDPC max_iter, and RF/AFE stress."""
import numpy as np
from sixgphy import (
    CRC, Segmentation, LDPC, RateMatching, BitInterleaver, Concatenation,
    Scrambling, Modulation, MIMOConfig, ReferenceSignals, OFDM, FixedPoint, AnalogFrontEnd,
)


def test_vlsi_int8_vs_float64_and_afe_impairments():
    A, Qm, n_layers, n_ports, n_sc, n_sym = 512, 4, 2, 2, 24, 14
    rng = np.random.default_rng(2026)
    tb = rng.integers(0, 2, A, dtype=np.uint8)

    mimo = MIMOConfig.from_layers(n_layers=n_layers, n_ports=n_ports)
    re_map = mimo.re_mapper(n_sc=n_sc, n_sym=n_sym, dmrs_syms=(2,))
    G = n_layers * re_map.n_data_re * Qm

    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, A / G)
    cbs, info = b02.segment(b01.attach(tb))
    b03, b04 = LDPC.from_seg(info), RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, n_layers)
    b05, b06 = BitInterleaver(Qm), Concatenation(e_list)
    b12, b13 = Scrambling.for_pdsch(0x4601, 15), Modulation(Qm)
    b17 = ReferenceSignals(15, 0)
    ofdm = OFDM(n_sc=n_sc, n_fft=64, cp_len=6)
    afe = AnalogFrontEnd(sample_rate=30.72e6, snr_db=18.0, cfo_hz=500.0,
                         phase_noise_std=0.002, pa_sat=3.5, iq_gain_imb=0.01,
                         iq_phase_imb_rad=0.01, adc_bits=10)

    g = b06.concat(b05.interleave_cbs(b04.match_cbs(b03.encode(cbs), e_list, rv=0)))
    grid = re_map.map(mimo.precoder().precode(mimo.layer_mapper().map(b13.map(b12.scramble(g)))),
                      dmrs=b17.dmrs(re_map.n_dmrs_re))
    rx_iq = afe.compensate_cfo(afe.pass_through(ofdm.modulate(grid), rng=rng))
    rx_ports, _ = re_map.demap(ofdm.demodulate(rx_iq))
    rx_syms = mimo.layer_mapper().demap(mimo.precoder().equalize(rx_ports, method="zf"))
    llr_f = b13.demap(rx_syms, noise_var=10.0 ** (-18.0 / 10.0))

    # Both float64 and int8 Q(5.3) must decode cleanly at max_iter=15
    for llr_in in (llr_f, FixedPoint(bits=8, frac_bits=3).quantize(llr_f)):
        rx_d = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(llr_in))), rv=0)
        dec_cbs, _ = b03.decode_cbs(rx_d, max_iter=15)
        b_hat, _ = b02.desegment(dec_cbs, info)
        tb_hat, ok = b01.check(b_hat)
        assert ok and np.array_equal(tb_hat, tb)
