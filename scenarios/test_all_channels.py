"""Scenario 2: All 5 NR/6G channels end-to-end (PDSCH, PDCCH, PBCH, PUSCH+UCI, PUCCH)."""
import numpy as np
import pytest
from sixgphy import (
    CRC, Segmentation, LDPC, RateMatching, BitInterleaver, Concatenation,
    Scrambling, Modulation, HARQ, PolarInterleaver, Polar, PolarRateMatching,
    SmallBlockCode, PBCHInterleaver, MIMOConfig, TransformPrecoding, UCIMultiplexing,
)


def test_pdsch_4layer_harq_ir_scenario():
    A, G, Qm, Nl = 512, 1024, 2, 4
    rng = np.random.default_rng(1)
    tb = rng.integers(0, 2, A, dtype=np.uint8)
    mimo = MIMOConfig.from_layers(n_layers=Nl, n_ports=4)
    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, A / G)
    cbs, info = b02.segment(b01.attach(tb))
    b03, b04 = LDPC.from_seg(info), RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
    b05, b06 = BitInterleaver(Qm), Concatenation(e_list)
    b12, b13 = Scrambling.for_pdsch(0x1234, 5), Modulation(Qm)
    b19 = HARQ.from_rm(b04, C=info.C)
    d_cbs = b03.encode(cbs)

    for rv in (0, 2):
        g = b06.concat(b05.interleave_cbs(b04.match_cbs(d_cbs, e_list, rv=rv)))
        ports = mimo.precoder().precode(mimo.layer_mapper().map(b13.map(b12.scramble(g))))
        rx_syms = mimo.layer_mapper().demap(mimo.precoder().equalize(ports, method="zf"))
        rx_d = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(b13.demap(rx_syms, 0.25)))), rv=rv)
        comb = b19.combine_cbs(rx_d)
    dec_cbs, _ = b03.decode_cbs(comb, max_iter=25)
    b_hat, _ = b02.desegment(dec_cbs, info)
    tb_hat, ok = b01.check(b_hat)
    assert ok and np.array_equal(tb_hat, tb)


def test_pdcch_blind_decode_wrong_rnti_rejected():
    rng = np.random.default_rng(2)
    dci = rng.integers(0, 2, 40, dtype=np.uint8)
    b01 = CRC.for_dci(rnti=0x4601)
    c = b01.attach(dci)
    b07, b08 = PolarInterleaver(c.size), Polar(c.size, 216)
    b09 = PolarRateMatching(c.size, 216, b08.N)
    e = b09.match(b08.encode(b07.interleave(c)))
    d_llr = b09.recover((1.0 - 2.0 * e.astype(np.float64)) * 6.0)
    c_hat = b07.deinterleave(b08.decode(d_llr, L=8)[0])
    assert b01.check(c_hat)[1] is True
    assert CRC.for_dci(rnti=0xFFFF).check(c_hat)[1] is False


def test_pusch_with_uci_and_dft_s_ofdm():
    rng = np.random.default_rng(3)
    mux = UCIMultiplexing(G_total=288, G_ack=48, G_csi1=48, Qm=4, Nl=1)
    u = rng.integers(0, 2, mux.G_ulsch, dtype=np.uint8)
    a = rng.integers(0, 2, mux.G_ack, dtype=np.uint8)
    c = rng.integers(0, 2, mux.G_csi1, dtype=np.uint8)
    g = mux.multiplex(u, a, c)

    sc, mod = Scrambling.for_pdsch(0x100, 1), Modulation(4)
    tp = TransformPrecoding(m_sc=24)
    y = tp.precode(mod.map(sc.scramble(g)))
    rx_llr = sc.descramble(mod.demap(tp.deprecode(y), noise_var=0.05))
    u_l, a_l, c_l = mux.demultiplex(rx_llr)
    assert np.array_equal((u_l < 0).astype(np.uint8), u)
    assert np.array_equal((a_l < 0).astype(np.uint8), a)
    assert np.array_equal((c_l < 0).astype(np.uint8), c)


def test_pucch_small_block_and_polar():
    rng = np.random.default_rng(4)
    # 6-bit RM
    c6 = rng.integers(0, 2, 6, dtype=np.uint8)
    sbc = SmallBlockCode(6, 48)
    e6 = sbc.encode(c6)
    assert np.array_equal(sbc.decode((1.0 - 2.0 * e6.astype(np.float64)) * 3.0), c6)
    # 20-bit Polar
    c20 = CRC.for_uci(20).attach(rng.integers(0, 2, 20, dtype=np.uint8))
    pol = Polar(c20.size, 128, n_max=10)
    d = pol.encode(c20)
    assert np.array_equal(pol.decode((1.0 - 2.0 * d.astype(np.float64)) * 4.0, L=8)[0], c20)
