"""Scenario 1: Boundary & corner cases (min/max TBS, filler, repetition, unequal E_r)."""
import numpy as np
import pytest
from sixgphy import CRC, Segmentation, LDPC, RateMatching, BitInterleaver, Concatenation


@pytest.mark.parametrize("A,R,G,Qm,Nl", [
    (24, 0.20, 160, 2, 1),          # min BG2, C=1
    (3824, 0.48, 8000, 4, 1),       # max CRC16 TB, BG2, C=1
    (8424, 0.70, 12000, 4, 1),      # max single-CB BG1 (C=1, F=0)
    (8456, 0.56, 15000, 6, 2),      # multi-CB BG1 (C=2), unequal E_r
    (100392, 0.75, 134400, 8, 4),   # large multi-CB BG1 (C=12), 256QAM, 4 layers
])
def test_boundary_tbs_and_unequal_cb_lengths(A, R, G, Qm, Nl):
    rng = np.random.default_rng(A)
    tb = rng.integers(0, 2, A, dtype=np.uint8)
    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, R)
    cbs, info = b02.segment(b01.attach(tb))

    b03 = LDPC.from_seg(info)
    b04 = RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
    b05 = BitInterleaver(Qm)
    b06 = Concatenation(e_list)

    d_cbs = b03.encode(cbs)
    g = b06.concat(b05.interleave_cbs(b04.match_cbs(d_cbs, e_list, rv=0)))
    assert g.size == sum(e_list) and g.size <= G

    # Noiseless LLR recovery
    g_llr = (1.0 - 2.0 * g.astype(np.float64)) * 10.0
    rx_d_llr = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(g_llr)), rv=0)
    dec_cbs, oks = b03.decode_cbs(rx_d_llr, max_iter=20)
    assert all(oks)
    b_hat, cb_oks = b02.desegment(dec_cbs, info)
    assert all(cb_oks)
    tb_hat, tb_ok = b01.check(b_hat)
    assert tb_ok and np.array_equal(tb_hat, tb)


def test_heavy_repetition_and_high_rate_puncturing():
    rng = np.random.default_rng(55)
    ldpc = LDPC(bg=2, Zc=16)  # K=160, N=800
    u = rng.integers(0, 2, ldpc.K, dtype=np.uint8)
    d = ldpc.encode(u)
    rm = RateMatching(bg=2, Zc=16, Kp=160, K=160)

    # Heavy repetition (E > 2*N)
    e_rep = rm.match(d, E=2000, rv=2)
    d_llr = rm.recover((1.0 - 2.0 * e_rep.astype(np.float64)) * 4.0, rv=2)
    u_hat, ok = ldpc.decode(d_llr, max_iter=20)
    assert ok and np.array_equal(u_hat, u)

    # High-rate puncturing (R ~ 0.85)
    e_punc = rm.match(d, E=190, rv=0)
    d_llr_p = rm.recover((1.0 - 2.0 * e_punc.astype(np.float64)) * 8.0, rv=0)
    u_hat_p, ok_p = ldpc.decode(d_llr_p, max_iter=25)
    assert ok_p and np.array_equal(u_hat_p, u)
