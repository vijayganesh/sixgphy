"""Tests for Concatenation.py (block B06) and Step 3 PDSCH TX/RX chain."""
import numpy as np
import pytest
from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Concatenation import Concatenation


def test_concat_and_deconcat_unequal_cb_lengths():
    e_list = [120, 128, 128]
    cat = Concatenation(e_list)
    assert cat.C == 3 and cat.G == 376
    rng = np.random.default_rng(19)
    cbs = [rng.integers(0, 2, e, dtype=np.uint8) for e in e_list]
    g = cat.concat(cbs)
    assert g.shape == (376,) and g.dtype == np.uint8

    # Convert to arbitrary soft LLRs (with trailing padding when G_avail > sum(E_r))
    g_llr = np.concatenate([(1.0 - 2.0 * g) * np.arange(1, 377, dtype=np.float64),
                            np.array([99.0, -99.0])])
    parts = cat.deconcat(g_llr)
    assert [p.size for p in parts] == e_list
    for cb, part in zip(cbs, parts):
        assert part.dtype == np.float64
        assert np.array_equal((part < 0).astype(np.uint8), cb)


def test_concat_validation_errors():
    with pytest.raises(ValueError):
        Concatenation([])
    with pytest.raises(ValueError):
        Concatenation([100, 0])
    cat = Concatenation([32, 32])
    with pytest.raises(ValueError):
        cat.concat([np.zeros(32, dtype=np.uint8)])
    with pytest.raises(ValueError):
        cat.concat([np.zeros(32, dtype=np.uint8), np.zeros(30, dtype=np.uint8)])
    with pytest.raises(ValueError):
        cat.deconcat(np.zeros(60, dtype=np.float64))


@pytest.mark.parametrize("A,R_init,G,Qm,Nl,rv", [
    (24, 0.2, 160, 2, 1, 0),          # small BG2, C=1, QPSK
    (3824, 0.48, 8000, 4, 1, 0),      # max CRC16 TB, BG2, C=1, 16QAM
    (8456, 0.56, 15000, 6, 2, 0),     # multi-CB (C=2), BG1, 64QAM, 2 layers, unequal E_r
    (20496, 0.57, 36000, 8, 4, 0),    # multi-CB (C=3), BG1, 256QAM, 4 layers
    (8456, 0.56, 40000, 4, 1, 2),     # HARQ RV=2 retransmission (BG1 locked at initial TX, full wrap-around)
])
def test_step3_full_pdsch_bit_chain_tx_and_rx_soft_recovery(A, R_init, G, Qm, Nl, rv):
    """Step 3 milestone: B01 -> B02 -> B03 -> B04 -> B05 -> B06 TX chain + RX soft LLR recovery."""
    rng = np.random.default_rng(A + G + rv)
    tb = rng.integers(0, 2, A, dtype=np.uint8)

    # Instantiate each block independently
    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, R_init)
    b = b01.attach(tb)
    cbs, info = b02.segment(b)

    b03 = LDPC.from_seg(info)
    b04 = RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
    b05 = BitInterleaver(Qm)
    b06 = Concatenation(e_list)

    # TX forward chain
    d_cbs = b03.encode(cbs)
    e_cbs = b04.match_cbs(d_cbs, e_list, rv=rv)
    f_cbs = b05.interleave_cbs(e_cbs)
    g = b06.concat(f_cbs)

    assert g.shape == (sum(e_list),) and g.dtype == np.uint8 and g.size <= G

    # RX reverse soft chain (ideal noiseless LLRs: +10 for bit 0, -10 for bit 1)
    g_llr = (1.0 - 2.0 * g.astype(np.float64)) * 10.0
    rx_f_llr = b06.deconcat(g_llr)
    rx_e_llr = b05.deinterleave_cbs(rx_f_llr)
    rx_d_llr = b04.recover_cbs(rx_e_llr, rv=rv)

    # Verify every transmitted bit position in recovered LDPC buffer matches encoder output d_cbs
    for cb_orig, d_orig, d_llr, E in zip(cbs, d_cbs, rx_d_llr, e_list):
        visited = np.unique(b04.selection_indices(E, rv=rv))
        hard_visited = (d_llr[visited] < 0).astype(np.uint8)
        assert np.array_equal(hard_visited, d_orig[visited])
        # Filler positions carry +inf LLR
        if info.F > 0:
            assert np.all(np.isposinf(d_llr[b04.filler_start:b04.filler_end]))
        # For RV=0 (or wrap-around E >= N), systematic bits c_{2*Zc..K'-1} are unpunctured -> verify B02+B01 RX
        sys_end = info.Kp - 2 * info.Zc
        if np.all(d_llr[:sys_end] != 0.0):
            # Reconstruct CB using original first 2*Zc punctured bits (which B03 decoder will recover in Step 5)
            cb_rx = np.concatenate([cb_orig[:2 * info.Zc], (d_llr[:info.K - 2 * info.Zc] < 0).astype(np.uint8)])
            assert np.array_equal(cb_rx, cb_orig)
