"""Tests for HARQ.py (block B19), LDPC.decode(), and Step 5 PDSCH BLER/IR loopback."""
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
from HARQ import HARQ


def test_harq_combine_and_reset():
    harq = HARQ(N=100, C=2)
    a = np.ones(100, dtype=np.float64) * 2.0
    a[90:] = np.inf
    b = np.ones(100, dtype=np.float64) * 3.0
    b[90:] = np.inf

    out1 = harq.combine(a, cb_idx=0)
    assert np.allclose(out1[:90], 2.0) and np.all(np.isposinf(out1[90:]))
    out2 = harq.combine(b, cb_idx=0)
    assert np.allclose(out2[:90], 5.0) and np.all(np.isposinf(out2[90:]))

    harq.reset()
    assert not harq.buffer.any()


def test_harq_validation_errors():
    with pytest.raises(ValueError):
        HARQ(0, 1)
    h = HARQ(50, 2)
    with pytest.raises(ValueError):
        h.combine(np.zeros(49), cb_idx=0)
    with pytest.raises(ValueError):
        h.combine(np.zeros(50), cb_idx=2)
    with pytest.raises(ValueError):
        h.combine_cbs([np.zeros(50)])


@pytest.mark.parametrize("bg,Zc", [(1, 16), (2, 16)])
def test_ldpc_decode_noiseless_and_noisy(bg, Zc):
    ldpc = LDPC(bg, Zc)
    rng = np.random.default_rng(bg * 10 + Zc)
    u = rng.integers(0, 2, ldpc.K, dtype=np.uint8)
    d = ldpc.encode(u)

    # Noiseless punctured input (length N)
    llr = (1.0 - 2.0 * d.astype(np.float64)) * 6.0
    u_hat, ok = ldpc.decode(llr, max_iter=20)
    assert ok and np.array_equal(u_hat, u)

    # Noisy full input (length N_full)
    cw_full = ldpc.encode_full(u)
    llr_full = (1.0 - 2.0 * cw_full.astype(np.float64)) * 4.0 + rng.normal(0.0, 0.8, ldpc.N_full)
    u_hat2, ok2 = ldpc.decode(llr_full, max_iter=25)
    assert ok2 and np.array_equal(u_hat2, u)


def test_step5_pdsch_full_end_to_end_and_harq_ir():
    """Step 5 milestone: full PDSCH TX -> AWGN -> RX with HARQ-IR (RV=0 + RV=2)."""
    A, G, Qm, Nl = 512, 1024, 2, 1  # QPSK, R=0.5, BG2
    rng = np.random.default_rng(314)
    tb = rng.integers(0, 2, A, dtype=np.uint8)

    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, A / G)
    cbs, info = b02.segment(b01.attach(tb))
    b03 = LDPC.from_seg(info)
    b04 = RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
    b05 = BitInterleaver(Qm)
    b06 = Concatenation(e_list)
    b12 = Scrambling.for_pdsch(n_rnti=0x4601, n_id=7)
    b13 = Modulation(Qm)
    b19 = HARQ.from_rm(b04, C=info.C)

    d_cbs = b03.encode(cbs)

    def tx_rx_once(rv: int, snr_db: float):
        g = b06.concat(b05.interleave_cbs(b04.match_cbs(d_cbs, e_list, rv=rv)))
        tx_syms = b13.map(b12.scramble(g))
        nvar = 10 ** (-snr_db / 10.0)
        noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
        rx_llr = b13.demap(tx_syms + noise, noise_var=nvar, method="maxlog")
        rx_d_llr = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(rx_llr))), rv=rv)
        comb_llr = b19.combine_cbs(rx_d_llr)
        dec_cbs, _ = b03.decode_cbs(comb_llr, max_iter=25)
        b_hat, _ = b02.desegment(dec_cbs, info)
        tb_hat, tb_ok = b01.check(b_hat)
        return tb_hat, tb_ok

    # 1. Clean SNR (6 dB) succeeds on RV=0 alone
    tb_hat, ok = tx_rx_once(rv=0, snr_db=6.0)
    assert ok and np.array_equal(tb_hat, tb)

    # 2. HARQ-IR combining: RV=0 + RV=2 at moderate SNR (2 dB)
    b19.reset()
    tx_rx_once(rv=0, snr_db=2.0)
    tb_hat_ir, ok_ir = tx_rx_once(rv=2, snr_db=2.0)
    assert ok_ir and np.array_equal(tb_hat_ir, tb)


def test_step5_awgn_bler_monotonic():
    """Verify BLER decreases monotonically from low SNR (-2 dB) to high SNR (5 dB)."""
    A, G, Qm, Nl = 256, 512, 2, 1
    rng = np.random.default_rng(77)

    def measure_bler(snr_db: float, trials: int = 8) -> float:
        errs = 0
        nvar = 10 ** (-snr_db / 10.0)
        for _ in range(trials):
            tb = rng.integers(0, 2, A, dtype=np.uint8)
            b01 = CRC.for_tb(A)
            b02 = Segmentation.from_tb(A, A / G)
            cbs, info = b02.segment(b01.attach(tb))
            b03 = LDPC.from_seg(info)
            b04 = RateMatching.from_seg(info)
            e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
            b05 = BitInterleaver(Qm)
            b06 = Concatenation(e_list)
            b12 = Scrambling.for_pdsch(1, 0)
            b13 = Modulation(Qm)

            g = b06.concat(b05.interleave_cbs(b04.match_cbs(b03.encode(cbs), e_list, rv=0)))
            tx_syms = b13.map(b12.scramble(g))
            noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
            rx_d_llr = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(b13.demap(tx_syms + noise, nvar)))), rv=0)
            dec_cbs, _ = b03.decode_cbs(rx_d_llr, max_iter=20)
            b_hat, _ = b02.desegment(dec_cbs, info)
            _, ok = b01.check(b_hat)
            if not ok:
                errs += 1
        return errs / trials

    bler_low = measure_bler(-2.0)
    bler_high = measure_bler(5.0)
    assert bler_low > bler_high and bler_high == 0.0
