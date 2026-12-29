"""Tests for UCIMultiplexing.py (block B20) and Step 8 PUSCH+UCI chain."""
import numpy as np
import pytest
from UCIMultiplexing import UCIMultiplexing
from Scrambling import Scrambling
from Modulation import Modulation


def test_uci_multiplex_and_demultiplex_round_trip():
    rng = np.random.default_rng(20)
    mux = UCIMultiplexing(G_total=480, G_ack=48, G_csi1=72, Qm=4, Nl=1)
    assert mux.G_ulsch == 360

    u = rng.integers(0, 2, mux.G_ulsch, dtype=np.uint8)
    a = rng.integers(0, 2, mux.G_ack, dtype=np.uint8)
    c = rng.integers(0, 2, mux.G_csi1, dtype=np.uint8)

    g = mux.multiplex(u, g_ack=a, g_csi1=c)
    assert g.shape == (480,) and g.dtype == np.uint8

    # Scrambling + 16QAM + AWGN (20 dB) + demap + descramble + demux
    sc = Scrambling.for_pdsch(n_rnti=0x200, n_id=3)
    mod = Modulation(4)
    tx_syms = mod.map(sc.scramble(g))
    nvar = 10 ** (-20.0 / 10.0)
    noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
    rx_llr = sc.descramble(mod.demap(tx_syms + noise, nvar))

    u_llr, a_llr, c_llr = mux.demultiplex(rx_llr)
    assert np.array_equal((u_llr < 0).astype(np.uint8), u)
    assert np.array_equal((a_llr < 0).astype(np.uint8), a)
    assert np.array_equal((c_llr < 0).astype(np.uint8), c)


def test_validation_errors():
    with pytest.raises(ValueError):
        UCIMultiplexing(G_total=100, G_ack=10, Qm=4, Nl=1)  # 10 not multiple of 4
    mux = UCIMultiplexing(G_total=100, G_ack=20, Qm=4, Nl=1)
    with pytest.raises(ValueError):
        mux.multiplex(np.zeros(80, dtype=np.uint8))  # missing g_ack
    with pytest.raises(ValueError):
        mux.demultiplex(np.zeros(96, dtype=np.float64))
