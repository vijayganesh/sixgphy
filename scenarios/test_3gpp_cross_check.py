"""Scenario 4: Bit-exact cross-check against py5gphy (skipped if py5gphy not present)."""
import os
import sys
import numpy as np
import pytest
from sixgphy import CRC, Segmentation, LDPC, RateMatching, BitInterleaver

PY5G_ROOT = "/tmp/python_5gtoolbox"
pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 10) or not os.path.isdir(os.path.join(PY5G_ROOT, "py5gphy")),
    reason="requires Python >= 3.10 and py5gphy at /tmp/python_5gtoolbox",
)


@pytest.mark.parametrize("A,G,Qm,rv", [(1024, 2400, 4, 0), (4000, 8000, 6, 2)])
def test_bit_exact_vs_py5gphy(A, G, Qm, rv, monkeypatch):
    if PY5G_ROOT not in sys.path:
        sys.path.insert(0, PY5G_ROOT)
    monkeypatch.chdir(PY5G_ROOT)

    from py5gphy.crc import crc as py5g_crc
    from py5gphy.ldpc import nr_ldpc_encode as py5g_ldpc_enc
    from py5gphy.ldpc import nr_ldpc_ratematch as py5g_rm

    rng = np.random.default_rng(A + rv)
    tb = rng.integers(0, 2, A, dtype=np.uint8)
    b_six = CRC.for_tb(A).attach(tb)
    poly_str = "16" if A <= 3824 else "24A"
    assert np.array_equal(b_six, py5g_crc.nr_crc_encode(tb, poly_str))

    cbs, info = Segmentation.from_tb(A, A / G).segment(b_six)
    d_six = LDPC.from_seg(info).encode(cbs[0])
    cb_py5g = cbs[0].copy()
    cb_py5g[info.Kp:] = 255
    d_py5g = py5g_ldpc_enc.encode_ldpc(cb_py5g, info.bg)
    non_fill = np.r_[0:info.Kp - 2 * info.Zc, info.K - 2 * info.Zc:d_six.size]
    assert np.array_equal(d_six[non_fill], d_py5g[non_fill])

    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, 1)
    f_six = BitInterleaver(Qm).interleave(RateMatching.from_seg(info).match(d_six, e_list[0], rv=rv))
    f_py5g = py5g_rm.ratematch_ldpc(d_py5g, len(d_py5g), e_list[0], rv, Qm)
    assert np.array_equal(f_six, f_py5g)
