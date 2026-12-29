"""Tests for Segmentation.py. Run: python -m pytest -q test_Segmentation.py"""
import numpy as np
import pytest
from CRC import CRC
from Segmentation import Segmentation


def test_lifting_table():
    zs = dict(Segmentation.LIFTING)
    assert len(zs) == 51 and min(zs) == 2 and max(zs) == 384
    assert zs[208] == 6 and zs[384] == 1 and zs[176] == 5


def test_base_graph_selection():
    s = Segmentation.select_base_graph
    assert s(292, 0.9) == 2 and s(293, 0.9) == 1
    assert s(3824, 0.67) == 2 and s(3824, 0.68) == 1 and s(3825, 0.5) == 1
    assert s(100000, 0.25) == 2 and s(100000, 0.26) == 1


@pytest.mark.parametrize("A,bg,C,Kp,Zc,K,F", [
    (8424, 1, 1, 8448, 384, 8448, 0),
    (8456, 1, 2, 4264, 208, 4576, 312),
    (3824, 2, 1, 3840, 384, 3840, 0),
    (3840, 2, 2, 1956, 208, 2080, 124),
    (24, 2, 1, 40, 7, 70, 30),
])
def test_known_answers(A, bg, C, Kp, Zc, K, F):
    i = Segmentation(bg).params(A + CRC.for_tb(A).L)
    assert (i.C, i.Kp, i.Zc, i.K, i.F) == (C, Kp, Zc, K, F)


def test_boundaries():
    s2 = Segmentation(2)
    assert s2.params(192).Kb == 6 and s2.params(193).Kb == 8
    assert s2.params(560).Kb == 8 and s2.params(561).Kb == 9
    assert s2.params(640).Kb == 9 and s2.params(641).Kb == 10
    i = Segmentation(1).params(1277992 + 24)
    assert i.C == 152 and i.Kp == 8432 and i.F == 16
    with pytest.raises(ValueError):
        Segmentation(1).params(8449)


def test_filler_and_cb_crc():
    a = np.random.default_rng(5).integers(0, 2, 8456, dtype=np.uint8)
    b = CRC.for_tb(a.size).attach(a)
    seg = Segmentation(1); cbs, i = seg.segment(b); n = i.Kp - i.L
    for r, cb in enumerate(cbs):
        assert cb.size == i.K and not cb[i.Kp:].any()
        assert np.array_equal(cb[:n], b[r * n:(r + 1) * n])
        assert seg.cb_crc.check(cb[:i.Kp])[1]


@pytest.mark.parametrize("A,bg", [(24, 2), (3824, 2), (8456, 1), (100392, 1), (20496, 2)])
def test_round_trip_and_error_flags(A, bg):
    a = np.random.default_rng(A).integers(0, 2, A, dtype=np.uint8)
    b = CRC.for_tb(A).attach(a)
    seg = Segmentation(bg); cbs, i = seg.segment(b)
    rx, oks = seg.desegment(cbs, i)
    assert np.array_equal(rx, b) and all(oks)
    if i.C > 1:
        cbs[1][3] ^= 1
        assert seg.desegment(cbs, i)[1] == [True, False] + [True] * (i.C - 2)
