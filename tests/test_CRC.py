"""Tests for CRC.py. Run: python -m pytest -q test_CRC.py"""
import numpy as np
from CRC import CRC

bits = lambda d: np.unpackbits(np.frombuffer(d, np.uint8))
to_int = lambda b: int("".join(map(str, b)), 2)


def test_known_answers():
    assert to_int(CRC("24A").parity(bits(b"123456789"))) == 0xCDE703
    assert to_int(CRC("24B").parity(bits(b"123456789"))) == 0x23EF52
    assert to_int(CRC("16").parity(bits(b"123456789"))) == 0x31C3


def test_round_trip_and_errors():
    rng = np.random.default_rng(2)
    for p in CRC.POLYS:
        c = CRC(p); a = rng.integers(0, 2, 500, dtype=np.uint8); b = c.attach(a)
        pl, ok = c.check(b); assert ok and np.array_equal(pl, a)
        for pos in rng.choice(b.size, 30, replace=False):
            e = b.copy(); e[pos] ^= 1; assert not c.check(e)[1]


def test_dci_and_configurators():
    a = np.random.default_rng(3).integers(0, 2, 40, dtype=np.uint8)
    tx = CRC.for_dci(0x4601).attach(a)
    assert CRC.for_dci(0x4601).check(tx)[1] and not CRC.for_dci(0xFFFF).check(tx)[1]
    assert CRC.for_tb(3824).poly == "16" and CRC.for_tb(3825).poly == "24A"
    assert CRC.for_uci(11) is None and CRC.for_uci(19).poly == "6" and CRC.for_uci(20).poly == "11"
