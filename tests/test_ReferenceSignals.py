"""Tests for ReferenceSignals.py (block B17)."""
import numpy as np
import pytest
from ReferenceSignals import ReferenceSignals


def test_dmrs_unit_power_and_slot_dependence():
    rs = ReferenceSignals(n_id=42, n_scid=1)
    r0 = rs.dmrs(length=144, slot=0, sym=2)
    r1 = rs.dmrs(length=144, slot=1, sym=2)
    assert r0.shape == (144,) and r0.dtype == np.complex128
    assert np.allclose(np.abs(r0), 1.0)
    assert not np.allclose(r0, r1)


def test_validation_errors():
    with pytest.raises(ValueError):
        ReferenceSignals(n_id=70000)
    with pytest.raises(ValueError):
        ReferenceSignals(n_scid=2)
    with pytest.raises(ValueError):
        ReferenceSignals().dmrs(0)
