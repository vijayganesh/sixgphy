"""Tests for REMapping.py (block B18) and Step 7 MIMO slot-grid chain."""
import numpy as np
import pytest
from LayerMapping import LayerMapping
from TransformPrecoding import TransformPrecoding
from Precoding import Precoding
from ReferenceSignals import ReferenceSignals
from REMapping import REMapping


def test_step7_mimo_slot_grid_end_to_end():
    """Step 7 milestone: B14 -> B15 -> B16 -> B17 -> B18 -> reverse RX."""
    n_layers, n_ports, n_sc, n_sym = 2, 2, 24, 14
    rng = np.random.default_rng(777)

    b14 = LayerMapping(n_layers=n_layers, n_cw=1)
    b16 = Precoding.identity(n_layers)
    b17 = ReferenceSignals(n_id=15, n_scid=0)
    b18 = REMapping(n_ports=n_ports, n_sc=n_sc, n_sym=n_sym, dmrs_syms=(2, 11))

    # Data symbols filling all data REs across 2 layers
    n_cw_syms = n_layers * b18.n_data_re
    cw_syms = (rng.standard_normal(n_cw_syms) + 1j * rng.standard_normal(n_cw_syms)) / np.sqrt(2.0)

    layers = b14.map(cw_syms)
    ports = b16.precode(layers)
    dmrs = b17.dmrs(b18.n_dmrs_re, slot=0, sym=2)
    grid = b18.map(ports, dmrs=dmrs)
    assert grid.shape == (n_ports, n_sc, n_sym)

    # RX demap -> equalize -> layer demap
    rx_ports, rx_dmrs = b18.demap(grid)
    assert np.allclose(rx_dmrs[0], dmrs)
    rx_layers = b16.equalize(rx_ports, method="zf")
    rx_cw_syms = b14.demap(rx_layers)
    assert np.allclose(rx_cw_syms, cw_syms)


def test_validation_errors():
    with pytest.raises(ValueError):
        REMapping(0, 24, 14)
    with pytest.raises(ValueError):
        REMapping(1, 24, 14, dmrs_syms=(14,))
