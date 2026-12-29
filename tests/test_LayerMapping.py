"""Tests for LayerMapping.py (block B14)."""
import numpy as np
import pytest
from LayerMapping import LayerMapping


@pytest.mark.parametrize("n_layers", [1, 2, 3, 4])
def test_single_cw_layer_map_demap(n_layers):
    lm = LayerMapping(n_layers=n_layers, n_cw=1)
    d = np.arange(n_layers * 10, dtype=np.complex128)
    layers = lm.map(d)
    assert layers.shape == (n_layers, 10)
    assert np.array_equal(lm.demap(layers), d)


@pytest.mark.parametrize("n_layers", [5, 6, 7, 8])
def test_two_cw_layer_map_demap(n_layers):
    lm = LayerMapping(n_layers=n_layers, n_cw=2)
    l0 = n_layers // 2
    l1 = n_layers - l0
    d0 = np.arange(l0 * 12, dtype=np.complex128)
    d1 = np.arange(l1 * 12, dtype=np.complex128) + 100.0
    layers = lm.map([d0, d1])
    assert layers.shape == (n_layers, 12)
    rec0, rec1 = lm.demap(layers)
    assert np.array_equal(rec0, d0) and np.array_equal(rec1, d1)


def test_validation_errors():
    with pytest.raises(ValueError):
        LayerMapping(5, n_cw=1)
    with pytest.raises(ValueError):
        LayerMapping(4, n_cw=2)
    with pytest.raises(ValueError):
        LayerMapping(2, n_cw=1).map(np.zeros(5, dtype=np.complex128))
