"""Tests for MIMOConfig.py."""
import numpy as np
import pytest
from MIMOConfig import MIMOConfig


@pytest.mark.parametrize("n_layers,n_ports,expected_cw", [(1, 1, 1), (2, 4, 1), (4, 8, 1), (6, 8, 2)])
def test_mimo_config_builders(n_layers, n_ports, expected_cw):
    cfg = MIMOConfig.from_layers(n_layers=n_layers, n_ports=n_ports, tpmi=1)
    assert cfg.n_cw == expected_cw and cfg.W.shape == (n_ports, n_layers)
    # Orthonormal columns: W^H @ W == I
    assert np.allclose(cfg.W.conj().T @ cfg.W, np.eye(n_layers))

    lm = cfg.layer_mapper()
    pc = cfg.precoder()
    re = cfg.re_mapper(n_sc=24, n_sym=14)
    assert lm.n_layers == n_layers and pc.n_ports == n_ports and re.n_ports == n_ports


def test_validation_errors():
    with pytest.raises(ValueError):
        MIMOConfig.from_layers(0)
    with pytest.raises(ValueError):
        MIMOConfig.from_layers(4, n_ports=2)
