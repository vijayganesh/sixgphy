"""Tests for PipelineRunner.py (VLSI stage taps & RTL test-vector export)."""
import json
import os
from PipelineRunner import PipelineRunner


def test_pipeline_runner_taps_and_export(tmp_path):
    runner = PipelineRunner()
    res = runner.run_pdsch(A=512, Qm=4, n_layers=2, n_ports=2, snr_db=18.0, seed=42)
    assert res["tb_crc_ok"] is True
    assert all(res["cb_crc_ok"]) and all(res["cb_syn_ok"])

    # Verify intermediate taps are accessible by stage name
    assert runner.get("B01_CRC").meta["tb_crc_ok"] is True
    assert runner.get("B03_LDPC").tx[0].ndim == 1
    assert runner.get("B13_Modulation").rx.dtype.name == "int8"
    assert runner.get("OFDM").tx.shape == runner.get("AFE").rx.shape

    # Export RTL hex + CSV + manifest.json
    manifest_path = runner.export_vectors(str(tmp_path))
    assert os.path.exists(manifest_path)
    with open(manifest_path) as f:
        manifest = json.load(f)
    assert len(manifest) == len(runner.taps)
    assert os.path.exists(os.path.join(tmp_path, "B01_CRC_tx.hex"))
    assert os.path.exists(os.path.join(tmp_path, "OFDM_tx.csv"))
