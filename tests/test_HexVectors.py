"""Tests for HexVectors.py and extended PipelineRunner.export_vectors."""
import json
import os
import numpy as np
import pytest
from HexVectors import HexVectors
from PipelineRunner import PipelineRunner


@pytest.mark.parametrize("width", [1, 7, 8, 32, 64, 65, 128, 208, 384])
@pytest.mark.parametrize("order", ["msb", "lsb"])
def test_pack_unpack_and_file_content_all_widths(width, order, tmp_path):
    rng = np.random.default_rng(width * 10 + (0 if order == "msb" else 1))
    n_bits = width * 2 + 3
    bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
    hv = HexVectors(word_width=width, bit_order=order)
    words = hv.pack(bits)
    expected_words = (n_bits + width - 1) // width
    assert len(words) == expected_words
    assert np.array_equal(hv.unpack(words, n_bits=n_bits), bits)

    p = str(tmp_path / f"w{width}_{order}.hex")
    info = hv.save(p, bits)
    assert info["n_bits"] == n_bits and info["n_words"] == expected_words
    with open(p) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    assert len(lines) == expected_words
    assert all(len(ln) == (width + 3) // 4 for ln in lines)
    assert int(lines[0], 16) == words[0]
    assert np.array_equal(hv.load(p, n_bits=n_bits), bits)


def test_pack_unpack_msb_and_lsb():
    bits = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=np.uint8)  # 10 bits -> 2 bytes
    hv_msb = HexVectors(word_width=8, bit_order="msb")
    w_msb = hv_msb.pack(bits)
    # Word 0: 10110010 = 0xB2; Word 1: 11000000 = 0xC0
    assert w_msb == [0xB2, 0xC0]
    assert np.array_equal(hv_msb.unpack(w_msb, n_bits=10), bits)

    hv_lsb = HexVectors(word_width=8, bit_order="lsb")
    w_lsb = hv_lsb.pack(bits)
    # Word 0: b0=1..b7=0 -> 0b01001101 = 0x4D; Word 1: b8=1,b9=1 -> 0x03
    assert w_lsb == [0x4D, 0x03]
    assert np.array_equal(hv_lsb.unpack(w_lsb, n_bits=10), bits)


def test_file_round_trip_and_first_mismatch(tmp_path):
    hv = HexVectors(word_width=8, bit_order="msb")
    bits = np.random.default_rng(7).integers(0, 2, 37, dtype=np.uint8)
    pa = str(tmp_path / "a.hex")
    pb = str(tmp_path / "b.hex")
    info = hv.save(pa, bits)
    assert info["n_bits"] == 37 and info["n_words"] == 5
    assert np.array_equal(hv.load(pa, n_bits=37), bits)

    bits_b = bits.copy()
    bits_b[19] ^= 1
    hv.save(pb, bits_b)
    assert hv.first_mismatch(pa, pb, n_bits=37) == {
        "bit_idx": 19, "word_idx": 2, "bit_in_word": 3,
        "a": int(bits[19]), "b": int(bits_b[19]),
    }


def test_filler_masks_and_multi_cb_export(tmp_path):
    runner = PipelineRunner()
    # A=8456, G=15000+ -> C=2 code blocks with F=312 filler bits
    res = runner.run_pdsch(A=8456, Qm=4, n_layers=2, n_ports=2, n_sc=144, n_sym=14, n_fft=256, snr_db=20.0, seed=9)
    assert res["tb_crc_ok"] is True
    manifest_path = runner.export_vectors(str(tmp_path), write_csv=False)
    with open(manifest_path) as f:
        manifest = json.load(f)

    stages = {m["stage"]: m for m in manifest}
    assert "B00_TB" in stages
    assert os.path.exists(tmp_path / "B00_TB_tx.hex")
    assert os.path.exists(tmp_path / "B03_LDPC_tx_cb0.hex")
    assert os.path.exists(tmp_path / "B03_LDPC_tx_cb1.hex")
    assert os.path.exists(tmp_path / "B02_Segmentation_tx_cb0_null.hex")
    assert os.path.exists(tmp_path / "B03_LDPC_tx_cb0_null.hex")
    assert not os.path.exists(tmp_path / "OFDM_tx.csv")


def test_signed_iq_saturation_recorded(tmp_path):
    hv = HexVectors()
    # Test signed two's complement
    p_s = str(tmp_path / "signed.hex")
    hv.save_signed(p_s, np.array([-1, 0, 127, -128], dtype=np.int8), width=8)
    with open(p_s) as f:
        assert [l.strip() for l in f] == ["ff", "00", "7f", "80"]

    # Test IQ saturation count
    iq = np.array([0.5 + 0.5j, 10.0 - 10.0j], dtype=np.complex128)
    iq_info = PipelineRunner._pack_iq_hex(str(tmp_path / "iq.hex"), iq, iq_bits=16, iq_frac=12)
    assert iq_info["saturated_samples"] == 1
