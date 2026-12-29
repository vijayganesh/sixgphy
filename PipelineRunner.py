"""PipelineRunner -- VLSI/RTL test-vector & intermediate stage-tap harness for sixgphy.

Captures intermediate TX and RX outputs at every individual block (B01-B20, OFDM, AFE)
or any sub-chain, and exports hardware-ready CSV, RTL hex ($readmemh), and JSON
metadata manifests for bit-true RTL/FPGA/ASIC verification.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import csv
import json
import os
import numpy as np

from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Concatenation import Concatenation
from Scrambling import Scrambling
from Modulation import Modulation
from MIMOConfig import MIMOConfig
from ReferenceSignals import ReferenceSignals
from OFDM import OFDM
from FixedPoint import FixedPoint
from AnalogFrontEnd import AnalogFrontEnd


@dataclass
class StageTap:
    name: str
    tx: np.ndarray | list[np.ndarray] | None = None
    rx: np.ndarray | list[np.ndarray] | None = None
    meta: dict | None = None


class PipelineRunner:
    def __init__(self):
        self.taps: list[StageTap] = []

    def tap(self, name: str, tx=None, rx=None, **meta) -> StageTap:
        """Record intermediate TX/RX arrays and metadata for a stage or sub-chain."""
        entry = StageTap(name=name, tx=tx, rx=rx, meta=meta or {})
        self.taps.append(entry)
        return entry

    def get(self, name: str) -> StageTap:
        for t in self.taps:
            if t.name == name:
                return t
        raise KeyError(f"stage tap '{name}' not found")

    def run_pdsch(
        self,
        A: int = 512,
        Qm: int = 4,
        n_layers: int = 2,
        n_ports: int = 2,
        n_sc: int = 24,
        n_sym: int = 14,
        snr_db: float = 18.0,
        rv: int = 0,
        n_fft: int = 64,
        cp_len: int = 6,
        llr_bits: int = 8,
        llr_frac: int = 3,
        seed: int = 42,
    ) -> dict:
        """Run full B01..AFE..B01 PDSCH chain, tapping every stage's TX and RX outputs."""
        self.taps.clear()
        rng = np.random.default_rng(seed)

        mimo = MIMOConfig.from_layers(n_layers=n_layers, n_ports=n_ports)
        re_map = mimo.re_mapper(n_sc=n_sc, n_sym=n_sym, dmrs_syms=(2,))
        G = n_layers * re_map.n_data_re * Qm

        b01 = CRC.for_tb(A)
        b02 = Segmentation.from_tb(A, A / G)
        tb = rng.integers(0, 2, A, dtype=np.uint8)
        b = b01.attach(tb)
        cbs, info = b02.segment(b)

        b03 = LDPC.from_seg(info)
        b04 = RateMatching.from_seg(info)
        e_list = RateMatching.cb_output_lengths(G, info.C, Qm, n_layers)
        b05 = BitInterleaver(Qm)
        b06 = Concatenation(e_list)
        b12 = Scrambling.for_pdsch(0x4601, 15)
        b13 = Modulation(Qm)
        b17 = ReferenceSignals(15, 0)
        ofdm = OFDM(n_sc=n_sc, n_fft=n_fft, cp_len=cp_len)
        fxp = FixedPoint(bits=llr_bits, frac_bits=llr_frac)
        afe = AnalogFrontEnd(snr_db=snr_db)

        # --- TX Chain ---
        d_cbs = b03.encode(cbs)
        e_cbs = b04.match_cbs(d_cbs, e_list, rv=rv)
        f_cbs = b05.interleave_cbs(e_cbs)
        g = b06.concat(f_cbs)
        g_scr = b12.scramble(g)
        syms = b13.map(g_scr)
        layers = mimo.layer_mapper().map(syms)
        ports = mimo.precoder().precode(layers)
        dmrs = b17.dmrs(re_map.n_dmrs_re)
        grid = re_map.map(ports, dmrs=dmrs)
        tx_iq = ofdm.modulate(grid)

        # --- AFE ---
        rx_iq = afe.compensate_cfo(afe.pass_through(tx_iq, rng=rng))

        # --- RX Chain ---
        rx_grid = ofdm.demodulate(rx_iq)
        rx_ports, rx_dmrs = re_map.demap(rx_grid)
        rx_layers = mimo.precoder().equalize(rx_ports, method="zf")
        rx_syms = mimo.layer_mapper().demap(rx_layers)
        nvar = 10.0 ** (-snr_db / 10.0)
        rx_llr_float = b13.demap(rx_syms, noise_var=nvar)
        rx_llr_q = fxp.quantize_int(rx_llr_float)
        rx_llr = fxp.dequantize(rx_llr_q)
        rx_g_llr = b12.descramble(rx_llr)
        rx_f_llr = b06.deconcat(rx_g_llr)
        rx_e_llr = b05.deinterleave_cbs(rx_f_llr)
        rx_d_llr = b04.recover_cbs(rx_e_llr, rv=rv)
        dec_cbs, cb_syn_ok = b03.decode_cbs(rx_d_llr, max_iter=25)
        b_hat, cb_crc_ok = b02.desegment(dec_cbs, info)
        tb_hat, tb_crc_ok = b01.check(b_hat)

        # --- Record all intermediate taps ---
        self.tap("B01_CRC", tx=b, rx=tb_hat, tb_crc_ok=tb_crc_ok, poly=b01.poly)
        self.tap("B02_Segmentation", tx=cbs, rx=b_hat, seg_info=asdict(info), cb_crc_ok=cb_crc_ok)
        self.tap("B03_LDPC", tx=d_cbs, rx=dec_cbs, cb_syn_ok=cb_syn_ok)
        self.tap("B04_RateMatching", tx=e_cbs, rx=rx_d_llr, e_list=e_list, rv=rv)
        self.tap("B05_BitInterleaver", tx=f_cbs, rx=rx_e_llr, Qm=Qm)
        self.tap("B06_Concatenation", tx=g, rx=rx_f_llr, G=G)
        self.tap("B12_Scrambling", tx=g_scr, rx=rx_g_llr)
        self.tap("B13_Modulation", tx=syms, rx=rx_llr_q, Qm=Qm, llr_bits=llr_bits, llr_frac=llr_frac)
        self.tap("B14_LayerMapping", tx=layers, rx=rx_syms, n_layers=n_layers)
        self.tap("B16_Precoding", tx=ports, rx=rx_layers, n_ports=n_ports)
        self.tap("B18_REMapping", tx=grid, rx=rx_ports, n_sc=n_sc, n_sym=n_sym)
        self.tap("OFDM", tx=tx_iq, rx=rx_grid, n_fft=n_fft, cp_len=cp_len)
        self.tap("AFE", tx=tx_iq, rx=rx_iq, snr_db=snr_db)

        return {"tb_crc_ok": tb_crc_ok, "cb_crc_ok": cb_crc_ok, "cb_syn_ok": cb_syn_ok}

    def export_vectors(self, out_dir: str) -> str:
        """Export all tapped stage arrays to CSV + RTL hex ($readmemh) + manifest.json."""
        os.makedirs(out_dir, exist_ok=True)
        manifest = []
        for tap in self.taps:
            entry = {"stage": tap.name, "meta": tap.meta, "files": {}}
            for direction, val in (("tx", tap.tx), ("rx", tap.rx)):
                if val is None:
                    continue
                arr = val[0] if isinstance(val, list) else val
                arr = np.asarray(arr)
                if np.iscomplexobj(arr):
                    fname = f"{tap.name}_{direction}.csv"
                    flat = arr.reshape(-1)
                    with open(os.path.join(out_dir, fname), "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["idx", "real", "imag"])
                        for i, v in enumerate(flat):
                            w.writerow([i, f"{v.real:.8g}", f"{v.imag:.8g}"])
                    entry["files"][direction] = fname
                elif arr.dtype == np.uint8:
                    fname = f"{tap.name}_{direction}.hex"
                    flat = arr.reshape(-1)
                    pad = (-flat.size) % 8
                    bits = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)]) if pad else flat
                    bytes_arr = np.packbits(bits)
                    with open(os.path.join(out_dir, fname), "w") as f:
                        for b in bytes_arr:
                            f.write(f"{b:02x}\n")
                    entry["files"][direction] = fname
                else:
                    fname = f"{tap.name}_{direction}.csv"
                    flat = arr.reshape(-1)
                    with open(os.path.join(out_dir, fname), "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["idx", "value"])
                        for i, v in enumerate(flat):
                            w.writerow([i, str(v)])
                    entry["files"][direction] = fname
            manifest.append(entry)

        manifest_path = os.path.join(out_dir, "manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest_path
