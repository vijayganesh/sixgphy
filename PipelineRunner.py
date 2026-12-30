"""PipelineRunner -- VLSI/RTL test-vector & intermediate stage-tap harness for sixgphy.

Captures intermediate TX and RX outputs at every individual block (B00 TB input through
B01-B18, OFDM, AFE) and exports hardware-ready RTL hex ($readmemh), optional CSV,
filler masks (<stage>_null.hex), signed two's-complement LLRs, packed {I,Q} hex with
saturation counts, and a full chain-ordered manifest.json.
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
from HexVectors import HexVectors

_STAGE_SPEC = {
    "B00_TB": ("B00", "Input"),
    "B01_CRC": ("B01", "TS 38.212 5.1"),
    "B02_Segmentation": ("B02", "TS 38.212 5.2.2"),
    "B03_LDPC": ("B03", "TS 38.212 5.3.2"),
    "B04_RateMatching": ("B04", "TS 38.212 5.4.2.1"),
    "B05_BitInterleaver": ("B05", "TS 38.212 5.4.2.2"),
    "B06_Concatenation": ("B06", "TS 38.212 5.5"),
    "B12_Scrambling": ("B12", "TS 38.211 7.3.1.1"),
    "B13_Modulation": ("B13", "TS 38.211 5.1"),
    "B14_LayerMapping": ("B14", "TS 38.211 7.3.1.3"),
    "B16_Precoding": ("B16", "TS 38.211 7.3.1.4"),
    "B18_REMapping": ("B18", "TS 38.211 7.3.1.5"),
    "OFDM": ("OFDM", "TS 38.211 5.3.1"),
    "AFE": ("AFE", "RF/AFE"),
}


@dataclass
class StageTap:
    name: str
    tx: np.ndarray | list[np.ndarray] | None = None
    rx: np.ndarray | list[np.ndarray] | None = None
    meta: dict | None = None


class PipelineRunner:
    def __init__(self):
        self.taps: list[StageTap] = []
        self.run_params: dict = {}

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
        """Run full B00..B01..AFE..B01 PDSCH chain, tapping every stage's TX and RX outputs."""
        self.taps.clear()
        self.run_params = {
            "A": A, "Qm": Qm, "n_layers": n_layers, "n_ports": n_ports,
            "n_sc": n_sc, "n_sym": n_sym, "snr_db": snr_db, "rv": rv,
            "n_fft": n_fft, "cp_len": cp_len, "llr_bits": llr_bits,
            "llr_frac": llr_frac, "seed": seed,
        }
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
        rx_ports, _ = re_map.demap(rx_grid)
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

        # --- Filler masks for B02 (K'..K-1) and B03 (K'-2Zc..K-2Zc-1) ---
        seg_null = np.zeros(info.K, dtype=np.uint8)
        ldpc_null = np.zeros(b03.N, dtype=np.uint8)
        if info.F > 0:
            seg_null[info.Kp:info.K] = 1
            ldpc_null[info.Kp - 2 * info.Zc:info.K - 2 * info.Zc] = 1

        # --- Record all intermediate taps in chain order ---
        self.tap("B00_TB", tx=tb, rx=tb_hat, A=A)
        self.tap("B01_CRC", tx=b, rx=tb_hat, tb_crc_ok=tb_crc_ok, poly=b01.poly)
        self.tap("B02_Segmentation", tx=cbs, rx=b_hat, seg_info=asdict(info),
                 cb_crc_ok=cb_crc_ok, filler_mask=seg_null)
        self.tap("B03_LDPC", tx=d_cbs, rx=dec_cbs, cb_syn_ok=cb_syn_ok, filler_mask=ldpc_null)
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

    @staticmethod
    def _pack_iq_hex(path: str, arr: np.ndarray, iq_bits: int, iq_frac: int) -> dict:
        """Quantize complex128 array to two's complement {I, Q} packed hex, recording saturation."""
        flat = arr.reshape(-1)
        scale = float(1 << iq_frac)
        q_max = (1 << (iq_bits - 1)) - 1
        q_min = -(1 << (iq_bits - 1))
        mask = (1 << iq_bits) - 1

        re_raw = np.round(flat.real * scale)
        im_raw = np.round(flat.imag * scale)
        sat_count = int(np.sum((re_raw > q_max) | (re_raw < q_min) | (im_raw > q_max) | (im_raw < q_min)))
        re_q = np.clip(re_raw, q_min, q_max).astype(np.int64)
        im_q = np.clip(im_raw, q_min, q_max).astype(np.int64)

        total_w = 2 * iq_bits
        digits = (total_w + 3) // 4
        fmt = f"{{:0{digits}x}}\n"
        with open(path, "w") as f:
            for r, i in zip(re_q, im_q):
                packed = ((int(r) & mask) << iq_bits) | (int(i) & mask)
                f.write(fmt.format(packed))

        return {
            "n_bits": int(flat.size * total_w),
            "n_words": int(flat.size),
            "width": total_w,
            "number_format": f"packed_iq_Q{iq_bits - iq_frac}.{iq_frac}",
            "saturated_samples": sat_count,
        }

    def export_vectors(
        self,
        out_dir: str,
        word_width: int = 8,
        bit_order: str = "msb",
        iq_bits: int = 16,
        iq_frac: int = 12,
        write_csv: bool = True,
    ) -> str:
        """Export all tapped stage arrays (all CBs) to RTL hex, optional CSV, and manifest.json."""
        os.makedirs(out_dir, exist_ok=True)
        hv = HexVectors(word_width=word_width, bit_order=bit_order)
        llr_bits = self.run_params.get("llr_bits", 8)
        llr_frac = self.run_params.get("llr_frac", 3)
        fxp_llr = FixedPoint(bits=llr_bits, frac_bits=llr_frac)
        manifest = []

        for tap in self.taps:
            block_id, spec_clause = _STAGE_SPEC.get(tap.name, (tap.name, ""))
            meta = dict(tap.meta or {})
            filler_mask = meta.pop("filler_mask", None)
            stage_entries = []

            for direction, val in (("tx", tap.tx), ("rx", tap.rx)):
                if val is None:
                    continue
                items = list(enumerate(val)) if isinstance(val, list) else [(None, val)]
                for cb_idx, raw in items:
                    arr = np.asarray(raw)
                    suffix = f"_cb{cb_idx}" if cb_idx is not None else ""
                    base = f"{tap.name}_{direction}{suffix}"

                    if np.iscomplexobj(arr):
                        hex_name = f"{base}.hex"
                        iq_info = self._pack_iq_hex(os.path.join(out_dir, hex_name), arr, iq_bits, iq_frac)
                        files = {"hex": hex_name}
                        if write_csv:
                            csv_name = f"{base}.csv"
                            with open(os.path.join(out_dir, csv_name), "w", newline="") as f:
                                w = csv.writer(f)
                                w.writerow(["idx", "real", "imag"])
                                for i, v in enumerate(arr.reshape(-1)):
                                    w.writerow([i, f"{v.real:.8g}", f"{v.imag:.8g}"])
                            files["csv"] = csv_name
                        stage_entries.append({
                            "direction": direction, "cb_index": cb_idx,
                            "width": iq_info["width"], "bit_order": bit_order,
                            "number_format": iq_info["number_format"],
                            "n_bits": iq_info["n_bits"], "n_words": iq_info["n_words"],
                            "saturated_samples": iq_info["saturated_samples"],
                            "files": files,
                        })
                    elif arr.dtype == np.uint8:
                        hex_name = f"{base}.hex"
                        fm = filler_mask if (direction == "tx" and filler_mask is not None and filler_mask.size == arr.size) else None
                        info = hv.save(os.path.join(out_dir, hex_name), arr, filler_mask=fm)
                        files = {"hex": hex_name}
                        if info["null_path"] is not None:
                            files["null_hex"] = os.path.basename(info["null_path"])
                        stage_entries.append({
                            "direction": direction, "cb_index": cb_idx,
                            "width": word_width, "bit_order": bit_order,
                            "number_format": "uint1_bits",
                            "n_bits": info["n_bits"], "n_words": info["n_words"],
                            "files": files,
                        })
                    else:
                        q_vals = arr if np.issubdtype(arr.dtype, np.integer) else fxp_llr.quantize_int(arr)
                        hex_name = f"{base}.hex"
                        s_info = hv.save_signed(os.path.join(out_dir, hex_name), q_vals, width=llr_bits)
                        files = {"hex": hex_name}
                        if write_csv:
                            csv_name = f"{base}.csv"
                            with open(os.path.join(out_dir, csv_name), "w", newline="") as f:
                                w = csv.writer(f)
                                w.writerow(["idx", "value"])
                                for i, v in enumerate(arr.reshape(-1)):
                                    w.writerow([i, str(v)])
                            files["csv"] = csv_name
                        stage_entries.append({
                            "direction": direction, "cb_index": cb_idx,
                            "width": llr_bits, "bit_order": bit_order,
                            "number_format": f"signed_Q{llr_bits - llr_frac}.{llr_frac}",
                            "n_bits": int(s_info["n_words"] * llr_bits),
                            "n_words": s_info["n_words"],
                            "files": files,
                        })

            manifest.append({
                "stage": tap.name,
                "block_id": block_id,
                "spec_clause": spec_clause,
                "entries": stage_entries,
                "params": self.run_params,
                "meta": meta,
            })

        manifest_path = os.path.join(out_dir, "manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest_path
