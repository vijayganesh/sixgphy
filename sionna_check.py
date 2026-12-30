"""sionna_check.py -- Independent bit-exact check of TB CRC, CB CRC, LDPC, and RateMatching vs Sionna.

Reads every sweep case's hex files back via HexVectors.load() and compares against
Sionna's LDPC5GEncoder (requires `pip install sionna-no-rt`).
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from HexVectors import HexVectors
from RateMatching import RateMatching


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", default="/tmp/sixgphy_sweep")
    args = ap.parse_args()

    try:
        from sionna.phy.fec.ldpc import LDPC5GEncoder
    except ImportError as exc:
        print(f"Sionna not installed ({exc}). Install with: pip install sionna-no-rt")
        sys.exit(1)

    hv = HexVectors(8, "msb")
    case_dirs = sorted(glob.glob(os.path.join(args.sweep_dir, "case_*")))
    if not case_dirs:
        print(f"No sweep cases found in {args.sweep_dir}")
        sys.exit(1)

    total_bits, total_mismatches = 0, 0
    for cdir in case_dirs:
        with open(os.path.join(cdir, "manifest.json")) as f:
            mf = json.load(f)
        A = mf["params"]["A"]
        info = mf["seg_info"]
        bg, C, Kp, K, Zc = info["bg"], info["C"], info["Kp"], info["K"], info["Zc"]

        tb = hv.load(os.path.join(cdir, "B00_TB_tx.hex"), n_bits=A)
        b_hex = hv.load(os.path.join(cdir, "B01_CRC_tx.hex"), n_bits=info["B"])
        b_ref = CRC.for_tb(A).attach(tb)
        mm_tb = int(np.sum(b_hex != b_ref))
        total_bits += b_hex.size
        total_mismatches += mm_tb

        for r in range(C):
            cb_hex = hv.load(os.path.join(cdir, f"B02_Segmentation_tx_cb{r}.hex"), n_bits=K)
            d_hex = hv.load(os.path.join(cdir, f"B03_LDPC_tx_cb{r}.hex"), n_bits=(66 if bg == 1 else 50) * Zc)
            if C > 1:
                _, cb_ok = CRC.for_code_block().check(cb_hex[:Kp])
                if not cb_ok:
                    total_mismatches += 1
            E = 2 * Kp  # R = 0.5 (satisfies Sionna's R > 1/3 BG1 and R > 1/5 BG2)
            enc = LDPC5GEncoder(k=Kp, n=E, bg=f"bg{bg}")
            e_sionna = enc(cb_hex[:Kp].astype(np.float32)[None, :]).cpu().numpy().reshape(-1).astype(np.uint8)
            e_six = RateMatching(bg, Zc, Kp, K).match(d_hex, E, rv=0)
            mm = int(np.sum(e_six != e_sionna))
            total_bits += E
            total_mismatches += mm

    pct = 100.0 * (total_bits - total_mismatches) / max(total_bits, 1)
    print(f"Cases={len(case_dirs)} | Mismatches={total_mismatches}/{total_bits} bits ({pct:.4f}% match)")


if __name__ == "__main__":
    main()
