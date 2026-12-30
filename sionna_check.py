"""sionna_check.py -- Read the sweep hex files back and compare them with Sionna.

Checks TB CRC, code block CRC24B, LDPC and rate matching (rv 0). Every reference
bit comes from Sionna. Run sweep_vectors.py first; needs `pip install sionna-no-rt`.
Sionna limits the lowest code rate, so the last LDPC bits of some cases cannot be
compared. The share that was compared is printed.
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

from HexVectors import HexVectors
from RateMatching import RateMatching


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", default=os.path.join(ROOT, "sweep_out"))
    args = ap.parse_args()
    try:
        import torch
        from sionna.phy.fec.crc import CRCEncoder
        from sionna.phy.fec.ldpc import LDPC5GEncoder
    except ImportError as exc:
        print(f"Sionna not installed ({exc}). Install with: pip install sionna-no-rt")
        return 1

    def run(block, bits):
        x = torch.tensor(np.asarray(bits, dtype=np.float32)[None])
        return block(x).numpy()[0].astype(np.uint8)

    crc = {p: CRCEncoder(p, device="cpu") for p in ("CRC16", "CRC24A", "CRC24B")}
    hv = HexVectors(8, "msb")
    dirs = sorted(glob.glob(os.path.join(args.sweep_dir, "case_*")))
    if not dirs:
        print(f"No sweep cases in {args.sweep_dir}; run sweep_vectors.py first")
        return 1

    files = dict.fromkeys(("TB CRC", "CB CRC", "LDPC", "Rate match"), 0)
    wrong = dict(files)
    ldpc_cmp = ldpc_all = 0

    def compare(stage, got, ref, where):
        files[stage] += 1
        if not np.array_equal(got, ref):
            wrong[stage] += 1
            print(f"MISMATCH {stage}: {where}")

    for d in dirs:
        with open(os.path.join(d, "manifest.json")) as f:
            mf = json.load(f)
        A, i = mf["params"]["A"], mf["seg_info"]
        bg, C, K, Kp, Zc = i["bg"], i["C"], i["K"], i["Kp"], i["Zc"]
        tb = hv.load(os.path.join(d, "B00_TB_tx.hex"), n_bits=A)
        b = hv.load(os.path.join(d, "B01_CRC_tx.hex"), n_bits=i["B"])
        compare("TB CRC", b, run(crc["CRC16" if A <= 3824 else "CRC24A"], tb), d)
        for r in range(C):
            cb = hv.load(os.path.join(d, f"B02_Segmentation_tx_cb{r}.hex"), n_bits=K)[:Kp]
            if C > 1:
                q = Kp - 24
                compare("CB CRC", cb, run(crc["CRC24B"], b[r * q:(r + 1) * q]), f"{d} cb{r}")
            N = (66 if bg == 1 else 50) * Zc
            x = hv.load(os.path.join(d, f"B03_LDPC_tx_cb{r}.hex"), n_bits=N)
            y = np.r_[x[:Kp - 2 * Zc], x[K - 2 * Zc:]]          # without filler bits
            E = min(y.size, (3 if bg == 1 else 5) * Kp)         # Sionna's lowest rate
            compare("LDPC", y[:E], run(LDPC5GEncoder(Kp, E, bg=f"bg{bg}", device="cpu"), cb), f"{d} cb{r}")
            ldpc_cmp += E
            ldpc_all += y.size
            E2 = Kp * 3 // 2
            compare("Rate match", RateMatching(bg, Zc, Kp, K).match(x, E2, rv=0),
                    run(LDPC5GEncoder(Kp, E2, bg=f"bg{bg}", device="cpu"), cb), f"{d} cb{r}")

    print(f"Sweep cases: {len(dirs)}")
    for s in files:
        print(f"{s:<11} compared {files[s]:>4}   mismatches {wrong[s]}")
    print(f"LDPC bits compared: {ldpc_cmp}/{ldpc_all} ({100 * ldpc_cmp / ldpc_all:.2f}%)")
    return int(any(wrong.values()))


if __name__ == "__main__":
    sys.exit(main())
