"""sweep_vectors.py -- Generate RTL hex vector sweep across BG1/BG2, all reachable Zc, fillers, and CB counts."""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from HexVectors import HexVectors


def build_sweep_cases() -> list[dict]:
    """Select byte-aligned A values covering BG1/BG2, all reachable Zc, F==0/F>0, and C=1,2,3+."""
    cases = []
    seen = set()

    # 1. Cover every reachable Zc in both BG1 and BG2 with byte-aligned A
    for bg in (1, 2):
        kb_max = 22 if bg == 1 else 10
        for zc, _ in Segmentation.LIFTING:
            # Try C=1 without filler (F=0) if (kb_max*zc - crc_len) % 8 == 0
            for target_f in (0, 8):
                kp = kb_max * zc - target_f
                if kp < 24:
                    continue
                crc_len = 24 if (kp - 24) > 3824 else 16
                a = kp - crc_len
                if a >= 16 and a % 8 == 0:
                    R = 0.75 if bg == 1 else 0.30
                    if Segmentation.select_base_graph(a, R) == bg:
                        info = Segmentation(bg).params(a + CRC.for_tb(a).L)
                        if info.Zc == zc:
                            key = (bg, zc, info.C, info.F > 0)
                            if key not in seen:
                                seen.add(key)
                                cases.append({"A": a, "R": R, "bg": bg, "C": info.C, "Zc": info.Zc, "F": info.F})

    # 2. Ensure C=2 and C>=3 cases for both BG1 and BG2
    extra = [
        (8456, 0.75),    # BG1, C=2
        (17016, 0.75),   # BG1, C=3
        (3840, 0.50),    # BG2, C=2
        (7680, 0.50),    # BG2, C=3
    ]
    for a, R in extra:
        bg = Segmentation.select_base_graph(a, R)
        info = Segmentation(bg).params(a + CRC.for_tb(a).L)
        cases.append({"A": a, "R": R, "bg": bg, "C": info.C, "Zc": info.Zc, "F": info.F})

    return cases


def run_sweep(out_dir: str, seed: int = 100) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    hv = HexVectors(word_width=8, bit_order="msb")
    rng = np.random.default_rng(seed)
    cases = build_sweep_cases()

    bgs_hit, zcs_hit, cb_counts, filler_states = set(), set(), set(), set()
    for idx, c in enumerate(cases):
        A, R = c["A"], c["R"]
        tb = rng.integers(0, 2, A, dtype=np.uint8)
        crc = CRC.for_tb(A)
        b = crc.attach(tb)
        seg = Segmentation(c["bg"])
        cbs, info = seg.segment(b)
        ldpc = LDPC.from_seg(info)
        d_cbs = ldpc.encode(cbs)

        case_dir = os.path.join(out_dir, f"case_{idx:03d}_BG{info.bg}_Zc{info.Zc}_C{info.C}")
        hv.save(os.path.join(case_dir, "B00_TB_tx.hex"), tb)
        hv.save(os.path.join(case_dir, "B01_CRC_tx.hex"), b)
        for r, (cb, d) in enumerate(zip(cbs, d_cbs)):
            hv.save(os.path.join(case_dir, f"B02_Seg_tx_cb{r}.hex"), cb)
            hv.save(os.path.join(case_dir, f"B03_LDPC_tx_cb{r}.hex"), d)

        bgs_hit.add(info.bg)
        zcs_hit.add((info.bg, info.Zc))
        cb_counts.add("3+" if info.C >= 3 else str(info.C))
        filler_states.add("with_filler" if info.F > 0 else "no_filler")

    report_lines = [
        f"Total sweep cases: {len(cases)}",
        f"Base graphs covered: {sorted(bgs_hit)}",
        f"BG1 Zc covered ({sum(1 for b, _ in zcs_hit if b == 1)}/51): {sorted(z for b, z in zcs_hit if b == 1)}",
        f"BG2 Zc covered ({sum(1 for b, _ in zcs_hit if b == 2)}/51): {sorted(z for b, z in zcs_hit if b == 2)}",
        f"Code block counts covered: {sorted(cb_counts)}",
        f"Filler states covered: {sorted(filler_states)}",
    ]
    report_path = os.path.join(out_dir, "coverage_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines) + "\n")
    return {"cases": len(cases), "report_path": report_path, "lines": report_lines}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "sweep_out"))
    args = ap.parse_args()
    res = run_sweep(args.out)
    for line in res["lines"]:
        print(line)
