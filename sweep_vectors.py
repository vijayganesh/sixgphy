"""sweep_vectors.py -- Generate RTL hex vector sweep across BG1/BG2, all reachable Zc, fillers, and CB counts."""
from __future__ import annotations
import argparse
import json
import os
import sys
from dataclasses import asdict
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from HexVectors import HexVectors


def build_sweep_cases() -> list[dict]:
    """Search byte-aligned A for BG1 and BG2, keeping smallest A with/without fillers per Zc, plus C=2,3+."""
    best: dict[tuple[int, int, bool], dict] = {}

    # Search all byte-aligned single-CB A for BG1 (16..8424) and BG2 (16..3824)
    for bg, a_max, R in ((1, 8424, 0.75), (2, 3824, 0.20)):
        seg = Segmentation(bg)
        for a in range(16, a_max + 1, 8):
            if Segmentation.select_base_graph(a, R) != bg:
                continue
            b_len = a + CRC.for_tb(a).L
            info = seg.params(b_len)
            key = (bg, info.Zc, info.F > 0)
            if key not in best:
                best[key] = {"A": a, "R": R, "bg": bg, "C": info.C, "Zc": info.Zc, "F": info.F}

    cases = list(best.values())

    # Multi-CB cases (C=2 and C>=3) for both BG1 and BG2 (R <= 0.25 for BG2!)
    extra = [
        (8456, 0.75),    # BG1, C=2
        (17016, 0.75),   # BG1, C=3
        (3840, 0.20),    # BG2, C=2 (R <= 0.25)
        (7680, 0.20),    # BG2, C=3 (R <= 0.25)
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

    stats = {
        1: {"zcs": set(), "cbs": set(), "fillers": set(), "count": 0},
        2: {"zcs": set(), "cbs": set(), "fillers": set(), "count": 0},
    }

    for idx, c in enumerate(cases):
        A = c["A"]
        tb = rng.integers(0, 2, A, dtype=np.uint8)
        crc = CRC.for_tb(A)
        b = crc.attach(tb)
        seg = Segmentation(c["bg"])
        cbs, info = seg.segment(b)
        ldpc = LDPC.from_seg(info)
        d_cbs = ldpc.encode(cbs)

        seg_null = np.zeros(info.K, dtype=np.uint8)
        ldpc_null = np.zeros(ldpc.N, dtype=np.uint8)
        if info.F > 0:
            seg_null[info.Kp:info.K] = 1
            ldpc_null[info.Kp - 2 * info.Zc:info.K - 2 * info.Zc] = 1

        case_dir = os.path.join(out_dir, f"case_{idx:03d}_BG{info.bg}_Zc{info.Zc}_C{info.C}_F{info.F}")
        os.makedirs(case_dir, exist_ok=True)

        manifest = [
            {"stage": "B00_TB", "direction": "tx", **hv.save(os.path.join(case_dir, "B00_TB_tx.hex"), tb)},
            {"stage": "B01_CRC", "direction": "tx", "poly": crc.poly, **hv.save(os.path.join(case_dir, "B01_CRC_tx.hex"), b)},
        ]
        for r, (cb, d) in enumerate(zip(cbs, d_cbs)):
            manifest.append({
                "stage": "B02_Segmentation", "direction": "tx", "cb_index": r,
                **hv.save(os.path.join(case_dir, f"B02_Segmentation_tx_cb{r}.hex"), cb, filler_mask=seg_null),
            })
            manifest.append({
                "stage": "B03_LDPC", "direction": "tx", "cb_index": r,
                **hv.save(os.path.join(case_dir, f"B03_LDPC_tx_cb{r}.hex"), d, filler_mask=ldpc_null),
            })

        with open(os.path.join(case_dir, "manifest.json"), "w") as mf:
            json.dump({"params": {"A": A, "R": c["R"], "seed": seed}, "seg_info": asdict(info), "stages": manifest}, mf, indent=2)

        st = stats[info.bg]
        st["count"] += 1
        st["zcs"].add(info.Zc)
        st["cbs"].add("3+" if info.C >= 3 else str(info.C))
        st["fillers"].add("with_filler" if info.F > 0 else "no_filler")

    report_lines = [f"Total sweep cases: {len(cases)}"]
    for bg in (1, 2):
        st = stats[bg]
        report_lines.append(
            f"BG{bg}: cases={st['count']}, Zc={len(st['zcs'])}/51 {sorted(st['zcs'])}, "
            f"CBs={sorted(st['cbs'])}, fillers={sorted(st['fillers'])}"
        )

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
