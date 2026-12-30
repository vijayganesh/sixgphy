"""run_mutants.py -- Programmatic RTL mutant generator & stage-visibility study."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import difflib
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

CHAIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CHAIN_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from run_chain import RTL_SRCS, run_single_case

BLOCKS = [
    ("CRC",  os.path.join(ROOT, "cocotb_examples", "crc24a_axis.v")),
    ("FIL",  os.path.join(CHAIN_DIR, "filler_insert_axis.v")),
    ("LDPC", os.path.join(CHAIN_DIR, "ldpc_encode_axis.v")),
    ("RM",   os.path.join(CHAIN_DIR, "rate_match_axis.v")),
    ("INT",  os.path.join(CHAIN_DIR, "bit_interleave_axis.v")),
    ("SCR",  os.path.join(CHAIN_DIR, "scramble_axis.v")),
]

STAGES = ["CRC", "FIL", "LDPC", "RM", "INT", "SCR"]

# 4 cases covering BG1/BG2, rv=0..3, with/without filler, x 2 stall modes = 8 runs per mutant
STUDY_CASES = [
    (32,  2, 192, 0, 2, 0x101),  # rv=0, BG2, Zc=8,  F=32
    (56,  2, 144, 1, 4, 0x202),  # rv=1, BG2, Zc=12, F=48
    (512, 1, 768, 2, 6, 0x909),  # rv=2, BG1, Zc=24, F=0
    (480, 1, 768, 3, 8, 0xA0A),  # rv=3, BG1, Zc=24, F=32
]


def _gen_candidates(block: str, path: str, rng: random.Random) -> list[dict]:
    with open(path) as f:
        lines = f.readlines()

    cands = []
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("`") or s.startswith("parameter") or s.startswith("localparam") or s.startswith("input") or s.startswith("output"):
            continue

        # 1. swap + and -
        if " + " in line:
            cands.append((idx, "swap_add_sub", line.replace(" + ", " - ", 1)))
        elif " - " in line:
            cands.append((idx, "swap_sub_add", line.replace(" - ", " + ", 1)))
        # 2. swap ^ and |
        if " ^ " in line:
            cands.append((idx, "swap_xor_or", line.replace(" ^ ", " | ", 1)))
        elif " | " in line:
            cands.append((idx, "swap_or_xor", line.replace(" | ", " ^ ", 1)))
        # 3. swap == and !=
        if " == " in line:
            cands.append((idx, "swap_eq_ne", line.replace(" == ", " != ", 1)))
        elif " != " in line:
            cands.append((idx, "swap_ne_eq", line.replace(" != ", " == ", 1)))
        # 4. swap < and <= (avoid nonblocking <=)
        m_lt = re.search(r"\bif\s*\([^)]*\s<\s[^)]*\)", line)
        if m_lt:
            cands.append((idx, "swap_lt_le", line.replace(" < ", " <= ", 1)))
        # 5. invert if condition
        m_if = re.match(r"^(\s*if\s*\()(.+)(\)\s*(?:begin)?\s*)$", line)
        if m_if:
            cands.append((idx, "invert_if", f"{m_if.group(1)}!({m_if.group(2)}){m_if.group(3)}\n"))
        # 6. change constant by 1
        m_num = re.search(r"(\d+'[dh])([0-9a-fA-F]+)", line)
        if m_num and m_num.group(1).endswith("d"):
            val = int(m_num.group(2))
            new_val = val + 1 if val == 0 else val - 1
            cands.append((idx, "const_pm1", line[:m_num.start(2)] + str(new_val) + line[m_num.end(2):]))
        # 7. remove one nonblocking assignment
        if "<=" in line and not s.startswith("if") and not s.startswith("for") and s.endswith(";"):
            cands.append((idx, "remove_nba", "// MUTANT removed: " + line))

    rng.shuffle(cands)
    out = []
    for idx, ctype, new_line in cands:
        mut_lines = list(lines)
        mut_lines[idx] = new_line
        out.append({"block": block, "file": path, "line": idx + 1, "type": ctype, "lines": lines, "mut_lines": mut_lines})
    return out


def _compiles(mut: dict, tmp_dir: str) -> bool:
    mut_file = os.path.join(tmp_dir, os.path.basename(mut["file"]))
    with open(mut_file, "w") as f:
        f.writelines(mut["mut_lines"])
    srcs = [mut_file if os.path.basename(s) == os.path.basename(mut["file"]) else s for s in RTL_SRCS]
    vvp = os.path.join(tmp_dir, "chk.vvp")
    r = subprocess.run(["iverilog", "-g2012", "-o", vvp, *srcs], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def _eval_mutant(args: tuple) -> list[dict]:
    mut_id, mut = args
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        mut_file = os.path.join(tmp, os.path.basename(mut["file"]))
        with open(mut_file, "w") as f:
            f.writelines(mut["mut_lines"])
        srcs = [mut_file if os.path.basename(s) == os.path.basename(mut["file"]) else s for s in RTL_SRCS]

        for c_idx, (A, bg, E, rv, Qm, c_init) in enumerate(STUDY_CASES):
            for stall in (0, 1):
                cdir = os.path.join(tmp, f"c{c_idx}_{stall}")
                os.makedirs(cdir, exist_ok=True)
                try:
                    res = run_single_case(A, bg, E, rv, Qm, c_init, stall, cdir, rtl_srcs=srcs, timeout=15)
                    st = res["stages"]
                except subprocess.TimeoutExpired:
                    st = {s: {"status": "FAIL", "first_cycle": -1} for s in STAGES}

                final_res = st.get("SCR", {}).get("status", "FAIL")
                any_fail = [s for s in STAGES if st.get(s, {}).get("status", "FAIL") == "FAIL"]
                any_res = "FAIL" if any_fail else "PASS"
                first_stage = any_fail[0] if any_fail else "NONE"
                first_cyc = st[first_stage]["first_cycle"] if any_fail else -1
                final_cyc = st.get("SCR", {}).get("first_cycle", -1) if final_res == "FAIL" else -1
                rows.append({
                    "mut_id": mut_id, "block": mut["block"], "type": mut["type"],
                    "line": mut["line"], "case_idx": c_idx, "rv": rv, "stall": stall,
                    "final_result": final_res, "any_stage_result": any_res,
                    "first_failing_stage": first_stage,
                    "first_stage_cycle": first_cyc, "final_stage_cycle": final_cyc,
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--per-block", type=int, default=30)
    args = ap.parse_args()

    rng = random.Random(42)
    patch_dir = os.path.join(CHAIN_DIR, "results", "patches")
    os.makedirs(patch_dir, exist_ok=True)

    mutants = []
    compile_failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for block, path in BLOCKS:
            cands = _gen_candidates(block, path, rng)
            kept = 0
            for c in cands:
                if kept >= args.per_block:
                    break
                if _compiles(c, tmp):
                    mut_id = f"{block}_{kept:02d}_{c['type']}"
                    patch_path = os.path.join(patch_dir, f"{mut_id}.patch")
                    diff = difflib.unified_diff(c["lines"], c["mut_lines"], fromfile=path, tofile=path)
                    with open(patch_path, "w") as pf:
                        pf.writelines(diff)
                    mutants.append((mut_id, c))
                    kept += 1
                else:
                    compile_failed += 1

    print(f"Generated {len(mutants)} compiling mutants ({compile_failed} compile-failed skipped).")

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(_eval_mutant, item) for item in mutants]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    csv_path = os.path.join(CHAIN_DIR, "results", "mutants.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    def summarize(label: str, filt_fn):
        sub = [r for r in all_rows if filt_fn(r)]
        by_mut = {}
        for r in sub:
            by_mut.setdefault(r["mut_id"], []).append(r)
        seen_final = sum(1 for m, rs in by_mut.items() if any(r["final_result"] == "FAIL" for r in rs))
        seen_any = sum(1 for m, rs in by_mut.items() if any(r["any_stage_result"] == "FAIL" for r in rs))
        first_is_bug = sum(1 for m, rs in by_mut.items() if any(r["first_failing_stage"] == r["block"] for r in rs))
        never_seen = sorted(m for m, rs in by_mut.items() if all(r["any_stage_result"] == "PASS" for r in rs))
        print(f"{label}: total={len(by_mut)} | final={seen_final} | any_stage={seen_any} | first_is_bug={first_is_bug} | never_seen={len(never_seen)}")
        if never_seen:
            print(f"  Never seen ({len(never_seen)}): {never_seen}")

    summarize("rv=0, no_stall ", lambda r: r["rv"] == 0 and r["stall"] == 0)
    summarize("rv=0, stall    ", lambda r: r["rv"] == 0 and r["stall"] == 1)
    summarize("rv=0..3, no_st ", lambda r: r["stall"] == 0)
    summarize("rv=0..3, stall ", lambda r: r["stall"] == 1)


if __name__ == "__main__":
    main()
