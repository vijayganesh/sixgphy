"""run_bug_suite.py -- Run clean RTL + 9 `ifdef BUG_* injections on Icarus Verilog."""
from __future__ import annotations
import os
import subprocess
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from HexVectors import HexVectors

RTL_DIR = os.path.dirname(os.path.abspath(__file__))
RTL_V = os.path.join(RTL_DIR, "crc24a_axis.v")
TB_SV = os.path.join(RTL_DIR, "tb_crc_sv.sv")

BUGS = [
    None,
    "BUG_WRONG_POLY",
    "BUG_LSB_FIRST",
    "BUG_NO_RESET",
    "BUG_DROP_LAST",
    "BUG_STALL_CORRUPT",
    "BUG_INVERT_CRC",
    "BUG_OFF_BY_ONE",
    "BUG_SWAP_PARITY",
    "BUG_HOLD_STALL",
]

CASES = [
    (512, 0),    # CRC16
    (1024, 0),   # CRC16
    (3824, 0),   # CRC16 max
    (4000, 1),   # CRC24A
    (8424, 1),   # CRC24A
]


def _run_case(bug: str | None, a_bits: int, poly_sel: int, stall: int, work_dir: str) -> bool:
    rng = np.random.default_rng(a_bits)
    tb = rng.integers(0, 2, a_bits, dtype=np.uint8)
    crc = CRC("16" if poly_sel == 0 else "24A")
    b = crc.attach(tb)
    hv = HexVectors(8, "msb")
    in_hex = os.path.join(work_dir, f"in_{a_bits}.hex")
    exp_hex = os.path.join(work_dir, f"exp_{a_bits}.hex")
    in_info = hv.save(in_hex, b[:a_bits])
    exp_info = hv.save(exp_hex, b)

    vvp_path = os.path.join(work_dir, "sim.vvp")
    cmd_c = [
        "iverilog", "-g2012", "-o", vvp_path,
        f"-Ptb_crc_sv.POLY_SEL={poly_sel}",
        f"-Ptb_crc_sv.IN_WORDS={in_info['n_words']}",
        f"-Ptb_crc_sv.OUT_WORDS={exp_info['n_words']}",
        f"-Ptb_crc_sv.STALL_EN={stall}",
    ]
    if bug:
        cmd_c.append(f"-D{bug}")
    cmd_c.extend([RTL_V, TB_SV])
    subprocess.run(cmd_c, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    res = subprocess.run(
        ["vvp", vvp_path, f"+IN_FILE={in_hex}", f"+EXP_FILE={exp_hex}"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return res.returncode == 0


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        print(f"{'Bug':<20} | {'Single(no stall)':<16} | {'Sweep(no stall)':<15} | {'Sweep(stalls)':<13}")
        print("-" * 74)
        for bug in BUGS:
            name = "CLEAN" if bug is None else bug
            s_pass = _run_case(bug, CASES[0][0], CASES[0][1], 0, tmp)
            sw0_pass = all(_run_case(bug, a, p, 0, tmp) for a, p in CASES)
            sw1_pass = all(_run_case(bug, a, p, 1, tmp) for a, p in CASES)

            if bug is None:
                c1 = "PASS" if s_pass else "FAIL"
                c2 = "PASS" if sw0_pass else "FAIL"
                c3 = "PASS" if sw1_pass else "FAIL"
            else:
                c1 = "missed" if s_pass else "detected"
                c2 = "missed" if sw0_pass else "detected"
                c3 = "missed" if sw1_pass else "detected"
            print(f"{name:<20} | {c1:<16} | {c2:<15} | {c3:<13}")


if __name__ == "__main__":
    main()
