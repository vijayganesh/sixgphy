"""run_bug_suite.py -- Run clean RTL + 10 `ifdef BUG_* injections on Icarus Verilog (3 back-to-back packets)."""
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
    "BUG_CRC24B_POLY",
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
    (1024, 2),   # CRC24B
    (4240, 2),   # CRC24B
]


def _run_case(bug: str | None, a_bits: int, poly_sel: int, stall: int, work_dir: str, n_pkts: int = 3) -> bool:
    poly_name = {0: "16", 1: "24A", 2: "24B"}[poly_sel]
    crc = CRC(poly_name)
    hv = HexVectors(8, "msb")
    rng = np.random.default_rng(a_bits + poly_sel)

    in_all, exp_all = [], []
    for _ in range(n_pkts):
        tb = rng.integers(0, 2, a_bits, dtype=np.uint8)
        b = crc.attach(tb)
        in_all.extend(hv.pack(tb))
        exp_all.extend(hv.pack(b))

    pkt_in_w = len(in_all) // n_pkts
    pkt_out_w = len(exp_all) // n_pkts
    in_hex = os.path.join(work_dir, f"in_{a_bits}_{poly_sel}.hex")
    exp_hex = os.path.join(work_dir, f"exp_{a_bits}_{poly_sel}.hex")
    with open(in_hex, "w") as f:
        for w in in_all:
            f.write(f"{w:02x}\n")
    with open(exp_hex, "w") as f:
        for w in exp_all:
            f.write(f"{w:02x}\n")

    vvp_path = os.path.join(work_dir, "sim.vvp")
    cmd_c = [
        "iverilog", "-g2012", "-o", vvp_path,
        f"-Ptb_crc_sv.POLY_SEL={poly_sel}",
        f"-Ptb_crc_sv.PKT_IN_W={pkt_in_w}",
        f"-Ptb_crc_sv.PKT_OUT_W={pkt_out_w}",
        f"-Ptb_crc_sv.N_PKTS={n_pkts}",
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
            if bug is None and not (s_pass and sw0_pass and sw1_pass):
                sys.exit("The clean RTL fails, so the bug results would mean nothing. Fix the testbench first.")


if __name__ == "__main__":
    main()
