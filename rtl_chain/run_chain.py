"""run_chain.py -- Run unchanged RTL tx_chain across 24+ cases (BG1/BG2, RV 0-3, Qm 2/4/6/8, +/-filler, +/-stall)."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import tempfile
import numpy as np

CHAIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CHAIN_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Scrambling import Scrambling
from HexVectors import HexVectors
from gen_ldpc_rom import write_ldpc_rom

RTL_SRCS = [
    os.path.join(ROOT, "cocotb_examples", "crc24a_axis.v"),
    os.path.join(CHAIN_DIR, "filler_insert_axis.v"),
    os.path.join(CHAIN_DIR, "ldpc_encode_axis.v"),
    os.path.join(CHAIN_DIR, "rate_match_axis.v"),
    os.path.join(CHAIN_DIR, "bit_interleave_axis.v"),
    os.path.join(CHAIN_DIR, "scramble_axis.v"),
    os.path.join(CHAIN_DIR, "tx_chain.v"),
    os.path.join(CHAIN_DIR, "tb_chain.sv"),
]

# 12 base configs x 2 stall modes (0, 1) = 24 cases
# Covers BG1/BG2, Zc % 4 == 0, A/Kp/E % 8 == 0, E % Qm == 0, F == 0 and F > 0, rv 0..3, Qm 2/4/6/8
BASE_CASES = [
    # (A, bg, E, rv, Qm, c_init)
    (32,   2, 192,  0, 2, 0x101),    # BG2, Zc=8,  Kp=48,  F=32,  low rate,  QPSK,   rv=0
    (56,   2, 144,  1, 4, 0x202),    # BG2, Zc=12, Kp=72,  F=48,  low rate,  16QAM,  rv=1
    (80,   2, 192,  2, 6, 0x303),    # BG2, Zc=16, F=64,  high rate, 64QAM,  rv=2
    (144,  2, 256,  3, 8, 0x404),    # BG2, Zc=16, F=0,   high rate, 256QAM, rv=3
    (320,  2, 576,  0, 6, 0x505),    # BG2, Zc=36, F=24,  mid rate,  64QAM,  rv=0
    (624,  2, 960,  2, 4, 0x606),    # BG2, Zc=64, F=0,   high rate, 16QAM,  rv=2
    (336,  1, 960,  0, 2, 0x707),    # BG1, Zc=16, F=0,   low rate,  QPSK,   rv=0
    (320,  1, 768,  1, 4, 0x808),    # BG1, Zc=16, F=16,  low rate,  16QAM,  rv=1
    (512,  1, 768,  2, 6, 0x909),    # BG1, Zc=24, F=0,   high rate, 64QAM,  rv=2
    (480,  1, 768,  3, 8, 0xA0A),    # BG1, Zc=24, F=32,  high rate, 256QAM, rv=3
    (1024, 1, 1920, 0, 4, 0xB0B),    # BG1, Zc=48, F=16,  mid rate,  16QAM,  rv=0
    (1392, 1, 2304, 1, 8, 0xC0C),    # BG1, Zc=64, F=0,   high rate, 256QAM, rv=1
]


def run_single_case(
    A: int, bg: int, E: int, rv: int, Qm: int, c_init: int, stall: int,
    work_dir: str, rtl_srcs: list[str] | None = None, timeout: int = 30,
) -> dict:
    assert A % 8 == 0 and E % 8 == 0 and E % Qm == 0
    crc = CRC.for_tb(A)
    poly_sel = {"16": 0, "24A": 1, "24B": 2}[crc.poly]
    seg = Segmentation(bg)
    info = seg.params(A + crc.L)
    assert info.C == 1 and info.Kp % 8 == 0 and info.Zc % 4 == 0

    ldpc = LDPC.from_seg(info)
    rm = RateMatching.from_seg(info)
    bi = BitInterleaver(Qm)
    scr = Scrambling(c_init)
    hv = HexVectors(8, "msb")

    rom_path = os.path.join(work_dir, f"rom_bg{bg}_zc{info.Zc}.hex")
    rom_info = write_ldpc_rom(bg, info.Zc, rom_path)

    n_pkts = 3
    rng = np.random.default_rng(A + bg * 100 + rv * 10 + Qm)
    streams = {k: [] for k in ("in", "crc", "fil", "ldpc", "rm", "int", "scr")}
    for _ in range(n_pkts):
        tb = rng.integers(0, 2, A, dtype=np.uint8)
        b = crc.attach(tb)
        cbs, _ = seg.segment(b)
        d = ldpc.encode(cbs[0])
        e = rm.match(d, E, rv=rv)
        f = bi.interleave(e)
        g = scr.scramble(f)
        for k, arr in (("in", tb), ("crc", b), ("fil", cbs[0]), ("ldpc", d), ("rm", e), ("int", f), ("scr", g)):
            streams[k].extend(hv.pack(arr))

    for k, words in streams.items():
        with open(os.path.join(work_dir, f"{k}.hex"), "w") as fp:
            for w in words:
                fp.write(f"{w:02x}\n")

    vvp_path = os.path.join(work_dir, "chain.vvp")
    srcs = RTL_SRCS if rtl_srcs is None else rtl_srcs
    cmd_c = [
        "iverilog", "-g2012", "-o", vvp_path,
        f"-Ptb_chain.POLY_SEL={poly_sel}",
        f"-Ptb_chain.BG={bg}",
        f"-Ptb_chain.ZC={info.Zc}",
        f"-Ptb_chain.KP={info.Kp}",
        f"-Ptb_chain.K={info.K}",
        f"-Ptb_chain.E={E}",
        f"-Ptb_chain.RV={rv}",
        f"-Ptb_chain.QM={Qm}",
        f"-Ptb_chain.C_INIT={c_init}",
        f"-Ptb_chain.PA={rom_info['pa']}",
        f"-Ptb_chain.PB={rom_info['pb']}",
        f"-Ptb_chain.N_EDGES={rom_info['n_edges']}",
        f'-Ptb_chain.ROM_FILE="{rom_path}"',
        f"-Ptb_chain.A_BYTES={A // 8}",
        f"-Ptb_chain.CRC_BYTES={(A + crc.L) // 8}",
        f"-Ptb_chain.FIL_BYTES={info.K // 8}",
        f"-Ptb_chain.LDPC_BYTES={ldpc.N // 8}",
        f"-Ptb_chain.RM_BYTES={E // 8}",
        f"-Ptb_chain.N_PKTS={n_pkts}",
        *srcs,
    ]
    subprocess.run(cmd_c, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    res = subprocess.run(
        ["vvp", vvp_path, f"+VEC_DIR={work_dir}", f"+STALL={stall}", "+SEED=42"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout,
    )
    stages = {}
    for line in res.stdout.splitlines():
        if line.startswith("STAGE "):
            parts = line.split()
            st_name, status = parts[1], parts[2]
            kv = dict(p.split("=") for p in parts[3:])
            stages[st_name] = {
                "status": status,
                "first_cycle": int(kv["first_cycle"]),
                "first_word": int(kv["first_word"]),
                "first_bit": int(kv["first_bit"]),
            }
    return {"stages": stages, "all_pass": len(stages) == 6 and all(v["status"] == "PASS" for v in stages.values())}


def main() -> None:
    passed = 0
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for idx, (A, bg, E, rv, Qm, c_init) in enumerate(BASE_CASES):
            for stall in (0, 1):
                total += 1
                cdir = os.path.join(tmp, f"c{idx}_{stall}")
                os.makedirs(cdir, exist_ok=True)
                out = run_single_case(A, bg, E, rv, Qm, c_init, stall, cdir)
                ok = out["all_pass"]
                if ok:
                    passed += 1
                print(f"Case {total:02d}: BG{bg} A={A:4d} E={E:4d} rv={rv} Qm={Qm} stall={stall} -> {'PASS' if ok else 'FAIL'}")
                if not ok:
                    print("  Stages:", out["stages"])
    print(f"Clean chain summary: {passed}/{total} cases PASS")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
