"""sionna_check.py -- Independent bit-exact check of CRC, LDPC, and RateMatching (rv=0) vs Sionna.

Reads bits back from exported hex files via HexVectors.load() and compares against
Sionna's LDPC5GEncoder (requires `pip install sionna-no-rt`).
"""
from __future__ import annotations
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from HexVectors import HexVectors


def main() -> None:
    try:
        from sionna.phy.fec.ldpc import LDPC5GEncoder
    except ImportError as exc:
        print(f"Sionna not installed ({exc}). Install with: pip install sionna-no-rt")
        sys.exit(1)

    cases = [
        (256, 512),     # BG2, C=1
        (1024, 2400),   # BG2, C=1
        (4000, 8000),   # BG1, C=1
        (8424, 16848),  # BG1, C=1, F=0
    ]
    hv = HexVectors(8, "msb")
    total_bits, total_mismatches = 0, 0

    with tempfile.TemporaryDirectory() as tmp:
        for A, E in cases:
            tb = np.random.default_rng(A).integers(0, 2, A, dtype=np.uint8)
            b = CRC.for_tb(A).attach(tb)
            cbs, info = Segmentation.from_tb(A, A / E).segment(b)
            d = LDPC.from_seg(info).encode(cbs[0])
            e = RateMatching.from_seg(info).match(d, E, rv=0)

            hex_path = os.path.join(tmp, f"rm_{A}_{E}.hex")
            hv.save(hex_path, e)
            e_from_hex = hv.load(hex_path, n_bits=E)

            enc = LDPC5GEncoder(k=info.Kp, n=E, bg=f"bg{info.bg}")
            cb_in = cbs[0][:info.Kp].astype(np.float32)[None, :]
            e_sionna = enc(cb_in).numpy().reshape(-1).astype(np.uint8)

            mm = int(np.sum(e_from_hex != e_sionna))
            total_bits += E
            total_mismatches += mm
            print(f"A={A:5d} E={E:5d} BG{info.bg}: mismatches={mm}/{E}")

    pct = 100.0 * (total_bits - total_mismatches) / max(total_bits, 1)
    print(f"Total: {total_mismatches} mismatches across {total_bits} bits ({pct:.4f}% match)")


if __name__ == "__main__":
    main()
