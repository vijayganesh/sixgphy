"""VLSI BLER sweep: compares float64 golden vs int8 and int6 fixed-point LLRs in AWGN."""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Concatenation import Concatenation
from Scrambling import Scrambling
from Modulation import Modulation
from FixedPoint import FixedPoint

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(OUT_DIR, "csv", "bler_curve.csv")
IMG_PATH = os.path.join(OUT_DIR, "images", "bler_float_vs_int8.png")


def run_bler(snr_db: float, trials: int = 40, A: int = 256, G: int = 512, Qm: int = 2, seed: int = 100) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed + int(round(snr_db * 10)))
    nvar = 10.0 ** (-snr_db / 10.0)
    b01 = CRC.for_tb(A)
    b02 = Segmentation.from_tb(A, A / G)
    b05 = BitInterleaver(Qm)
    b12 = Scrambling.for_pdsch(0x4601, 15)
    b13 = Modulation(Qm)
    fxp8 = FixedPoint(bits=8, frac_bits=3)
    fxp6 = FixedPoint(bits=6, frac_bits=2)

    err_f, err_8, err_6 = 0, 0, 0
    for _ in range(trials):
        tb = rng.integers(0, 2, A, dtype=np.uint8)
        cbs, info = b02.segment(b01.attach(tb))
        b03 = LDPC.from_seg(info)
        b04 = RateMatching.from_seg(info)
        e_list = RateMatching.cb_output_lengths(G, info.C, Qm, 1)
        b06 = Concatenation(e_list)

        g = b06.concat(b05.interleave_cbs(b04.match_cbs(b03.encode(cbs), e_list, rv=0)))
        tx_syms = b13.map(b12.scramble(g))
        noise = np.sqrt(nvar / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
        llr_f = b13.demap(tx_syms + noise, noise_var=nvar, method="maxlog")

        for kind, llr_in in (("f", llr_f), ("8", fxp8.quantize(llr_f)), ("6", fxp6.quantize(llr_f))):
            rx_d = b04.recover_cbs(b05.deinterleave_cbs(b06.deconcat(b12.descramble(llr_in))), rv=0)
            dec_cbs, _ = b03.decode_cbs(rx_d, max_iter=20)
            b_hat, _ = b02.desegment(dec_cbs, info)
            _, ok = b01.check(b_hat)
            if not ok:
                if kind == "f":
                    err_f += 1
                elif kind == "8":
                    err_8 += 1
                else:
                    err_6 += 1

    return err_f / trials, err_8 / trials, err_6 / trials


def main() -> None:
    snrs = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    rows = []
    for s in snrs:
        bf, b8, b6 = run_bler(s, trials=40)
        rows.append((s, bf, b8, b6))
        print(f"SNR={s:4.1f} dB | float64={bf:.3f} | int8={b8:.3f} | int6={b6:.3f}")

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "bler_float64", "bler_int8", "bler_int6"])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.semilogy(snrs, [max(r[1], 1e-3) for r in rows], "o-", label="float64 (Golden)")
    ax.semilogy(snrs, [max(r[2], 1e-3) for r in rows], "s--", label="int8 Q(5.3) LLR")
    ax.semilogy(snrs, [max(r[3], 1e-3) for r in rows], "^:", label="int6 Q(4.2) LLR")
    ax.set_title("PDSCH AWGN BLER: Float64 vs Fixed-Point RTL LLRs (A=256, QPSK, R=0.5)")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BLER (floor=1e-3)")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(IMG_PATH); plt.close(fig)
    print(f"Saved {CSV_PATH} and {IMG_PATH}")


if __name__ == "__main__":
    main()
