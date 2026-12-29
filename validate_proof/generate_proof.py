"""Generate sample input/output CSVs and proof images for every implemented PHY block (B01-B13)."""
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

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(OUT_DIR, "csv")
IMG_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(CSV_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)


def save_csv(filename: str, headers: list[str], rows) -> None:
    path = os.path.join(CSV_DIR, filename)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(2026)
    A, G, Qm, Nl, rv = 1024, 2400, 4, 1, 0
    snr_db = 20.0
    noise_var = 10 ** (-snr_db / 10.0)

    # --- B01: CRC ---
    tb = rng.integers(0, 2, A, dtype=np.uint8)
    b01 = CRC.for_tb(A)
    b = b01.attach(tb)
    _, crc_ok = b01.check(b)
    save_csv(
        "b01_crc.csv",
        ["bit_idx", "tb_in", "tb_with_crc_out", "is_parity", "rx_check_ok"],
        [(i, int(tb[i]) if i < A else "", int(b[i]), int(i >= A), int(crc_ok)) for i in range(b.size)],
    )

    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.step(np.arange(b.size), b, where="mid", lw=0.8, color="#1f77b4", label="TB + CRC16")
    ax.axvspan(A, b.size, color="#ff7f0e", alpha=0.25, label=f"CRC16 Parity ({b01.L} bits)")
    ax.set_title(f"B01 CRC Attach/Check (A={A}, B={b.size}, check_ok={crc_ok})")
    ax.set_xlabel("Bit Index"); ax.set_ylabel("Bit Value"); ax.set_ylim(-0.2, 1.3); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b01_crc_proof.png")); plt.close(fig)

    # --- B02: Segmentation ---
    b02 = Segmentation.from_tb(A, A / G)
    cbs, info = b02.segment(b)
    cb0 = cbs[0]
    save_csv(
        "b02_segmentation.csv",
        ["bit_idx", "b_in", "cb0_out", "is_filler"],
        [(i, int(b[i]) if i < b.size else "", int(cb0[i]), int(i >= info.Kp)) for i in range(info.K)],
    )

    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.step(np.arange(info.K), cb0, where="mid", lw=0.8, color="#2ca02c", label="CB0 Bits")
    ax.axvspan(info.Kp, info.K, color="#d62728", alpha=0.2, label=f"Filler <NULL>=0 (F={info.F})")
    ax.set_title(f"B02 Segmentation (BG{info.bg}, C={info.C}, Zc={info.Zc}, Kp={info.Kp}, K={info.K})")
    ax.set_xlabel("Code Block Bit Index"); ax.set_ylabel("Bit Value"); ax.set_ylim(-0.2, 1.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b02_segmentation_proof.png")); plt.close(fig)

    # --- B03: LDPC Encoder ---
    b03 = LDPC.from_seg(info)
    d_cbs = b03.encode(cbs)
    d0 = d_cbs[0]
    cw_full = b03.encode_full(cb0)
    syn_ok = not b03.syndrome(cw_full).any()
    save_csv(
        "b03_ldpc.csv",
        ["bit_idx", "cb0_in", "d0_out_punctured", "syndrome_zero"],
        [(i, int(cb0[i]) if i < info.K else "", int(d0[i]), int(syn_ok)) for i in range(b03.N)],
    )

    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.plot(np.arange(b03.N), d0, ".", ms=1.8, color="#9467bd", label="Encoded d0 (punctured 2*Zc)")
    ax.axvline(info.K - 2 * info.Zc, color="#d62728", ls="--", lw=1.2, label="Systematic | Parity boundary")
    ax.set_title(f"B03 LDPC Encode (BG{info.bg}, Zc={info.Zc}, N={b03.N}, syndrome_zero={syn_ok})")
    ax.set_xlabel("Output Bit Index"); ax.set_ylabel("Bit Value"); ax.set_ylim(-0.2, 1.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b03_ldpc_proof.png")); plt.close(fig)

    # --- B04: Rate Matching ---
    b04 = RateMatching.from_seg(info)
    e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
    e_cbs = b04.match_cbs(d_cbs, e_list, rv=rv)
    e0 = e_cbs[0]

    # --- B05: Bit Interleaver ---
    b05 = BitInterleaver(Qm)
    f_cbs = b05.interleave_cbs(e_cbs)
    f0 = f_cbs[0]

    # --- B06: Concatenation ---
    b06 = Concatenation(e_list)
    g = b06.concat(f_cbs)

    # --- B12: Scrambling ---
    b12 = Scrambling.for_pdsch(n_rnti=0x1234, n_id=15)
    c_seq = b12.sequence(g.size)
    g_scr = b12.scramble(g)

    # --- B13: Modulation + AWGN + Soft Demap ---
    b13 = Modulation(Qm)
    tx_syms = b13.map(g_scr)
    noise = np.sqrt(noise_var / 2.0) * (rng.standard_normal(tx_syms.size) + 1j * rng.standard_normal(tx_syms.size))
    rx_syms = tx_syms + noise
    rx_llr = b13.demap(rx_syms, noise_var=noise_var, method="maxlog")

    # --- Reverse Soft Chain ---
    rx_g_llr = b12.descramble(rx_llr)
    rx_f_llr = b06.deconcat(rx_g_llr)
    rx_e_llr = b05.deinterleave_cbs(rx_f_llr)
    rx_d_llr = b04.recover_cbs(rx_e_llr, rv=rv)

    # Save B04 CSV & Image
    save_csv(
        "b04_rate_matching.csv",
        ["idx", "d0_in", "e0_out", "rx_d0_llr_recovered"],
        [(i, int(d0[i]), int(e0[i]) if i < e0.size else "", round(float(rx_d_llr[0][i]), 4))
         for i in range(b03.N)],
    )
    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    finite_llr = np.where(np.isfinite(rx_d_llr[0]), rx_d_llr[0], np.nan)
    ax.plot(np.arange(b03.N), finite_llr, lw=0.6, color="#1f77b4", label="Recovered LLR (finite)")
    ax.axvspan(b04.filler_start, b04.filler_end, color="#d62728", alpha=0.2, label="Filler (+inf LLR)")
    ax.set_title(f"B04 Rate Matching & RX Soft Recovery (E={e0.size}, rv={rv})")
    ax.set_xlabel("Circular Buffer Index"); ax.set_ylabel("LLR"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b04_rate_matching_proof.png")); plt.close(fig)

    # Save B05 CSV & Image
    save_csv(
        "b05_bit_interleaver.csv",
        ["idx", "e0_in", "f0_out", "rx_e0_llr_deinterleaved"],
        [(i, int(e0[i]), int(f0[i]), round(float(rx_e_llr[0][i]), 4)) for i in range(e0.size)],
    )
    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.plot(np.arange(64), e0[:64], "o-", ms=3, lw=0.8, label="e0 (first 64)")
    ax.plot(np.arange(64), f0[:64] + 1.4, "s-", ms=3, lw=0.8, label="f0 interleaved (+1.4 offset)")
    ax.set_title(f"B05 Bit Interleaver (Qm={Qm}, E={e0.size})")
    ax.set_xlabel("Bit Index"); ax.set_yticks([0, 1, 1.4, 2.4]); ax.set_yticklabels(["0", "1", "0", "1"]); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b05_bit_interleaver_proof.png")); plt.close(fig)

    # Save B06 CSV & Image
    save_csv(
        "b06_concatenation.csv",
        ["idx", "f0_in", "g_out", "rx_f0_llr"],
        [(i, int(f0[i]), int(g[i]), round(float(rx_f_llr[0][i]), 4)) for i in range(g.size)],
    )
    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.plot(np.arange(g.size), rx_f_llr[0], lw=0.5, color="#8c564b", label="Deconcatenated RX LLR")
    ax.set_title(f"B06 Concatenation & RX Split (C={info.C}, G={g.size})")
    ax.set_xlabel("Codeword Bit Index"); ax.set_ylabel("LLR"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b06_concatenation_proof.png")); plt.close(fig)

    # Save B12 CSV & Image
    save_csv(
        "b12_scrambling.csv",
        ["idx", "g_in", "c_gold", "g_scrambled_out", "rx_g_llr_descrambled"],
        [(i, int(g[i]), int(c_seq[i]), int(g_scr[i]), round(float(rx_g_llr[i]), 4)) for i in range(g.size)],
    )
    fig, ax = plt.subplots(figsize=(9, 3), dpi=150)
    ax.step(np.arange(80), c_seq[:80], where="mid", lw=0.9, label="Gold seq c(n)")
    ax.step(np.arange(80), g_scr[:80] + 1.4, where="mid", lw=0.9, label="Scrambled g_scr (+1.4)")
    ax.set_title(f"B12 Scrambling (n_RNTI=0x1234, n_ID=15, len={g.size})")
    ax.set_xlabel("Bit Index"); ax.set_yticks([0, 1, 1.4, 2.4]); ax.set_yticklabels(["0", "1", "0", "1"]); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b12_scrambling_proof.png")); plt.close(fig)

    # Save B13 CSV & Image
    llr_mat = rx_llr.reshape(-1, Qm)
    save_csv(
        "b13_modulation.csv",
        ["sym_idx", "tx_re", "tx_im", "rx_re", "rx_im", "llr_b0", "llr_b1", "llr_b2", "llr_b3"],
        [(i, round(float(tx_syms[i].real), 6), round(float(tx_syms[i].imag), 6),
          round(float(rx_syms[i].real), 6), round(float(rx_syms[i].imag), 6),
          round(float(llr_mat[i, 0]), 4), round(float(llr_mat[i, 1]), 4),
          round(float(llr_mat[i, 2]), 4), round(float(llr_mat[i, 3]), 4))
         for i in range(tx_syms.size)],
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), dpi=150)
    ax1.scatter(rx_syms.real, rx_syms.imag, s=8, alpha=0.5, label=f"RX (SNR={snr_db} dB)")
    ax1.scatter(tx_syms.real, tx_syms.imag, s=28, c="red", marker="x", label="TX 16QAM")
    ax1.set_title("B13 16QAM Constellation"); ax1.set_xlabel("I"); ax1.set_ylabel("Q"); ax1.grid(True, alpha=0.3); ax1.legend()
    ax2.hist(rx_llr, bins=40, color="#1f77b4", alpha=0.8)
    ax2.set_title("B13 Soft Demapper LLR Distribution"); ax2.set_xlabel("LLR"); ax2.set_ylabel("Count"); ax2.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(IMG_DIR, "b13_modulation_proof.png")); plt.close(fig)

    print(f"Generated 8 CSVs in {CSV_DIR} and 8 PNGs in {IMG_DIR}")


if __name__ == "__main__":
    main()
