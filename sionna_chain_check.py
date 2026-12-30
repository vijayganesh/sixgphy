"""Compare the sixgphy PDSCH bit chain (CRC to scrambling) and QAM mapping with Sionna's TBEncoder.

Place in the sixgphy repo root. Needs: pip install sionna-no-rt
Sionna selects the base graph from the effective rate (TB + CRC) / G. TS 38.212 7.2.2 uses the
target code rate. Where the two rules differ, the script repeats the case with Sionna's choice
and reports it separately, so a real mismatch cannot hide behind this difference.
"""
import itertools
import os
import sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sionna.phy.mapping import Mapper
from sionna.phy.nr import TBEncoder
from sionna.phy.nr.utils import calculate_tb_size
from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC
from RateMatching import RateMatching
from BitInterleaver import BitInterleaver
from Concatenation import Concatenation
from Scrambling import Scrambling
from Modulation import Modulation

RNTI, NID = 0x4601, 15


def chain(b, bg, G, Qm, Nl):
    cbs, i = Segmentation(bg).segment(b)
    E = RateMatching.cb_output_lengths(G, i.C, Qm, Nl)
    e = RateMatching.from_seg(i).match_cbs(LDPC.from_seg(i).encode(cbs), E, rv=0)
    f = BitInterleaver(Qm).interleave_cbs(e)
    return Scrambling.for_pdsch(RNTI, NID).scramble(Concatenation(E).concat(f)), i


def main():
    rng = np.random.default_rng(3)
    n = same = bg_rule = fail = bits = skipped = 0
    sym_err, groups = 0.0, {}
    for Qm, Nl, R, nre in itertools.product((2, 4, 6, 8), (1, 2, 4), (0.2, 0.3, 0.5, 0.66, 0.75, 0.92),
                                            (156, 1200, 5000)):
        G = nre * Qm * Nl
        A = int(calculate_tb_size(target_coderate=R, num_coded_bits=G, modulation_order=Qm,
                                  num_layers=Nl, verbose=False)[0])
        if A > 60000:
            continue
        try:
            enc = TBEncoder(target_tb_size=A, num_coded_bits=G, target_coderate=R, num_bits_per_symbol=Qm,
                            num_layers=Nl, n_rnti=RNTI, n_id=NID, channel_type="PDSCH", device="cpu")
        except ValueError:          # code rate that Sionna does not support
            skipped += 1
            continue
        tb = rng.integers(0, 2, A, dtype=np.uint8)
        ref = enc(torch.tensor(tb[None].astype(np.float32))).numpy().reshape(-1).astype(np.uint8)
        b = CRC.for_tb(A).attach(tb)
        got, i = chain(b, Segmentation.select_base_graph(A, R), G, Qm, Nl)
        n += 1; bits += G
        key = (f"BG{i.bg}", "C=1" if i.C == 1 else "C=2" if i.C == 2 else "C>=3")
        groups[key] = groups.get(key, 0) + 1
        if np.array_equal(got, ref):
            same += 1
            m = Mapper("qam", Qm, device="cpu")(torch.tensor(ref[None].astype(np.float32))).numpy().reshape(-1)
            sym_err = max(sym_err, float(np.abs(Modulation(Qm).map(got) - m).max()))
            continue
        alt = Segmentation.select_base_graph(b.size, b.size / G)
        if alt != i.bg and np.array_equal(chain(b, alt, G, Qm, Nl)[0], ref):
            bg_rule += 1
        else:
            fail += 1; print("MISMATCH", dict(A=A, G=G, Qm=Qm, Nl=Nl, R=R))
    print(f"{n} configurations, {bits} coded bits, {skipped} skipped (rate not supported by Sionna)")
    print(f"identical: {same}   base graph rule differs: {bg_rule}   unexplained mismatch: {fail}")
    print(f"largest QAM symbol difference: {sym_err:.1e}\n{groups}")
    return fail


if __name__ == "__main__":
    sys.exit(bool(main()))
