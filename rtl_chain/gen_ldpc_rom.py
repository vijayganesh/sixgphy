"""gen_ldpc_rom.py -- Generate LDPC base-graph ROM hex files directly from LDPC.py tables."""
from __future__ import annotations
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from LDPC import LDPC


def write_ldpc_rom(bg: int, zc: int, out_path: str) -> dict:
    """Write ROM hex file of (row[5:0], col[6:0], shift[8:0]) 24-bit words for (bg, zc)."""
    ldpc = LDPC(bg, zc)
    edges = []
    # Only include edges with col < Kb + 4 (extension diagonal col == Kb + r is implicit)
    for r in range(ldpc.Mb):
        for col, pij in ldpc._all_rows[r]:
            if col < ldpc.Kb + 4:
                word = ((r & 0x3F) << 16) | ((col & 0x7F) << 9) | (pij & 0x1FF)
                edges.append(word)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        for w in edges:
            f.write(f"{w:06x}\n")

    return {
        "rom_path": out_path,
        "n_edges": len(edges),
        "pa": ldpc._pa,
        "pb": ldpc._pb,
    }
