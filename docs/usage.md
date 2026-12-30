# `sixgphy` Usage Guide

Bit-true Python golden reference library for 6G physical-layer baseband blocks, built on a 3GPP 5G NR (`TS 38.211` / `TS 38.212`) baseline with 6G-open parameters exposed per block.

Each PHY block is an independent class with fixed data types so every block can be instantiated, unit-tested, and verified against RTL/DSP test vectors in isolation or chained into full channels (PDSCH, PUSCH, PDCCH, PBCH, PUCCH).

---

## 1. Conventions & Data Types

| Signal Type | Python Type | Ordering & Sign Convention |
| :--- | :--- | :--- |
| **Hard bits** | `np.ndarray` (`dtype=np.uint8`) | Values `0` or `1`, MSB-first (`a_0, a_1, ...` per 3GPP spec) |
| **Soft values (LLRs)** | `np.ndarray` (`dtype=np.float64`) | $\text{LLR}(b) = \ln \frac{P(b=0)}{P(b=1)}$: **`> 0` means bit `0`**, **`< 0` means bit `1`**, `0.0` means punctured/erased, `+inf` means known filler `0` |

---

## 2. Quick Start: Full PDSCH Bit Chain (TX + Soft RX Recovery)

```mermaid
flowchart LR
    TB["Transport Block\na (A bits)"] --> B01["B01: CRC\nattach()"]
    B01 -->|"b (B bits)"| B02["B02: Segmentation\nsegment()"]
    B02 -->|"C x K bits"| B03["B03: LDPC\nencode()"]
    B03 -->|"C x N bits"| B04["B04: RateMatching\nmatch_cbs()"]
    B04 -->|"C x E_r bits"| B05["B05: BitInterleaver\ninterleave_cbs()"]
    B05 -->|"C x E_r bits"| B06["B06: Concatenation\nconcat()"]
    B06 --> CW["Codeword\ng (G bits)"]
```

Run from the repository root (or with `PYTHONPATH=$SIXGPHY_PATH`):

```python
import numpy as np
from sixgphy import (
    CRC, Segmentation, LDPC, RateMatching, BitInterleaver, Concatenation
)

# --- Channel parameters ---
A = 8456          # Transport Block Size (TBS) in bits
G = 15000         # Available channel bits on PDSCH
Qm = 6            # Modulation order: 6 = 64QAM (2=QPSK, 4=16QAM, 8=256QAM)
Nl = 2            # Number of MIMO layers
rv = 0            # HARQ Redundancy Version (0..3)
R = A / G         # Target code rate

# --- Instantiate blocks ---
b01_crc = CRC.for_tb(A)
b02_seg = Segmentation.from_tb(A, R)

# Generate random transport block (uint8 0/1)
tb = np.random.default_rng(0).integers(0, 2, A, dtype=np.uint8)

# B01 + B02: Attach TB CRC and segment into code blocks
b = b01_crc.attach(tb)
cbs, info = b02_seg.segment(b)
# info -> SegInfo(bg=1, B=8480, C=2, L=24, Kp=4264, Kb=22, Zc=208, iLS=6, K=4576, F=312)

b03_ldpc = LDPC.from_seg(info)
b04_rm = RateMatching.from_seg(info)
e_list = RateMatching.cb_output_lengths(G, info.C, Qm, Nl)
b05_bi = BitInterleaver(Qm)
b06_cat = Concatenation(e_list)

# --- TX Chain ---
d_cbs = b03_ldpc.encode(cbs)                  # C blocks of N = 66*Zc (BG1) or 50*Zc (BG2) bits
e_cbs = b04_rm.match_cbs(d_cbs, e_list, rv)   # C blocks of E_r rate-matched bits (filler pruned)
f_cbs = b05_bi.interleave_cbs(e_cbs)          # C blocks of E_r QAM-interleaved bits
g = b06_cat.concat(f_cbs)                     # 1-D uint8 codeword of length sum(e_list) <= G

# --- RX Soft Chain (up to LDPC decoder input) ---
g_llr = (1.0 - 2.0 * g.astype(np.float64)) * 8.0   # Mock demapper soft LLRs (+8 for 0, -8 for 1)
rx_f_llr = b06_cat.deconcat(g_llr)                 # Split into C LLR blocks
rx_e_llr = b05_bi.deinterleave_cbs(rx_f_llr)       # Inverse QAM bit deinterleaver
rx_d_llr = b04_rm.recover_cbs(rx_e_llr, rv=rv)     # Circular buffer LLR accumulation (+inf at filler)

# Full Nb*Zc LLR buffer ready for LDPC Belief Propagation / Min-Sum decoder (first 2*Zc = 0.0)
decoder_input_llr = [b04_rm.prepend_punctured(llr) for llr in rx_d_llr]
```

---

## 3. Block-by-Block API Reference

### B01 — `CRC` (`CRC.py`)
Implements **TS 38.212 clause 5.1** (all 6 NR polynomials) plus DCI 24-ones prefix and 16-bit RNTI parity masking (**clause 7.3.2**).

- **Constructors:**
  - `CRC(poly, dci_prefix=False, rnti=None)` — `poly` in `{"24A", "24B", "24C", "16", "11", "6"}`
  - `CRC.for_tb(tbs)` — `CRC16` for `tbs <= 3824`, `CRC24A` for `tbs > 3824`
  - `CRC.for_code_block()` — `CRC24B`
  - `CRC.for_pbch()` — `CRC24C`
  - `CRC.for_dci(rnti)` — `CRC24C` with 24-ones prefix + 16-bit RNTI mask
  - `CRC.for_uci(a)` — `None` (`a < 12`), `CRC6` (`12 <= a <= 19`), `CRC11` (`a >= 20`)
- **Methods:**
  - `attach(bits) -> np.ndarray` (`uint8`, length `A + L`)
  - `check(bits_with_crc) -> tuple[np.ndarray, bool]` (`(payload, crc_ok)`)
  - `parity(bits) -> np.ndarray` (`uint8`, length `L`)

```python
from sixgphy import CRC
import numpy as np

crc_dci = CRC.for_dci(rnti=0x4601)
tx = crc_dci.attach(np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8))
payload, ok = crc_dci.check(tx)  # ok == True
```

---

### B02 — `Segmentation` (`Segmentation.py`)
Implements **TS 38.212 clauses 5.2.2, 6.2.2, 7.2.2**: LDPC base graph selection, code block segmentation, per-CB `CRC24B` attachment (when `C > 1`), lifting size $Z_c$ selection (Table 5.3.2-1), and `<NULL>` filler insertion (carried as `0` at indices `K'..K-1`).

- **Constructors:**
  - `Segmentation(bg)` — `bg` in `{1, 2}`
  - `Segmentation.from_tb(A, R)` — selects `bg` from TBS `A` (without TB CRC) and code rate `R`
- **Methods:**
  - `Segmentation.select_base_graph(A, R) -> int`
  - `params(B) -> SegInfo` — returns `SegInfo(bg, B, C, L, Kp, Kb, Zc, iLS, K, F)` for TB+CRC length `B`
  - `segment(b) -> tuple[list[np.ndarray], SegInfo]` — TX: returns `C` code blocks of length `K`
  - `desegment(cbs, info) -> tuple[np.ndarray, list[bool]]` — RX: strips filler, checks per-CB `CRC24B` when `C > 1`, returns `(b_hat, cb_crc_oks)`

```python
from sixgphy import CRC, Segmentation
import numpy as np

tb_plus_crc = CRC.for_tb(10000).attach(np.zeros(10000, dtype=np.uint8))
seg = Segmentation.from_tb(A=10000, R=0.75)
cbs, info = seg.segment(tb_plus_crc)
rx_b, cb_oks = seg.desegment(cbs, info)  # all(cb_oks) == True
```

---

### B03 — `LDPC` (`LDPC.py`)
Implements **TS 38.212 clause 5.3.2** (Tables 5.3.2-2 and 5.3.2-3): quasi-cyclic LDPC encoding across all 51 NR lifting sizes ($Z_c \in [2, 384]$, sets $i_{LS} \in 0..7$) for Base Graph 1 ($46 \times 68$, $K = 22 Z_c$, $N = 66 Z_c$) and Base Graph 2 ($42 \times 52$, $K = 10 Z_c$, $N = 50 Z_c$).

- **Constructors:**
  - `LDPC(bg, Zc)`
  - `LDPC.from_seg(info)`
- **Methods:**
  - `encode(c) -> np.ndarray | list[np.ndarray]` — TX: encodes `(K,)`, `(C, K)`, or `list[np.ndarray]`; punctures first $2 Z_c$ systematic columns, returning $N = (N_b - 2) Z_c$ `uint8` bits per CB
  - `encode_full(c) -> np.ndarray` — returns unpunctured codeword $[u, w]$ of length $N_b Z_c$
  - `syndrome(codeword_full) -> np.ndarray` — sparse cyclic-shift parity check $H c^T \bmod 2$ (`0` iff valid codeword)
  - `parity_check_matrix() -> np.ndarray` — dense binary $H$ of shape $(M_b Z_c, N_b Z_c)$
  - `LDPC.base_graph(bg, iLS) -> np.ndarray` — unlifted shift matrix $V$ (`-1` for zero blocks)

```python
from sixgphy import LDPC
import numpy as np

ldpc = LDPC(bg=1, Zc=104)          # K = 2288, N = 6864, N_full = 7072
u = np.zeros(ldpc.K, dtype=np.uint8); u[0] = 1
d = ldpc.encode(u)                 # shape: (6864,)
cw_full = ldpc.encode_full(u)      # shape: (7072,)
assert not ldpc.syndrome(cw_full).any()
```

---

### B04 — `RateMatching` (`RateMatching.py`)
Implements **TS 38.212 clause 5.4.2.1**: circular buffer $N_{cb} = \min(N, N_{ref})$ with optional Limited Buffer Rate Matching (LBRM), HARQ Redundancy Version start offsets $k_0$ (`rv` $\in \{0, 1, 2, 3\}$, Table 5.4.2.1-2), filler-bit pruning, and RX soft LLR accumulation.

- **Constructors:**
  - `RateMatching(bg, Zc, Kp, K, N_ref=None)`
  - `RateMatching.from_seg(info, tbs_lbrm=None)`
- **Methods:**
  - `RateMatching.cb_output_lengths(G, C, Qm, Nl=1) -> list[int]` — computes $E_0 \dots E_{C-1}$
  - `k0(rv) -> int` — circular-buffer start index for `rv` $\in 0..3$
  - `match(d, E, rv=0) -> np.ndarray` / `match_cbs(cbs, E_list, rv=0) -> list[np.ndarray]` — TX bit selection
  - `recover(e_llr, rv=0, filler_llr=np.inf) -> np.ndarray` / `recover_cbs(...)` — RX soft LLR rate recovery (sums repeated bit LLRs, assigns `+inf` to filler positions and `0.0` to unvisited positions)
  - `prepend_punctured(d_llr) -> np.ndarray` — prepends $2 Z_c$ `0.0` LLRs to form full $N_b Z_c$ LDPC decoder input

---

### B05 — `BitInterleaver` (`BitInterleaver.py`)
Implements **TS 38.212 clause 5.4.2.2**: per-CB rectangular row-write / column-read QAM bit interleaving.

- **Constructor:** `BitInterleaver(Qm)` — `Qm` in `{1, 2, 4, 6, 8, 10, 12}` ($\pi/2$-BPSK through 1024QAM, plus 6G-open 4096QAM `Qm=12`)
- **Methods:**
  - `interleave(e) -> np.ndarray` / `interleave_cbs(cbs) -> list[np.ndarray]` (TX `uint8`)
  - `deinterleave(f_llr) -> np.ndarray` / `deinterleave_cbs(cbs_llr) -> list[np.ndarray]` (RX `float64`)

---

### B06 — `Concatenation` (`Concatenation.py`)
Implements **TS 38.212 clause 5.5**: code block concatenation and RX per-CB LLR demultiplexing.

- **Constructor:** `Concatenation(E_list)` — sequence of positive per-CB rate-matched bit lengths `[E_0, ..., E_{C-1}]`
- **Methods:**
  - `concat(cbs) -> np.ndarray` — TX: joins `C` blocks into 1-D `uint8` array of length `sum(E_list)`
  - `deconcat(g_llr) -> list[np.ndarray]` — RX: splits 1-D `float64` LLR vector (length `>= sum(E_list)`) into `C` blocks of lengths `E_0..E_{C-1}`

---

### B07–B11 — Polar & Control Channels (`PDCCH`, `PBCH`, `PUCCH`)
- **`PolarInterleaver(K, enable=True)`** (`PolarInterleaver.py`, **38.212 5.3.1.1**): `interleave(c)` / `deinterleave(c_prime)`.
- **`Polar(K, E, n_max=9)`** (`Polar.py`, **38.212 5.3.1**): `encode(c)` ($O(N \log N)$ butterfly) / `decode(llr, L=8, crc=None)` (LLR min-sum SCL).
- **`PolarRateMatching(K, E, N)`** (`PolarRateMatching.py`, **38.212 5.4.1**): 32-sub-block interleaver + repetition/puncturing/shortening `match(d)` / `recover(e_llr)`.
- **`SmallBlockCode(K, E)`** (`SmallBlockCode.py`, **38.212 5.3.3**): `1..11` UCI bits (repetition, simplex, `(32, K)` Reed-Muller) `encode(c)` / `decode(e_llr)` (exact ML).
- **`PBCHInterleaver()`** (`PBCHInterleaver.py`, **38.212 7.1.1**): 32-bit PBCH payload `interleave(a)` / `deinterleave(a_bar)`.

---

### B12–B13 — Scrambling & Modulation
- **`Scrambling(c_init)` / `Scrambling.for_pdsch(n_rnti, n_id, q=0)`** (`Scrambling.py`, **38.211 5.2.1, 7.3.1.1**): `scramble(bits)` / `descramble(llr)`.
- **`Modulation(Qm)`** (`Modulation.py`, **38.211 5.1**, `Qm` $\in \{1, 2, 4, 6, 8\}$): `map(bits) -> complex128` / `demap(syms, noise_var=1.0, method="maxlog"|"exact") -> float64`.

---

### B14–B20 — MIMO, OFDM, HARQ, UCI & VLSI/AFE
- **`LayerMapping(n_layers, n_cw=1)`** (`LayerMapping.py`, **38.211 7.3.1.3**): `map(cws)` / `demap(layers)`.
- **`TransformPrecoding(m_sc)`** (`TransformPrecoding.py`, **38.211 6.3.1.4**): DFT-s-OFDM `precode(x)` / `deprecode(y)`.
- **`Precoding(W)`** (`Precoding.py`, **38.211 7.3.1.4, 6.3.1.5**): `precode(x)` / `equalize(y, H=None, noise_var=0.0, method="mmse"|"zf")`.
- **`ReferenceSignals(n_id=0, n_scid=0)`** (`ReferenceSignals.py`, **38.211 7.4.1**): `dmrs(length, slot=0, sym=2)`.
- **`REMapping(n_ports, n_sc, n_sym, dmrs_syms=(2,))`** (`REMapping.py`, **38.211 7.3.1.5**): `map(data, dmrs=None)` / `demap(grid)`.
- **`HARQ(N, C=1)`** (`HARQ.py`, **38.212 5.4.2**): `combine(rx_d_llr)` / `combine_cbs(rx_d_llrs)` / `reset()`.
- **`UCIMultiplexing(G_total, G_ack=0, G_csi1=0, Qm=2, Nl=1)`** (`UCIMultiplexing.py`, **38.212 6.2.7**): `multiplex(g_ulsch, g_ack, g_csi1)` / `demultiplex(g_llr)`.
- **`MIMOConfig.from_layers(n_layers, n_ports=None, tpmi=0)`** (`MIMOConfig.py`): builds `.layer_mapper()`, `.precoder()`, `.re_mapper(...)`.
- **`OFDM(n_sc, n_fft=256, cp_len=18)`** (`OFDM.py`, **38.211 5.3.1**): `modulate(grid)` / `demodulate(iq)`.
- **`FixedPoint(bits=8, frac_bits=3)`** (`FixedPoint.py`): `quantize_int(llr)` / `dequantize(q_llr)` / `quantize(llr)`.
- **`AnalogFrontEnd(...)`** (`AnalogFrontEnd.py`): `pass_through(tx_iq)` (PA Rapp, I/Q imbalance, CFO, phase noise, AWGN, ADC) / `compensate_cfo(rx_iq)`.
- **`PipelineRunner()`** (`PipelineRunner.py`): `run_pdsch(...)` + `tap(name, tx, rx)` + `export_vectors(out_dir)` (multi-CB `.hex`, `_null.hex` filler masks, signed LLRs, packed `{I,Q}` hex, optional `.csv`, `manifest.json`).
- **`HexVectors(word_width=8, bit_order="msb")`** (`HexVectors.py`): `pack()`, `unpack()`, `save()`, `save_signed()`, `load()`, `first_mismatch()`.

---

## 5. `cocotb` RTL Verification Example

`sixgphy` can be imported directly inside `cocotb` testbenches to drive and check AXI-Stream RTL IPs in real time (see `cocotb_examples/tb_crc24a.py` and `cocotb_examples/Makefile`):

```python
import numpy as np
import cocotb
from sixgphy import CRC

crc_ref = CRC("24A")
tx_bytes = np.random.default_rng(42).integers(0, 256, 16, dtype=np.uint8)
expected_bytes = np.packbits(crc_ref.attach(np.unpackbits(tx_bytes)))
# Drive tx_bytes into s_axis_tdata and assert m_axis_tdata == expected_bytes
```

Run with Verilator or Icarus Verilog:

```bash
cd cocotb_examples
make SIM=verilator
```

---

## 6. Integration Checklist

- **CRC API:** Use `CRC.for_tb()`, `CRC.for_code_block()`, `.attach()`, `.check()`, and `.parity()`.
- **Filler Bits (`<NULL>`):** `Segmentation.segment()` writes filler bits as `0` (`uint8`), and `LDPC.encode()` expects `0`/`1` only. If integrating with an external block using `255` (`0xFF`) for `<NULL>`, map `np.where(cb == 255, 0, cb)` before `LDPC.encode()`.
- **Bit Ordering:** All hard bit arrays are `np.uint8` (`0`/`1`), MSB-first (`a_0, a_1, ...`).
- **LLR Sign Convention:** `> 0` = bit `0`, `< 0` = bit `1`, `0.0` = punctured/erased, `+inf` = known filler `0` (`q_max` in `FixedPoint`).

---

## 4. Running Tests

Every block has a dedicated test suite under `sixgphy/tests/`:

```bash
# Run full suite (all blocks) from sixgphy/
PYTHONPATH=. pytest tests -v

# Run a single block's tests in isolation
PYTHONPATH=. pytest tests/test_LDPC.py -v
PYTHONPATH=. pytest tests/test_RateMatching.py -v
```
