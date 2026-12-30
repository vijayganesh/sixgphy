# `sixgphy`

Bit-true Python reference library for 6G physical-layer baseband processing blocks (3GPP TS 38.211 / TS 38.212 baseline with 6G-open parameters), designed for VLSI/RTL hardware verification.

See **[docs/usage.md](docs/usage.md)** for full API documentation, data-type conventions, and per-block TX/RX examples.

## Install

```bash
pip install sixgphy
```

## Implemented Blocks

| ID | Class | File | Spec Clause | Tests |
| :--- | :--- | :--- | :--- | :--- |
| B01 | `CRC` | `CRC.py` | TS 38.212 5.1, 7.3.2 | `tests/test_CRC.py` |
| B02 | `Segmentation` | `Segmentation.py` | TS 38.212 5.2.2, 6.2.2, 7.2.2 | `tests/test_Segmentation.py` |
| B03 | `LDPC` | `LDPC.py` | TS 38.212 5.3.2 | `tests/test_LDPC.py` |
| B04 | `RateMatching` | `RateMatching.py` | TS 38.212 5.4.2.1 | `tests/test_RateMatching.py` |
| B05 | `BitInterleaver` | `BitInterleaver.py` | TS 38.212 5.4.2.2 | `tests/test_BitInterleaver.py` |
| B06 | `Concatenation` | `Concatenation.py` | TS 38.212 5.5 | `tests/test_Concatenation.py` |
| B07 | `PolarInterleaver` | `PolarInterleaver.py` | TS 38.212 5.3.1.1 | `tests/test_PolarInterleaver.py` |
| B08 | `Polar` | `Polar.py` | TS 38.212 5.3.1 | `tests/test_Polar.py` |
| B09 | `PolarRateMatching` | `PolarRateMatching.py` | TS 38.212 5.4.1 | `tests/test_PolarRateMatching.py` |
| B10 | `SmallBlockCode` | `SmallBlockCode.py` | TS 38.212 5.3.3 | `tests/test_SmallBlockCode.py` |
| B11 | `PBCHInterleaver` | `PBCHInterleaver.py` | TS 38.212 7.1.1 | `tests/test_PBCHInterleaver.py` |
| B12 | `Scrambling` | `Scrambling.py` | TS 38.211 5.2.1, 7.3.1.1 | `tests/test_Scrambling.py` |
| B13 | `Modulation` | `Modulation.py` | TS 38.211 5.1 | `tests/test_Modulation.py` |
| B14 | `LayerMapping` | `LayerMapping.py` | TS 38.211 7.3.1.3, 6.3.1.3 | `tests/test_LayerMapping.py` |
| B15 | `TransformPrecoding` | `TransformPrecoding.py` | TS 38.211 6.3.1.4 | `tests/test_TransformPrecoding.py` |
| B16 | `Precoding` | `Precoding.py` | TS 38.211 7.3.1.4, 6.3.1.5 | `tests/test_Precoding.py` |
| B17 | `ReferenceSignals` | `ReferenceSignals.py` | TS 38.211 7.4.1 | `tests/test_ReferenceSignals.py` |
| B18 | `REMapping` | `REMapping.py` | TS 38.211 7.3.1.5 | `tests/test_REMapping.py` |
| B19 | `HARQ` | `HARQ.py` | TS 38.212 5.4.2 (RX) | `tests/test_HARQ.py` |
| B20 | `UCIMultiplexing` | `UCIMultiplexing.py` | TS 38.212 6.2.7 | `tests/test_UCIMultiplexing.py` |
| — | `MIMOConfig` | `MIMOConfig.py` | TS 38.211 6.3.1.5, 7.3.1.4 | `tests/test_MIMOConfig.py` |
| — | `OFDM` | `OFDM.py` | TS 38.211 5.3.1 | `tests/test_OFDM.py` |
| — | `FixedPoint` | `FixedPoint.py` | Plan Rule 2 (`int8` LLR) | `tests/test_OFDM.py` |
| — | `AnalogFrontEnd` | `AnalogFrontEnd.py` | RF/AFE Impairments | `tests/test_AnalogFrontEnd.py` |
| — | `HexVectors` | `HexVectors.py` | `$readmemh` Hex I/O | `tests/test_HexVectors.py` |
| — | `PipelineRunner` | `PipelineRunner.py` | VLSI Stage Taps & Hex/CSV | `tests/test_PipelineRunner.py` |

## Run Tests

```bash
PYTHONPATH=. pytest tests -v
```

## RTL Verification & Cross-Checks

```bash
# 1. Generate 140-case hex vector sweep + coverage report
python sweep_vectors.py --out sweep_out

# 2. Run 10-bug RTL injection suite (Icarus Verilog)
python cocotb_examples/run_bug_suite.py

# 3. Run cocotb 2.x AXI-Stream test (auto-detects POLY_SEL from manifest.json)
VEC_DIR="$PWD/sweep_out/case_000_BG1_Zc15_C1_F18" make -C cocotb_examples clean all

# 4. Run Sionna independent cross-checks (requires sionna-no-rt)
python sionna_check.py --sweep-dir sweep_out
python sionna_chain_check.py
```
