# `sixgphy`

Bit-true Python reference library for 6G physical-layer baseband processing blocks (3GPP TS 38.211 / TS 38.212 baseline with 6G-open parameters).

See **[docs/usage.md](docs/usage.md)** for full API documentation, data-type conventions, and end-to-end PDSCH TX/RX examples.

## Implemented Blocks

| ID | Class | File | Spec Clause | Tests |
| :--- | :--- | :--- | :--- | :--- |
| B01 | `CRC` | `CRC.py` | TS 38.212 5.1, 7.3.2 | `tests/test_CRC.py` |
| B02 | `Segmentation` | `Segmentation.py` | TS 38.212 5.2.2, 6.2.2, 7.2.2 | `tests/test_Segmentation.py` |
| B03 | `LDPC` (encoder) | `LDPC.py` | TS 38.212 5.3.2 | `tests/test_LDPC.py` |
| B04 | `RateMatching` | `RateMatching.py` | TS 38.212 5.4.2.1 | `tests/test_RateMatching.py` |
| B05 | `BitInterleaver` | `BitInterleaver.py` | TS 38.212 5.4.2.2 | `tests/test_BitInterleaver.py` |
| B06 | `Concatenation` | `Concatenation.py` | TS 38.212 5.5 | `tests/test_Concatenation.py` |

## Run Tests

```bash
PYTHONPATH=. pytest tests -v
```
