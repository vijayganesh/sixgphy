"""HexVectors -- $readmemh hex vector writer, reader, and mismatch locator for RTL verification.

Supports arbitrary positive bus word_width (using Python arbitrary-precision integers)
and bit order ("msb": first bit in MSB of first word; "lsb": first bit in LSB of first word).
Zero-pads the last word, optionally writes <stage>_null.hex filler masks, and provides
load() and first_mismatch() for bit-level RTL/golden comparison.
"""
from __future__ import annotations
import os
import numpy as np


class HexVectors:
    def __init__(self, word_width: int = 8, bit_order: str = "msb"):
        if word_width <= 0:
            raise ValueError(f"word_width must be positive, got {word_width}")
        if bit_order not in ("msb", "lsb"):
            raise ValueError(f"bit_order must be 'msb' or 'lsb', got {bit_order!r}")
        self.word_width = int(word_width)
        self.bit_order = bit_order
        self.hex_digits = (self.word_width + 3) // 4

    def pack(self, bits: np.ndarray) -> list[int]:
        """Pack 1-D uint8 0/1 bit array into arbitrary-precision Python ints (zero-padded at tail)."""
        arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
        if arr.size == 0:
            return []
        pad = (-arr.size) % self.word_width
        if pad:
            arr = np.concatenate([arr, np.zeros(pad, dtype=np.uint8)])
        rows = arr.reshape(-1, self.word_width)
        w = self.word_width
        out: list[int] = []
        if self.bit_order == "msb":
            for row in rows:
                val = 0
                for b in row:
                    val = (val << 1) | int(b)
                out.append(val)
        else:
            for row in rows:
                val = 0
                for i in range(w - 1, -1, -1):
                    val = (val << 1) | int(row[i])
                out.append(val)
        return out

    def unpack(self, words: list[int] | np.ndarray, n_bits: int | None = None) -> np.ndarray:
        """Unpack integer bus words into 1-D uint8 0/1 bit array (trimmed to n_bits)."""
        w_list = [int(x) for x in words]
        if not w_list:
            return np.empty(0, dtype=np.uint8)
        w = self.word_width
        bits = np.empty(len(w_list) * w, dtype=np.uint8)
        if self.bit_order == "msb":
            for idx, val in enumerate(w_list):
                base = idx * w
                for i in range(w):
                    bits[base + i] = (val >> (w - 1 - i)) & 1
        else:
            for idx, val in enumerate(w_list):
                base = idx * w
                for i in range(w):
                    bits[base + i] = (val >> i) & 1
        return bits[:n_bits] if n_bits is not None else bits

    def save(self, path: str, bits: np.ndarray, filler_mask: np.ndarray | None = None) -> dict:
        """Write bits to $readmemh hex file (and optional <stem>_null.hex). Returns counts."""
        arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
        if filler_mask is not None:
            fm = np.asarray(filler_mask, dtype=np.uint8).reshape(-1)
            if fm.shape != arr.shape:
                raise ValueError(f"filler_mask shape {fm.shape} != bits shape {arr.shape}")
            arr = np.where(fm != 0, np.uint8(0), arr)
        words = self.pack(arr)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fmt = f"{{:0{self.hex_digits}x}}\n"
        with open(path, "w") as f:
            for val in words:
                f.write(fmt.format(val))

        null_path = None
        if filler_mask is not None:
            stem, ext = os.path.splitext(path)
            null_path = f"{stem}_null{ext or '.hex'}"
            null_words = self.pack(fm)
            with open(null_path, "w") as f:
                for val in null_words:
                    f.write(fmt.format(val))

        return {
            "path": path,
            "null_path": null_path,
            "n_bits": int(arr.size),
            "n_words": len(words),
            "word_width": self.word_width,
            "bit_order": self.bit_order,
        }

    def save_signed(self, path: str, vals: np.ndarray, width: int | None = None) -> dict:
        """Write signed integer array as two's complement $readmemh hex (one value per line)."""
        w = self.word_width if width is None else int(width)
        digits = (w + 3) // 4
        mask = (1 << w) - 1
        arr = np.asarray(vals, dtype=np.int64).reshape(-1)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fmt = f"{{:0{digits}x}}\n"
        with open(path, "w") as f:
            for v in arr:
                f.write(fmt.format(int(v) & mask))
        return {"path": path, "n_words": int(arr.size), "word_width": w}

    def load(self, path: str, n_bits: int | None = None) -> np.ndarray:
        """Read $readmemh hex file and unpack into 1-D uint8 0/1 bit array."""
        words: list[int] = []
        with open(path, "r") as f:
            for line in f:
                s = line.split("//")[0].strip()
                if s:
                    words.append(int(s, 16))
        return self.unpack(words, n_bits=n_bits)

    def first_mismatch(self, path_a: str, path_b: str, n_bits: int | None = None) -> dict | None:
        """Compare two hex files bit-by-bit. Returns None if equal, else {word_idx, bit_in_word, bit_idx, a, b}."""
        bits_a = self.load(path_a, n_bits=n_bits)
        bits_b = self.load(path_b, n_bits=n_bits)
        n = min(bits_a.size, bits_b.size)
        diff = np.where(bits_a[:n] != bits_b[:n])[0]
        if diff.size > 0:
            idx = int(diff[0])
            return {
                "bit_idx": idx,
                "word_idx": idx // self.word_width,
                "bit_in_word": idx % self.word_width,
                "a": int(bits_a[idx]),
                "b": int(bits_b[idx]),
            }
        if bits_a.size != bits_b.size:
            return {
                "bit_idx": n,
                "word_idx": n // self.word_width,
                "bit_in_word": n % self.word_width,
                "a": int(bits_a.size),
                "b": int(bits_b.size),
            }
        return None
