# `rtl_chain` — 6-Stage Verilog TX Chain & Bug Visibility Study

Chain: `CRC -> Filler Insertion -> LDPC Encoder -> Rate Matching -> Bit Interleaver -> Scrambler`

## Commands

```bash
# Step 3: Run 24 clean cases (BG1/BG2, rv 0..3, Qm 2/4/6/8, +/-filler, +/-stall)
python rtl_chain/run_chain.py

# Step 4: Run programmatic RTL mutant study (180 mutants, parallel)
python rtl_chain/run_mutants.py --jobs 8
```
