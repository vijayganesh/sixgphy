"""cocotb 2.x testbench: verifies crc24a_axis RTL against sixgphy hex vectors with AXI-Stream stalls."""
import os
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from sixgphy import HexVectors


@cocotb.test()
async def test_crc_hex_vectors_with_stalls(dut):
    """Hold tvalid+tdata until tready, check tlast on every word, report file/line/bit on mismatch."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    vec_dir = os.environ.get("VEC_DIR", ".")
    in_file = os.path.join(vec_dir, "B00_TB_tx.hex")
    exp_file = os.path.join(vec_dir, "B01_CRC_tx.hex")

    hv = HexVectors(word_width=8, bit_order="msb")
    in_bytes = hv.pack(hv.load(in_file))
    exp_bytes = hv.pack(hv.load(exp_file))

    rng = np.random.default_rng(7)
    in_idx, out_idx = 0, 0
    holding = False

    while out_idx < len(exp_bytes):
        dut.m_axis_tready.value = int(rng.integers(0, 3) != 0)
        if in_idx < len(in_bytes):
            if not holding:
                if int(rng.integers(0, 3) != 0):
                    dut.s_axis_tvalid.value = 1
                    dut.s_axis_tdata.value = int(in_bytes[in_idx])
                    dut.s_axis_tlast.value = 1 if in_idx == len(in_bytes) - 1 else 0
                    holding = True
                else:
                    dut.s_axis_tvalid.value = 0
                    dut.s_axis_tlast.value = 0
        else:
            dut.s_axis_tvalid.value = 0
            dut.s_axis_tlast.value = 0

        await RisingEdge(dut.clk)
        if dut.s_axis_tvalid.value == 1 and dut.s_axis_tready.value == 1:
            in_idx += 1
            holding = False

        if dut.m_axis_tvalid.value == 1 and dut.m_axis_tready.value == 1:
            got = int(dut.m_axis_tdata.value)
            exp = int(exp_bytes[out_idx])
            if got != exp:
                diff = got ^ exp
                bit_pos = next(7 - b for b in range(7, -1, -1) if (diff >> b) & 1)
                raise AssertionError(
                    f"FAIL file={exp_file} line={out_idx + 1} bit={bit_pos} got=0x{got:02x} exp=0x{exp:02x}"
                )
            exp_last = 1 if out_idx == len(exp_bytes) - 1 else 0
            got_last = int(dut.m_axis_tlast.value)
            if got_last != exp_last:
                raise AssertionError(
                    f"FAIL file={exp_file} line={out_idx + 1} bit=0 tlast got={got_last} exp={exp_last}"
                )
            out_idx += 1
