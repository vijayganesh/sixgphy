"""cocotb testbench: verifies crc24a_axis RTL against sixgphy hex vectors with random valid/ready stalls."""
import os
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from sixgphy import HexVectors


@cocotb.test()
async def test_crc_hex_vectors_with_stalls(dut):
    """Read B00_TB_tx.hex and B01_CRC_tx.hex, drive with random valid/ready stalls, check bit-for-bit."""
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
    hv = HexVectors(word_width=8, bit_order="msb")
    in_bits = hv.load(os.path.join(vec_dir, "B00_TB_tx.hex"))
    exp_bits = hv.load(os.path.join(vec_dir, "B01_CRC_tx.hex"))
    in_bytes = hv.pack(in_bits)
    exp_bytes = hv.pack(exp_bits)

    rng = np.random.default_rng(7)
    in_idx, rx_bytes = 0, []
    while len(rx_bytes) < len(exp_bytes):
        dut.m_axis_tready.value = int(rng.integers(0, 3) != 0)
        if in_idx < len(in_bytes):
            v = int(rng.integers(0, 3) != 0)
            dut.s_axis_tvalid.value = v
            dut.s_axis_tdata.value = int(in_bytes[in_idx])
            dut.s_axis_tlast.value = 1 if in_idx == len(in_bytes) - 1 else 0
        else:
            dut.s_axis_tvalid.value = 0
            dut.s_axis_tlast.value = 0

        await RisingEdge(dut.clk)
        if dut.s_axis_tvalid.value == 1 and dut.s_axis_tready.value == 1:
            in_idx += 1
        if dut.m_axis_tvalid.value == 1 and dut.m_axis_tready.value == 1:
            rx_bytes.append(int(dut.m_axis_tdata.value))

    assert np.array_equal(np.array(rx_bytes, dtype=np.uint64), exp_bytes), (
        f"Mismatch: got {rx_bytes[:8]} vs exp {exp_bytes[:8].tolist()}"
    )
