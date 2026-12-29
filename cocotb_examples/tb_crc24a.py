"""cocotb testbench template: verifies an AXI-Stream CRC24A RTL DUT against sixgphy.CRC.

DUT ports expected:
  clk, rst_n,
  s_axis_tdata (8-bit or 1-bit), s_axis_tvalid, s_axis_tready, s_axis_tlast,
  m_axis_tdata, m_axis_tvalid, m_axis_tready, m_axis_tlast
"""
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from sixgphy import CRC


@cocotb.test()
async def test_crc24a_against_sixgphy(dut):
    """Drive random transport blocks into RTL DUT and compare bit-for-bit with sixgphy."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    # Reset
    dut.rst_n.value = 0
    dut.s_axis_tvalid.value = 0
    dut.s_axis_tlast.value = 0
    dut.m_axis_tready.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)

    rng = np.random.default_rng(42)
    crc_ref = CRC("24A")

    for trial in range(5):
        n_bytes = 16
        tx_bytes = rng.integers(0, 256, n_bytes, dtype=np.uint8)
        tx_bits = np.unpackbits(tx_bytes)
        expected_bits = crc_ref.attach(tx_bits)
        expected_bytes = np.packbits(expected_bits)

        # Drive AXI-Stream input (1 byte/cycle)
        for i, byte_val in enumerate(tx_bytes):
            dut.s_axis_tdata.value = int(byte_val)
            dut.s_axis_tvalid.value = 1
            dut.s_axis_tlast.value = 1 if i == n_bytes - 1 else 0
            while True:
                await RisingEdge(dut.clk)
                if dut.s_axis_tready.value == 1:
                    break
        dut.s_axis_tvalid.value = 0
        dut.s_axis_tlast.value = 0

        # Capture AXI-Stream output
        rx_bytes = []
        while True:
            await RisingEdge(dut.clk)
            if dut.m_axis_tvalid.value == 1 and dut.m_axis_tready.value == 1:
                rx_bytes.append(int(dut.m_axis_tdata.value))
                if dut.m_axis_tlast.value == 1:
                    break

        assert np.array_equal(np.array(rx_bytes, dtype=np.uint8), expected_bytes), (
            f"Trial {trial} mismatch: RTL={rx_bytes} vs sixgphy={expected_bytes.tolist()}"
        )
