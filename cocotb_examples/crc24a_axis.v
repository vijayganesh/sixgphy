// crc24a_axis.v -- 8-bit AXI-Stream CRC attach IP (CRC16, CRC24A, CRC24B)
// Supports 9 `ifdef BUG_* switches for RTL verification benchmarking.
`timescale 1ns/1ps

module crc24a_axis #(
    parameter integer POLY_SEL = 1  // 0: CRC16 (2B), 1: CRC24A (3B), 2: CRC24B (3B)
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] s_axis_tdata,
    input  wire       s_axis_tvalid,
    output wire       s_axis_tready,
    input  wire       s_axis_tlast,
    output reg  [7:0] m_axis_tdata,
    output reg        m_axis_tvalid,
    input  wire       m_axis_tready,
    output reg        m_axis_tlast
);
    localparam integer CRC_BYTES = (POLY_SEL == 0) ? 2 : 3;
    localparam [23:0] POLY = (POLY_SEL == 0) ? 24'h001021 :
                             (POLY_SEL == 1) ? 24'h864CFB : 24'h800063;
`ifdef BUG_WRONG_POLY
    localparam [23:0] EFF_POLY = POLY ^ 24'h000001;
`elsif BUG_CRC24B_POLY
    localparam [23:0] EFF_POLY = (POLY_SEL == 2) ? (POLY ^ 24'h000001) : POLY;
`else
    localparam [23:0] EFF_POLY = POLY;
`endif

    localparam [1:0] ST_DATA = 2'd0, ST_CRC = 2'd1;
    reg [1:0]  state;
    reg [23:0] lfsr;
    reg [1:0]  crc_cnt;

    wire out_ready = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = (state == ST_DATA) && out_ready;

    function [23:0] crc_step_byte;
        input [23:0] cur;
        input [7:0]  din;
        integer i;
        reg [23:0] r;
        reg        fb;
        reg        b;
        begin
            r = cur;
            for (i = 0; i < 8; i = i + 1) begin
`ifdef BUG_LSB_FIRST
                b = din[i];
`else
                b = din[7 - i];
`endif
`ifdef BUG_OFF_BY_ONE
                if (i == 7) b = 1'b0;
`endif
                if (POLY_SEL == 0) begin
                    fb = r[15] ^ b;
                    r[15:0] = {r[14:0], 1'b0} ^ (fb ? EFF_POLY[15:0] : 16'h0);
                end else begin
                    fb = r[23] ^ b;
                    r = {r[22:0], 1'b0} ^ (fb ? EFF_POLY : 24'h0);
                end
            end
            crc_step_byte = r;
        end
    endfunction

    wire [23:0] next_lfsr = crc_step_byte(lfsr, s_axis_tdata);

    function [7:0] get_crc_byte;
        input [23:0] r;
        input [1:0]  idx;
        reg [7:0]    raw;
        begin
            if (POLY_SEL == 0) begin
`ifdef BUG_SWAP_PARITY
                raw = (idx == 2'd0) ? r[7:0] : r[15:8];
`else
                raw = (idx == 2'd0) ? r[15:8] : r[7:0];
`endif
            end else begin
`ifdef BUG_SWAP_PARITY
                raw = (idx == 2'd0) ? r[7:0] : (idx == 2'd1) ? r[15:8] : r[23:16];
`else
                raw = (idx == 2'd0) ? r[23:16] : (idx == 2'd1) ? r[15:8] : r[7:0];
`endif
            end
`ifdef BUG_INVERT_CRC
            get_crc_byte = ~raw;
`else
            get_crc_byte = raw;
`endif
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_DATA;
            lfsr          <= 24'h0;
            crc_cnt       <= 2'd0;
            m_axis_tdata  <= 8'h0;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
        end else begin
`ifdef BUG_HOLD_STALL
            if (!m_axis_tready && m_axis_tvalid)
                m_axis_tvalid <= 1'b0;
`endif
`ifdef BUG_STALL_CORRUPT
            if (state == ST_DATA && s_axis_tvalid && !s_axis_tready)
                lfsr <= next_lfsr;
`endif
            if (out_ready) begin
                m_axis_tvalid <= 1'b0;
                m_axis_tlast  <= 1'b0;

                if (state == ST_DATA) begin
                    if (s_axis_tvalid) begin
                        m_axis_tdata  <= s_axis_tdata;
                        m_axis_tvalid <= 1'b1;
                        lfsr          <= next_lfsr;
                        if (s_axis_tlast) begin
                            state   <= ST_CRC;
                            crc_cnt <= 2'd0;
                        end
                    end
                end else begin
                    m_axis_tdata  <= get_crc_byte(lfsr, crc_cnt);
                    m_axis_tvalid <= 1'b1;
                    if (crc_cnt == CRC_BYTES - 1) begin
`ifdef BUG_DROP_LAST
                        m_axis_tlast <= 1'b0;
`else
                        m_axis_tlast <= 1'b1;
`endif
                        state <= ST_DATA;
`ifndef BUG_NO_RESET
                        lfsr  <= 24'h0;
`endif
                    end else begin
                        crc_cnt <= crc_cnt + 2'd1;
                    end
                end
            end
        end
    end
endmodule
