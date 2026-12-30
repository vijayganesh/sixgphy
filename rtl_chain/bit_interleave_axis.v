// bit_interleave_axis.v -- 3GPP TS 38.212 5.4.2.2 QAM-order bit interleaver
`timescale 1ns/1ps

module bit_interleave_axis #(
    parameter integer E_BYTES = 32,
    parameter integer QM      = 4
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
    localparam integer E_BITS = E_BYTES * 8;
    localparam integer COLS   = E_BITS / QM;
    localparam [0:0] ST_RX = 1'b0, ST_TX = 1'b1;

    reg        state;
    reg [7:0]  buf_mem [0:E_BYTES-1];
    reg [15:0] byte_cnt;
    integer    k, bit_idx, row_i, col_j, src_idx;

    wire out_ready = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = (state == ST_RX);

    reg [7:0] tx_byte;
    always @(*) begin
        tx_byte = 8'h00;
        for (k = 0; k < 8; k = k + 1) begin
            bit_idx = byte_cnt * 8 + k;
            row_i   = bit_idx % QM;
            col_j   = bit_idx / QM;
            src_idx = row_i * COLS + col_j;
            tx_byte[7 - k] = buf_mem[src_idx >> 3][7 - (src_idx & 7)];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_RX;
            byte_cnt      <= 16'd0;
            m_axis_tdata  <= 8'h00;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
        end else begin
            if (out_ready) begin
                m_axis_tvalid <= 1'b0;
                m_axis_tlast  <= 1'b0;
            end

            if (state == ST_RX) begin
                if (s_axis_tvalid && s_axis_tready) begin
                    buf_mem[byte_cnt] <= s_axis_tdata;
                    if (s_axis_tlast || byte_cnt == E_BYTES - 1) begin
                        state    <= ST_TX;
                        byte_cnt <= 16'd0;
                    end else begin
                        byte_cnt <= byte_cnt + 16'd1;
                    end
                end
            end else if (out_ready) begin
                m_axis_tdata  <= tx_byte;
                m_axis_tvalid <= 1'b1;
                if (byte_cnt == E_BYTES - 1) begin
                    m_axis_tlast <= 1'b1;
                    state        <= ST_RX;
                    byte_cnt     <= 16'd0;
                end else begin
                    byte_cnt <= byte_cnt + 16'd1;
                end
            end
        end
    end
endmodule
