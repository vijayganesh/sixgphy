// rate_match_axis.v -- 3GPP TS 38.212 5.4.2.1 circular-buffer rate matching
`timescale 1ns/1ps

module rate_match_axis #(
    parameter integer BG      = 2,
    parameter integer ZC      = 16,
    parameter integer KP      = 160,
    parameter integer K       = 160,
    parameter integer E_BYTES = 32,
    parameter integer RV      = 0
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
    localparam integer NCOLS   = (BG == 1) ? 66 : 50;
    localparam integer N_BITS  = NCOLS * ZC;
    localparam integer N_BYTES = N_BITS / 8;
    localparam integer F_START = KP - 2 * ZC;
    localparam integer F_END   = K  - 2 * ZC;
    localparam integer K0      = (BG == 1) ?
        ((RV == 0) ? 0 : (RV == 1) ? 17*ZC : (RV == 2) ? 33*ZC : 56*ZC) :
        ((RV == 0) ? 0 : (RV == 1) ? 13*ZC : (RV == 2) ? 25*ZC : 43*ZC);

    localparam [1:0] ST_RX = 2'd0, ST_TX = 2'd1;

    reg [1:0]  state;
    reg [7:0]  d_mem [0:N_BYTES-1];
    reg [15:0] byte_cnt;
    reg [15:0] ptr;
    reg [2:0]  bit_cnt;
    reg [7:0]  out_shift;

    wire out_ready = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = (state == ST_RX);

    wire is_filler = (ptr >= F_START) && (ptr < F_END);
    wire cur_bit   = d_mem[ptr >> 3][7 - (ptr & 16'd7)];
    wire [15:0] next_ptr = (ptr == N_BITS - 1) ? 16'd0 : (ptr + 16'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_RX;
            byte_cnt      <= 16'd0;
            ptr           <= K0[15:0];
            bit_cnt       <= 3'd0;
            out_shift     <= 8'h00;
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
                    d_mem[byte_cnt] <= s_axis_tdata;
                    if (s_axis_tlast || byte_cnt == N_BYTES - 1) begin
                        state    <= ST_TX;
                        byte_cnt <= 16'd0;
                        ptr      <= K0[15:0];
                        bit_cnt  <= 3'd0;
                    end else begin
                        byte_cnt <= byte_cnt + 16'd1;
                    end
                end
            end else begin
                if (!is_filler) begin
                    if (bit_cnt == 3'd7) begin
                        if (out_ready) begin
                            m_axis_tdata  <= {out_shift[7:1], cur_bit};
                            m_axis_tvalid <= 1'b1;
                            ptr           <= next_ptr;
                            bit_cnt       <= 3'd0;
                            if (byte_cnt == E_BYTES - 1) begin
                                m_axis_tlast <= 1'b1;
                                state        <= ST_RX;
                                byte_cnt     <= 16'd0;
                            end else begin
                                byte_cnt <= byte_cnt + 16'd1;
                            end
                        end
                    end else begin
                        out_shift[7 - bit_cnt] <= cur_bit;
                        bit_cnt                <= bit_cnt + 3'd1;
                        ptr                    <= next_ptr;
                    end
                end else begin
                    ptr <= next_ptr;
                end
            end
        end
    end
endmodule
