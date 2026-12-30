// scramble_axis.v -- 3GPP TS 38.211 5.2.1 Gold-sequence scrambler (NC = 1600)
`timescale 1ns/1ps

module scramble_axis #(
    parameter [30:0] C_INIT = 31'd0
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
    localparam [1:0] ST_INIT = 2'd0, ST_DATA = 2'd1;

    reg [1:0]  state;
    reg [30:0] x1, x2;
    reg [5:0]  init_cnt;  // 50 cycles * 32 bits = 1600-bit advance

    wire out_ready = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = (state == ST_DATA) && out_ready;

    // Advance LFSRs by N_STEP bits and return the first N_STEP Gold bits (MSB-first in byte)
    function [30:0] step_x1;
        input [30:0] cur;
        input integer n_steps;
        integer i;
        reg [30:0] r;
        reg nx;
        begin
            r = cur;
            for (i = 0; i < n_steps; i = i + 1) begin
                nx = r[3] ^ r[0];
                r = {nx, r[30:1]};
            end
            step_x1 = r;
        end
    endfunction

    function [30:0] step_x2;
        input [30:0] cur;
        input integer n_steps;
        integer i;
        reg [30:0] r;
        reg nx;
        begin
            r = cur;
            for (i = 0; i < n_steps; i = i + 1) begin
                nx = r[3] ^ r[2] ^ r[1] ^ r[0];
                r = {nx, r[30:1]};
            end
            step_x2 = r;
        end
    endfunction

    function [7:0] gold_byte;
        input [30:0] cur_x1;
        input [30:0] cur_x2;
        integer i;
        reg [30:0] r1, r2;
        begin
            r1 = cur_x1;
            r2 = cur_x2;
            for (i = 0; i < 8; i = i + 1) begin
                gold_byte[7 - i] = r1[0] ^ r2[0];
                r1 = {r1[3] ^ r1[0], r1[30:1]};
                r2 = {r2[3] ^ r2[2] ^ r2[1] ^ r2[0], r2[30:1]};
            end
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_INIT;
            x1            <= 31'h00000001;
            x2            <= C_INIT;
            init_cnt      <= 6'd0;
            m_axis_tdata  <= 8'h00;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
        end else begin
            if (out_ready) begin
                m_axis_tvalid <= 1'b0;
                m_axis_tlast  <= 1'b0;
            end

            if (state == ST_INIT) begin
                x1 <= step_x1(x1, 32);
                x2 <= step_x2(x2, 32);
                if (init_cnt == 6'd49) begin
                    state    <= ST_DATA;
                    init_cnt <= 6'd0;
                end else begin
                    init_cnt <= init_cnt + 6'd1;
                end
            end else if (out_ready && s_axis_tvalid) begin
                m_axis_tdata  <= s_axis_tdata ^ gold_byte(x1, x2);
                m_axis_tvalid <= 1'b1;
                if (s_axis_tlast) begin
                    m_axis_tlast <= 1'b1;
                    state        <= ST_INIT;
                    x1           <= 31'h00000001;
                    x2           <= C_INIT;
                    init_cnt     <= 6'd0;
                end else begin
                    x1 <= step_x1(x1, 8);
                    x2 <= step_x2(x2, 8);
                end
            end
        end
    end
endmodule
