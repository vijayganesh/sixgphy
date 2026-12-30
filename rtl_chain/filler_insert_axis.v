// filler_insert_axis.v -- Inserts (K - K')/8 zero filler bytes after K'/8 payload bytes
`timescale 1ns/1ps

module filler_insert_axis #(
    parameter integer KP_BYTES = 10,
    parameter integer K_BYTES  = 10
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
    localparam integer F_BYTES = K_BYTES - KP_BYTES;
    localparam [0:0] ST_DATA = 1'b0, ST_FILL = 1'b1;

    reg        state;
    reg [15:0] cnt;

    wire out_ready = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = (state == ST_DATA) && out_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_DATA;
            cnt           <= 16'd0;
            m_axis_tdata  <= 8'h00;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
        end else if (out_ready) begin
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;

            if (state == ST_DATA) begin
                if (s_axis_tvalid) begin
                    m_axis_tdata  <= s_axis_tdata;
                    m_axis_tvalid <= 1'b1;
                    if (s_axis_tlast || (cnt == KP_BYTES - 1)) begin
                        if (F_BYTES > 0) begin
                            state <= ST_FILL;
                            cnt   <= 16'd0;
                        end else begin
                            m_axis_tlast <= 1'b1;
                            cnt          <= 16'd0;
                        end
                    end else begin
                        cnt <= cnt + 16'd1;
                    end
                end
            end else begin
                m_axis_tdata  <= 8'h00;
                m_axis_tvalid <= 1'b1;
                if (cnt == F_BYTES - 1) begin
                    m_axis_tlast <= 1'b1;
                    state        <= ST_DATA;
                    cnt          <= 16'd0;
                end else begin
                    cnt <= cnt + 16'd1;
                end
            end
        end
    end
endmodule
