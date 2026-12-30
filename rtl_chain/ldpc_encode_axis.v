// ldpc_encode_axis.v -- Zc-wide QC-LDPC encoder, 1 base-graph ROM entry per clock cycle
`timescale 1ns/1ps

module ldpc_encode_axis #(
    parameter integer BG       = 2,
    parameter integer ZC       = 16,
    parameter integer PA       = 0,
    parameter integer PB       = 0,
    parameter integer N_EDGES  = 155,
    parameter         ROM_FILE = "ldpc_rom.hex"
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
    localparam integer KB      = (BG == 1) ? 22 : 10;
    localparam integer MB      = (BG == 1) ? 46 : 42;
    localparam integer K_BITS  = KB * ZC;
    localparam integer K_BYTES = K_BITS / 8;
    localparam integer N_BITS  = (KB - 2 + MB) * ZC;
    localparam integer N_BYTES = N_BITS / 8;

    localparam [2:0] ST_RX   = 3'd0,
                     ST_CORE = 3'd1,
                     ST_SOLV = 3'd2,
                     ST_EXT  = 3'd3,
                     ST_TX   = 3'd4;

    reg [2:0]  state;
    reg [23:0] rom_mem [0:N_EDGES-1];
    initial $readmemh(ROM_FILE, rom_mem);

    reg [ZC-1:0] u_blk [0:KB-1];
    reg [ZC-1:0] w_blk [0:MB-1];
    reg [ZC-1:0] lam   [0:3];

    reg [15:0] byte_cnt;
    reg [15:0] edge_idx;
    integer    k;

    wire out_ready = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = (state == ST_RX);

    // Cyclic left-shift of Zc-bit vector (bit 0 = first bit in block)
    function [ZC-1:0] rot_shift;
        input [ZC-1:0] vec;
        input [8:0]    sh;
        integer idx;
        reg [ZC-1:0] res;
        begin
            for (idx = 0; idx < ZC; idx = idx + 1)
                res[idx] = vec[(idx + sh) % ZC];
            rot_shift = res;
        end
    endfunction

    function [ZC-1:0] rot_right;
        input [ZC-1:0] vec;
        input [8:0]    sh;
        integer idx;
        reg [ZC-1:0] res;
        begin
            for (idx = 0; idx < ZC; idx = idx + 1)
                res[(idx + sh) % ZC] = vec[idx];
            rot_right = res;
        end
    endfunction

    wire [23:0] cur_edge  = rom_mem[edge_idx];
    wire [5:0]  e_row     = cur_edge[21:16];
    wire [6:0]  e_col     = cur_edge[15:9];
    wire [8:0]  e_shift   = cur_edge[8:0];
    wire [ZC-1:0] src_vec = (e_col < KB) ? u_blk[e_col] : w_blk[e_col - KB];
    wire [ZC-1:0] shifted = rot_shift(src_vec, e_shift);

    // Output byte assembly from u_blk[2..KB-1] then w_blk[0..MB-1]
    reg [7:0] tx_byte;
    integer   bit_pos, blk_i, off_i;
    always @(*) begin
        tx_byte = 8'h00;
        for (bit_pos = 0; bit_pos < 8; bit_pos = bit_pos + 1) begin
            // bit 0 is MSB (tx_byte[7])
            if ((byte_cnt * 8 + bit_pos) < (KB - 2) * ZC) begin
                blk_i = 2 + (byte_cnt * 8 + bit_pos) / ZC;
                off_i = (byte_cnt * 8 + bit_pos) % ZC;
                tx_byte[7 - bit_pos] = u_blk[blk_i][off_i];
            end else begin
                blk_i = ((byte_cnt * 8 + bit_pos) - (KB - 2) * ZC) / ZC;
                off_i = ((byte_cnt * 8 + bit_pos) - (KB - 2) * ZC) % ZC;
                tx_byte[7 - bit_pos] = w_blk[blk_i][off_i];
            end
        end
    end

    reg [ZC-1:0] s_all, w0_tmp, pa_w0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_RX;
            byte_cnt      <= 16'd0;
            edge_idx      <= 16'd0;
            m_axis_tdata  <= 8'h00;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
            for (k = 0; k < 4; k = k + 1) lam[k] <= {ZC{1'b0}};
            for (k = 0; k < MB; k = k + 1) w_blk[k] <= {ZC{1'b0}};
        end else begin
            if (out_ready) begin
                m_axis_tvalid <= 1'b0;
                m_axis_tlast  <= 1'b0;
            end

            case (state)
                ST_RX: begin
                    if (s_axis_tvalid && s_axis_tready) begin
                        for (k = 0; k < 8; k = k + 1) begin
                            u_blk[(byte_cnt * 8 + k) / ZC][(byte_cnt * 8 + k) % ZC] <= s_axis_tdata[7 - k];
                        end
                        if (s_axis_tlast || byte_cnt == K_BYTES - 1) begin
                            state    <= ST_CORE;
                            edge_idx <= 16'd0;
                            byte_cnt <= 16'd0;
                            for (k = 0; k < 4; k = k + 1) lam[k] <= {ZC{1'b0}};
                            for (k = 0; k < MB; k = k + 1) w_blk[k] <= {ZC{1'b0}};
                        end else begin
                            byte_cnt <= byte_cnt + 16'd1;
                        end
                    end
                end

                ST_CORE: begin
                    if (e_row < 6'd4) begin
                        if (e_col < KB)
                            lam[e_row[1:0]] <= lam[e_row[1:0]] ^ shifted;
                        if (edge_idx == N_EDGES - 1) begin
                            state <= ST_SOLV;
                        end else begin
                            edge_idx <= edge_idx + 16'd1;
                        end
                    end else begin
                        state <= ST_SOLV;
                    end
                end

                ST_SOLV: begin
                    s_all  = lam[0] ^ lam[1] ^ lam[2] ^ lam[3];
                    w0_tmp = rot_right(s_all, PB[8:0]);
                    pa_w0  = rot_shift(w0_tmp, PA[8:0]);
                    w_blk[0] <= w0_tmp;
                    w_blk[1] <= lam[0] ^ pa_w0;
                    w_blk[3] <= lam[3] ^ pa_w0;
                    if (BG == 1)
                        w_blk[2] <= lam[2] ^ (lam[3] ^ pa_w0);
                    else
                        w_blk[2] <= lam[1] ^ (lam[0] ^ pa_w0);

                    if (edge_idx < N_EDGES && e_row >= 6'd4)
                        state <= ST_EXT;
                    else begin
                        state    <= ST_TX;
                        byte_cnt <= 16'd0;
                    end
                end

                ST_EXT: begin
                    w_blk[e_row] <= w_blk[e_row] ^ shifted;
                    if (edge_idx == N_EDGES - 1) begin
                        state    <= ST_TX;
                        byte_cnt <= 16'd0;
                    end else begin
                        edge_idx <= edge_idx + 16'd1;
                    end
                end

                ST_TX: begin
                    if (out_ready) begin
                        m_axis_tdata  <= tx_byte;
                        m_axis_tvalid <= 1'b1;
                        if (byte_cnt == N_BYTES - 1) begin
                            m_axis_tlast <= 1'b1;
                            state        <= ST_RX;
                            byte_cnt     <= 16'd0;
                        end else begin
                            byte_cnt <= byte_cnt + 16'd1;
                        end
                    end
                end
            endcase
        end
    end
endmodule
