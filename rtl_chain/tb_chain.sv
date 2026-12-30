// tb_chain.sv -- 6-stage AXI-Stream observer testbench for Icarus Verilog 12
`timescale 1ns/1ps

module tb_chain;
    parameter integer POLY_SEL  = 1;
    parameter integer BG        = 2;
    parameter integer ZC        = 16;
    parameter integer KP        = 160;
    parameter integer K         = 160;
    parameter integer E         = 256;
    parameter integer RV        = 0;
    parameter integer QM        = 4;
    parameter [30:0]  C_INIT    = 31'd0;
    parameter integer PA        = 0;
    parameter integer PB        = 0;
    parameter integer N_EDGES   = 155;
    parameter         ROM_FILE  = "ldpc_rom.hex";

    parameter integer A_BYTES   = 18;
    parameter integer CRC_BYTES = 20;
    parameter integer FIL_BYTES = 20;
    parameter integer LDPC_BYTES = 100;
    parameter integer RM_BYTES  = 32;
    parameter integer N_PKTS    = 3;

    localparam integer TOT_IN   = A_BYTES    * N_PKTS;
    localparam integer TOT_CRC  = CRC_BYTES  * N_PKTS;
    localparam integer TOT_FIL  = FIL_BYTES  * N_PKTS;
    localparam integer TOT_LDPC = LDPC_BYTES * N_PKTS;
    localparam integer TOT_RM   = RM_BYTES   * N_PKTS;

    reg        clk = 0;
    reg        rst_n = 0;
    reg  [7:0] s_axis_tdata = 0;
    reg        s_axis_tvalid = 0;
    wire       s_axis_tready;
    reg        s_axis_tlast = 0;
    wire [7:0] m_axis_tdata;
    wire       m_axis_tvalid;
    reg        m_axis_tready = 1;
    wire       m_axis_tlast;

    wire [7:0] tap_crc_tdata, tap_fil_tdata, tap_ldpc_tdata, tap_rm_tdata, tap_int_tdata;
    wire       tap_crc_tvalid, tap_crc_tready, tap_crc_tlast;
    wire       tap_fil_tvalid, tap_fil_tready, tap_fil_tlast;
    wire       tap_ldpc_tvalid, tap_ldpc_tready, tap_ldpc_tlast;
    wire       tap_rm_tvalid, tap_rm_tready, tap_rm_tlast;
    wire       tap_int_tvalid, tap_int_tready, tap_int_tlast;

    always #5 clk = ~clk;

    tx_chain #(
        .POLY_SEL(POLY_SEL), .BG(BG), .ZC(ZC), .KP(KP), .K(K), .E(E),
        .RV(RV), .QM(QM), .C_INIT(C_INIT), .PA(PA), .PB(PB),
        .N_EDGES(N_EDGES), .ROM_FILE(ROM_FILE)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast),
        .tap_crc_tdata(tap_crc_tdata),   .tap_crc_tvalid(tap_crc_tvalid),   .tap_crc_tready(tap_crc_tready),   .tap_crc_tlast(tap_crc_tlast),
        .tap_fil_tdata(tap_fil_tdata),   .tap_fil_tvalid(tap_fil_tvalid),   .tap_fil_tready(tap_fil_tready),   .tap_fil_tlast(tap_fil_tlast),
        .tap_ldpc_tdata(tap_ldpc_tdata), .tap_ldpc_tvalid(tap_ldpc_tvalid), .tap_ldpc_tready(tap_ldpc_tready), .tap_ldpc_tlast(tap_ldpc_tlast),
        .tap_rm_tdata(tap_rm_tdata),     .tap_rm_tvalid(tap_rm_tvalid),     .tap_rm_tready(tap_rm_tready),     .tap_rm_tlast(tap_rm_tlast),
        .tap_int_tdata(tap_int_tdata),   .tap_int_tvalid(tap_int_tvalid),   .tap_int_tready(tap_int_tready),   .tap_int_tlast(tap_int_tlast)
    );

    reg [7:0] mem_in   [0:TOT_IN-1];
    reg [7:0] mem_crc  [0:TOT_CRC-1];
    reg [7:0] mem_fil  [0:TOT_FIL-1];
    reg [7:0] mem_ldpc [0:TOT_LDPC-1];
    reg [7:0] mem_rm   [0:TOT_RM-1];
    reg [7:0] mem_int  [0:TOT_RM-1];
    reg [7:0] mem_scr  [0:TOT_RM-1];

    reg [1023:0] vec_dir;
    integer stall_en, seed, cyc, in_idx, b;
    integer cnt_crc, cnt_fil, cnt_ldpc, cnt_rm, cnt_int, cnt_scr;
    integer fw_crc, fw_fil, fw_ldpc, fw_rm, fw_int, fw_scr;
    integer fb_crc, fb_fil, fb_ldpc, fb_rm, fb_int, fb_scr;
    integer fc_crc, fc_fil, fc_ldpc, fc_rm, fc_int, fc_scr;

    function integer first_diff_bit;
        input [7:0] got;
        input [7:0] exp;
        reg [7:0] d;
        integer i;
        begin
            d = got ^ exp;
            first_diff_bit = -1;
            for (i = 7; i >= 0; i = i - 1)
                if (d[i] && first_diff_bit == -1)
                    first_diff_bit = 7 - i;
        end
    endfunction

    initial begin
        if (!$value$plusargs("VEC_DIR=%s", vec_dir)) vec_dir = ".";
        if (!$value$plusargs("STALL=%d", stall_en))  stall_en = 0;
        if (!$value$plusargs("SEED=%d", seed))       seed = 42;

        $readmemh({vec_dir, "/in.hex"},  mem_in);
        $readmemh({vec_dir, "/crc.hex"}, mem_crc);
        $readmemh({vec_dir, "/fil.hex"}, mem_fil);
        $readmemh({vec_dir, "/ldpc.hex"}, mem_ldpc);
        $readmemh({vec_dir, "/rm.hex"},  mem_rm);
        $readmemh({vec_dir, "/int.hex"}, mem_int);
        $readmemh({vec_dir, "/scr.hex"}, mem_scr);

        cnt_crc = 0; cnt_fil = 0; cnt_ldpc = 0; cnt_rm = 0; cnt_int = 0; cnt_scr = 0;
        fw_crc = -1; fw_fil = -1; fw_ldpc = -1; fw_rm = -1; fw_int = -1; fw_scr = -1;
        fb_crc = -1; fb_fil = -1; fb_ldpc = -1; fb_rm = -1; fb_int = -1; fb_scr = -1;
        fc_crc = -1; fc_fil = -1; fc_ldpc = -1; fc_rm = -1; fc_int = -1; fc_scr = -1;
        in_idx = 0;
        cyc = 0;

        rst_n <= 0;
        s_axis_tvalid <= 0;
        s_axis_tlast <= 0;
        m_axis_tready <= 1;
        repeat (4) @(posedge clk);
        rst_n <= 1;

        while (cnt_scr < TOT_RM && cyc < (TOT_LDPC * 30 + 2000)) begin
            @(posedge clk);
            cyc = cyc + 1;

            // Nonblocking stimulus drive (no clock race)
            if (stall_en) begin
                m_axis_tready <= ($urandom(seed) % 3) != 0;
                if (s_axis_tvalid && s_axis_tready) begin
                    if (in_idx + 1 < TOT_IN) begin
                        in_idx = in_idx + 1;
                        if (($urandom(seed) % 3) != 0) begin
                            s_axis_tvalid <= 1;
                            s_axis_tdata  <= mem_in[in_idx];
                            s_axis_tlast  <= ((in_idx % A_BYTES) == A_BYTES - 1);
                        end else begin
                            s_axis_tvalid <= 0;
                            s_axis_tlast  <= 0;
                        end
                    end else begin
                        in_idx = in_idx + 1;
                        s_axis_tvalid <= 0;
                        s_axis_tlast  <= 0;
                    end
                end else if (!s_axis_tvalid && in_idx < TOT_IN) begin
                    if (($urandom(seed) % 3) != 0) begin
                        s_axis_tvalid <= 1;
                        s_axis_tdata  <= mem_in[in_idx];
                        s_axis_tlast  <= ((in_idx % A_BYTES) == A_BYTES - 1);
                    end
                end
            end else begin
                m_axis_tready <= 1;
                if (s_axis_tvalid && s_axis_tready) begin
                    if (in_idx + 1 < TOT_IN) begin
                        in_idx = in_idx + 1;
                        s_axis_tvalid <= 1;
                        s_axis_tdata  <= mem_in[in_idx];
                        s_axis_tlast  <= ((in_idx % A_BYTES) == A_BYTES - 1);
                    end else begin
                        in_idx = in_idx + 1;
                        s_axis_tvalid <= 0;
                        s_axis_tlast  <= 0;
                    end
                end else if (!s_axis_tvalid && in_idx < TOT_IN) begin
                    s_axis_tvalid <= 1;
                    s_axis_tdata  <= mem_in[in_idx];
                    s_axis_tlast  <= ((in_idx % A_BYTES) == A_BYTES - 1);
                end
            end

            // Observe all 6 stages
            if (tap_crc_tvalid && tap_crc_tready) begin
                if (cnt_crc < TOT_CRC && fw_crc == -1 && tap_crc_tdata !== mem_crc[cnt_crc]) begin
                    fw_crc = cnt_crc; fb_crc = first_diff_bit(tap_crc_tdata, mem_crc[cnt_crc]); fc_crc = cyc;
                end
                cnt_crc = cnt_crc + 1;
            end
            if (tap_fil_tvalid && tap_fil_tready) begin
                if (cnt_fil < TOT_FIL && fw_fil == -1 && tap_fil_tdata !== mem_fil[cnt_fil]) begin
                    fw_fil = cnt_fil; fb_fil = first_diff_bit(tap_fil_tdata, mem_fil[cnt_fil]); fc_fil = cyc;
                end
                cnt_fil = cnt_fil + 1;
            end
            if (tap_ldpc_tvalid && tap_ldpc_tready) begin
                if (cnt_ldpc < TOT_LDPC && fw_ldpc == -1 && tap_ldpc_tdata !== mem_ldpc[cnt_ldpc]) begin
                    fw_ldpc = cnt_ldpc; fb_ldpc = first_diff_bit(tap_ldpc_tdata, mem_ldpc[cnt_ldpc]); fc_ldpc = cyc;
                end
                cnt_ldpc = cnt_ldpc + 1;
            end
            if (tap_rm_tvalid && tap_rm_tready) begin
                if (cnt_rm < TOT_RM && fw_rm == -1 && tap_rm_tdata !== mem_rm[cnt_rm]) begin
                    fw_rm = cnt_rm; fb_rm = first_diff_bit(tap_rm_tdata, mem_rm[cnt_rm]); fc_rm = cyc;
                end
                cnt_rm = cnt_rm + 1;
            end
            if (tap_int_tvalid && tap_int_tready) begin
                if (cnt_int < TOT_RM && fw_int == -1 && tap_int_tdata !== mem_int[cnt_int]) begin
                    fw_int = cnt_int; fb_int = first_diff_bit(tap_int_tdata, mem_int[cnt_int]); fc_int = cyc;
                end
                cnt_int = cnt_int + 1;
            end
            if (m_axis_tvalid && m_axis_tready) begin
                if (cnt_scr < TOT_RM && fw_scr == -1 && m_axis_tdata !== mem_scr[cnt_scr]) begin
                    fw_scr = cnt_scr; fb_scr = first_diff_bit(m_axis_tdata, mem_scr[cnt_scr]); fc_scr = cyc;
                end
                cnt_scr = cnt_scr + 1;
            end
        end

        $display("STAGE CRC %s words=%0d/%0d first_word=%0d first_bit=%0d first_cycle=%0d",
                 (cnt_crc == TOT_CRC && fw_crc == -1) ? "PASS" : "FAIL", cnt_crc, TOT_CRC, fw_crc, fb_crc, fc_crc);
        $display("STAGE FIL %s words=%0d/%0d first_word=%0d first_bit=%0d first_cycle=%0d",
                 (cnt_fil == TOT_FIL && fw_fil == -1) ? "PASS" : "FAIL", cnt_fil, TOT_FIL, fw_fil, fb_fil, fc_fil);
        $display("STAGE LDPC %s words=%0d/%0d first_word=%0d first_bit=%0d first_cycle=%0d",
                 (cnt_ldpc == TOT_LDPC && fw_ldpc == -1) ? "PASS" : "FAIL", cnt_ldpc, TOT_LDPC, fw_ldpc, fb_ldpc, fc_ldpc);
        $display("STAGE RM %s words=%0d/%0d first_word=%0d first_bit=%0d first_cycle=%0d",
                 (cnt_rm == TOT_RM && fw_rm == -1) ? "PASS" : "FAIL", cnt_rm, TOT_RM, fw_rm, fb_rm, fc_rm);
        $display("STAGE INT %s words=%0d/%0d first_word=%0d first_bit=%0d first_cycle=%0d",
                 (cnt_int == TOT_RM && fw_int == -1) ? "PASS" : "FAIL", cnt_int, TOT_RM, fw_int, fb_int, fc_int);
        $display("STAGE SCR %s words=%0d/%0d first_word=%0d first_bit=%0d first_cycle=%0d",
                 (cnt_scr == TOT_RM && fw_scr == -1) ? "PASS" : "FAIL", cnt_scr, TOT_RM, fw_scr, fb_scr, fc_scr);
        $finish;
    end
endmodule
