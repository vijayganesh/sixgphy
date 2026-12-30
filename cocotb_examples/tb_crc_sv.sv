// tb_crc_sv.sv -- Plain SystemVerilog testbench using $readmemh for Icarus Verilog
`timescale 1ns/1ps

module tb_crc_sv;
    parameter integer POLY_SEL   = 1;
    parameter integer IN_WORDS   = 64;
    parameter integer OUT_WORDS  = 67;
    parameter integer STALL_EN   = 0;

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

    reg [7:0] in_mem  [0:IN_WORDS-1];
    reg [7:0] exp_mem [0:OUT_WORDS-1];
    reg [1023:0] in_file;
    reg [1023:0] exp_file;

    always #5 clk = ~clk;

    crc24a_axis #(.POLY_SEL(POLY_SEL)) dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast)
    );

    integer in_idx, out_idx, cycles, seed, b;
    reg [7:0] diff;

    initial begin
        if (!$value$plusargs("IN_FILE=%s", in_file))   in_file  = "B00_TB_tx.hex";
        if (!$value$plusargs("EXP_FILE=%s", exp_file)) exp_file = "B01_CRC_tx.hex";
        seed = 42;
        $readmemh(in_file, in_mem);
        $readmemh(exp_file, exp_mem);

        rst_n = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        in_idx = 0;
        out_idx = 0;
        cycles = 0;

        while (out_idx < OUT_WORDS && cycles < (OUT_WORDS * 20 + 200)) begin
            @(negedge clk);
            if (STALL_EN) begin
                m_axis_tready = ($urandom(seed) % 3) != 0;
                if (in_idx < IN_WORDS) begin
                    s_axis_tvalid = ($urandom(seed) % 3) != 0;
                    s_axis_tdata  = in_mem[in_idx];
                    s_axis_tlast  = (in_idx == IN_WORDS - 1);
                end else begin
                    s_axis_tvalid = 0;
                    s_axis_tlast  = 0;
                end
            end else begin
                m_axis_tready = 1;
                if (in_idx < IN_WORDS) begin
                    s_axis_tvalid = 1;
                    s_axis_tdata  = in_mem[in_idx];
                    s_axis_tlast  = (in_idx == IN_WORDS - 1);
                end else begin
                    s_axis_tvalid = 0;
                    s_axis_tlast  = 0;
                end
            end

            @(posedge clk);
            if (s_axis_tvalid && s_axis_tready)
                in_idx = in_idx + 1;

            if (m_axis_tvalid && m_axis_tready) begin
                if (m_axis_tdata !== exp_mem[out_idx]) begin
                    diff = m_axis_tdata ^ exp_mem[out_idx];
                    for (b = 7; b >= 0; b = b - 1) begin
                        if (diff[b]) begin
                            $display("FAIL file=%0s line=%0d bit=%0d got=0x%02x exp=0x%02x",
                                     exp_file, out_idx + 1, 7 - b, m_axis_tdata, exp_mem[out_idx]);
                            $finish_and_return(1);
                        end
                    end
                end
                if ((out_idx == OUT_WORDS - 1) && (m_axis_tlast !== 1'b1)) begin
                    $display("FAIL file=%0s line=%0d bit=0 missing tlast", exp_file, out_idx + 1);
                    $finish_and_return(1);
                end
                out_idx = out_idx + 1;
            end
            cycles = cycles + 1;
        end

        if (out_idx != OUT_WORDS) begin
            $display("FAIL file=%0s line=%0d bit=0 timeout (got %0d/%0d words)",
                     exp_file, out_idx + 1, out_idx, OUT_WORDS);
            $finish_and_return(1);
        end
        $display("PASS %0d words verified", OUT_WORDS);
        $finish_and_return(0);
    end
endmodule
