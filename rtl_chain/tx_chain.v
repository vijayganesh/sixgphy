// tx_chain.v -- Top-level 6-stage TX chain: CRC -> Filler -> LDPC -> RateMatch -> Interleaver -> Scrambler
`timescale 1ns/1ps

module tx_chain #(
    parameter integer POLY_SEL = 1,
    parameter integer BG       = 2,
    parameter integer ZC       = 16,
    parameter integer KP       = 160,
    parameter integer K        = 160,
    parameter integer E        = 256,
    parameter integer RV       = 0,
    parameter integer QM       = 4,
    parameter [30:0]  C_INIT   = 31'd0,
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

    // Final output
    output wire [7:0] m_axis_tdata,
    output wire       m_axis_tvalid,
    input  wire       m_axis_tready,
    output wire       m_axis_tlast,

    // Intermediate stage taps for visibility study
    output wire [7:0] tap_crc_tdata,  output wire tap_crc_tvalid,  output wire tap_crc_tready,  output wire tap_crc_tlast,
    output wire [7:0] tap_fil_tdata,  output wire tap_fil_tvalid,  output wire tap_fil_tready,  output wire tap_fil_tlast,
    output wire [7:0] tap_ldpc_tdata, output wire tap_ldpc_tvalid, output wire tap_ldpc_tready, output wire tap_ldpc_tlast,
    output wire [7:0] tap_rm_tdata,   output wire tap_rm_tvalid,   output wire tap_rm_tready,   output wire tap_rm_tlast,
    output wire [7:0] tap_int_tdata,  output wire tap_int_tvalid,  output wire tap_int_tready,  output wire tap_int_tlast
);
    localparam integer KP_BYTES = KP / 8;
    localparam integer K_BYTES  = K  / 8;
    localparam integer E_BYTES  = E  / 8;

    crc24a_axis #(.POLY_SEL(POLY_SEL)) u_crc (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(tap_crc_tdata), .m_axis_tvalid(tap_crc_tvalid),
        .m_axis_tready(tap_crc_tready), .m_axis_tlast(tap_crc_tlast)
    );

    filler_insert_axis #(.KP_BYTES(KP_BYTES), .K_BYTES(K_BYTES)) u_fil (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(tap_crc_tdata), .s_axis_tvalid(tap_crc_tvalid),
        .s_axis_tready(tap_crc_tready), .s_axis_tlast(tap_crc_tlast),
        .m_axis_tdata(tap_fil_tdata), .m_axis_tvalid(tap_fil_tvalid),
        .m_axis_tready(tap_fil_tready), .m_axis_tlast(tap_fil_tlast)
    );

    ldpc_encode_axis #(
        .BG(BG), .ZC(ZC), .PA(PA), .PB(PB), .N_EDGES(N_EDGES), .ROM_FILE(ROM_FILE)
    ) u_ldpc (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(tap_fil_tdata), .s_axis_tvalid(tap_fil_tvalid),
        .s_axis_tready(tap_fil_tready), .s_axis_tlast(tap_fil_tlast),
        .m_axis_tdata(tap_ldpc_tdata), .m_axis_tvalid(tap_ldpc_tvalid),
        .m_axis_tready(tap_ldpc_tready), .m_axis_tlast(tap_ldpc_tlast)
    );

    rate_match_axis #(
        .BG(BG), .ZC(ZC), .KP(KP), .K(K), .E_BYTES(E_BYTES), .RV(RV)
    ) u_rm (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(tap_ldpc_tdata), .s_axis_tvalid(tap_ldpc_tvalid),
        .s_axis_tready(tap_ldpc_tready), .s_axis_tlast(tap_ldpc_tlast),
        .m_axis_tdata(tap_rm_tdata), .m_axis_tvalid(tap_rm_tvalid),
        .m_axis_tready(tap_rm_tready), .m_axis_tlast(tap_rm_tlast)
    );

    bit_interleave_axis #(.E_BYTES(E_BYTES), .QM(QM)) u_int (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(tap_rm_tdata), .s_axis_tvalid(tap_rm_tvalid),
        .s_axis_tready(tap_rm_tready), .s_axis_tlast(tap_rm_tlast),
        .m_axis_tdata(tap_int_tdata), .m_axis_tvalid(tap_int_tvalid),
        .m_axis_tready(tap_int_tready), .m_axis_tlast(tap_int_tlast)
    );

    scramble_axis #(.C_INIT(C_INIT)) u_scr (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(tap_int_tdata), .s_axis_tvalid(tap_int_tvalid),
        .s_axis_tready(tap_int_tready), .s_axis_tlast(tap_int_tlast),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast)
    );
endmodule
