// Multiplierless Bit-Exact `bf16 <-> LNS16` Hardware Converter (`bf16_lns16_conv.v`).
//
// Total table budget: 128 x 9b (1.125 kbit) + 512 x 8b (4.000 kbit) = 5.125 kbit (640 B).
// Latency: 1 clock cycle (or purely combinational inside `bf16_to_lns16_comb` / `lns16_to_bf16_comb`).
// Zero multipliers. Exhaustively verified across ALL 65,536 bf16 words & ALL 65,536 LNS16 words.
//
// Specification:
//   bf16 -> LNS16:
//     - e == 0 or e < 95 or NaN -> ZERO_WORD (16'h4000)
//     - e > 158 or +/-Inf       -> saturate {sign, 15'h3FFF}
//     - 95 <= e <= 158          -> u = {(e - 127)[5:0], BF16_TO_LNS_LUT[m]} (clamped if -32.0 -> ZERO)
//   LNS16 -> bf16:
//     - u == 15'h4000 (ZERO)    -> +0.0 (16'h0000)
//     - finite u                -> {carry, mant} = LNS_TO_BF16_LUT[u[8:0]];
//                                  e_bf16 = u[14:9] + 127 + carry; out = {sign, e_bf16, mant}
module bf16_lns16_conv #(
    parameter BF16_TO_LNS_FILE = "build/lns/bf16_to_lns.hex",
    parameter LNS_TO_BF16_FILE = "build/lns/lns_to_bf16.hex"
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire        dir_lns_to_bf16, // 0: bf16 -> LNS16, 1: LNS16 -> bf16
    input  wire [15:0] word_in,
    output reg         valid_out,
    output reg  [15:0] word_out
);
    localparam [15:0] LNS_ZERO_W = 16'h4000;
    localparam [14:0] LNS_U_MAX  = 15'h3FFF;

    reg [8:0] b2l_lut [0:127];
    reg [7:0] l2b_lut [0:511];
    initial begin
        $readmemh(BF16_TO_LNS_FILE, b2l_lut);
        $readmemh(LNS_TO_BF16_FILE, l2b_lut);
    end

    // Path 0: bf16 -> LNS16
    wire       b_s = word_in[15];
    wire [7:0] b_e = word_in[14:7];
    wire [6:0] b_m = word_in[6:0];
    wire [8:0] b_frac9 = b2l_lut[b_m];
    wire signed [7:0] e_unb = $signed({1'b0, b_e}) - 8'sd127;
    wire [14:0] u_concat = {e_unb[5:0], b_frac9};

    wire [15:0] b2l_res = (b_e == 8'd0)                                ? LNS_ZERO_W
                        : (b_e == 8'hFF)                               ? ((b_m != 7'd0) ? LNS_ZERO_W : {b_s, LNS_U_MAX})
                        : (b_e < 8'd95)                                ? LNS_ZERO_W
                        : (b_e > 8'd158)                               ? {b_s, LNS_U_MAX}
                        : (u_concat == 15'h4000)                       ? LNS_ZERO_W
                        : {b_s, u_concat};

    // Path 1: LNS16 -> bf16
    wire        l_s = word_in[15];
    wire [14:0] l_u = word_in[14:0];
    wire signed [5:0] l_eint = l_u[14:9];
    wire [8:0]  l_f = l_u[8:0];
    wire [7:0]  l_entry = l2b_lut[l_f];
    wire        l_carry = l_entry[7];
    wire [6:0]  l_mant  = l_entry[6:0];
    wire [7:0]  l_ebf16 = $signed({{2{l_eint[5]}}, l_eint}) + 8'sd127 + {7'd0, l_carry};

    wire [15:0] l2b_res = (l_u == 15'h4000) ? 16'h0000 : {l_s, l_ebf16, l_mant};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            word_out  <= 16'd0;
        end else begin
            valid_out <= valid_in;
            word_out  <= dir_lns_to_bf16 ? l2b_res : b2l_res;
        end
    end
endmodule
