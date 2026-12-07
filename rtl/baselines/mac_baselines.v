// Conventional Arithmetic MAC Baselines (`rtl/baselines/mac_baselines.v`)
// Synthesized in the exact same Yosys 0.71 flow (`synth -flatten; abc -g NAND` and `synth_xilinx`)
// for a strict like-for-like area comparison against `eml_lns_unit` and `lns_mul_int32_pe`.

// 1. Conventional INT4 x INT8 -> INT24 MAC PE
module int4_mac_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire signed [7:0]  act_in,
    input  wire signed [3:0]  wt_in,
    output reg  signed [23:0] acc_out
);
    wire signed [11:0] prod = act_in * wt_in;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)      acc_out <= 24'sd0;
        else if (clear)  acc_out <= 24'sd0;
        else if (valid)  acc_out <= acc_out + {{12{prod[11]}}, prod};
    end
endmodule

// 2. Conventional INT8 x INT8 -> INT32 MAC PE
module int8_mac_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire signed [7:0]  act_in,
    input  wire signed [7:0]  wt_in,
    output reg  signed [31:0] acc_out
);
    wire signed [15:0] prod = act_in * wt_in;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)      acc_out <= 32'sd0;
        else if (clear)  acc_out <= 32'sd0;
        else if (valid)  acc_out <= acc_out + {{16{prod[15]}}, prod};
    end
endmodule

// Shared parameterized Floating-Point Mul + FP32 Accumulate PE (`bf16` = E8M7, `fp16` = E5M10)
module fp_to_fp32_mac_core #(
    parameter EXP_W  = 8,
    parameter MANT_W = 7,
    parameter BIAS   = 127
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     clear,
    input  wire                     valid,
    input  wire [EXP_W+MANT_W:0]    a_in,
    input  wire [EXP_W+MANT_W:0]    b_in,
    output reg  [31:0]              acc_fp32
);
    localparam SIG_W  = MANT_W + 1;
    localparam PROD_W = 2 * SIG_W;

    // Stage 1: Significand multiply & convert product to FP32 exponent domain
    wire               sa = a_in[EXP_W+MANT_W];
    wire [EXP_W-1:0]   ea = a_in[EXP_W+MANT_W-1:MANT_W];
    wire [MANT_W-1:0]  ma = a_in[MANT_W-1:0];
    wire               sb = b_in[EXP_W+MANT_W];
    wire [EXP_W-1:0]   eb = b_in[EXP_W+MANT_W-1:MANT_W];
    wire [MANT_W-1:0]  mb = b_in[MANT_W-1:0];

    wire               p_zero = (ea == 0) || (eb == 0);
    wire               p_sign = sa ^ sb;
    wire [PROD_W-1:0]  p_raw  = {1'b1, ma} * {1'b1, mb};
    wire               p_hi   = p_raw[PROD_W-1];
    wire signed [10:0] p_exp_s = $signed({3'b000, ea}) + $signed({3'b000, eb}) - (2 * BIAS) + 11'sd127 + {10'd0, p_hi};

    // Align product significand to 24-bit FP32 significand (+3 guard bits = 27 bits)
    wire [26:0] p_sig27;
    generate
        if (PROD_W - 1 <= 26) begin : gen_pad
            wire [26:0] sh0 = {p_raw, {(27 - PROD_W){1'b0}}};
            assign p_sig27 = p_hi ? sh0 : (sh0 << 1);
        end else begin : gen_shr
            assign p_sig27 = p_hi ? p_raw[PROD_W-1 -: 27] : p_raw[PROD_W-2 -: 27];
        end
    endgenerate

    // Unpack current FP32 accumulator
    wire        ac_sign = acc_fp32[31];
    wire [7:0]  ac_exp  = acc_fp32[30:23];
    wire [22:0] ac_mant = acc_fp32[22:0];
    wire        ac_zero = (ac_exp == 8'd0);
    wire [26:0] ac_sig27 = ac_zero ? 27'd0 : {1'b1, ac_mant, 3'b000};

    wire [7:0]  p_exp8  = (p_zero || p_exp_s <= 0) ? 8'd0 : (p_exp_s >= 255 ? 8'd254 : p_exp_s[7:0]);
    wire [26:0] p_eff27 = (p_exp8 == 8'd0) ? 27'd0 : p_sig27;

    wire p_larger = (p_exp8 > ac_exp) || ((p_exp8 == ac_exp) && (p_eff27 >= ac_sig27));
    wire [7:0]  hi_exp  = p_larger ? p_exp8  : ac_exp;
    wire [26:0] hi_sig  = p_larger ? p_eff27 : ac_sig27;
    wire [26:0] lo_sig  = p_larger ? ac_sig27 : p_eff27;
    wire        hi_sign = p_larger ? p_sign  : ac_sign;
    wire [7:0]  exp_diff = p_larger ? (p_exp8 - ac_exp) : (ac_exp - p_exp8);
    wire [26:0] lo_aligned = (exp_diff >= 8'd27) ? 27'd0 : (lo_sig >> exp_diff);

    wire        same_sign = (p_sign == ac_sign);
    wire [27:0] sum_raw   = same_sign ? ({1'b0, hi_sig} + {1'b0, lo_aligned})
                                      : ({1'b0, hi_sig} - {1'b0, lo_aligned});

    // Leading-zero count on 28-bit sum
    function [4:0] clz28(input [27:0] v);
        integer k;
        begin
            clz28 = 5'd28;
            for (k = 0; k < 28; k = k + 1)
                if (v[k]) clz28 = 5'd27 - k[4:0];
        end
    endfunction

    wire [4:0]  lz = clz28(sum_raw);
    wire [27:0] norm28 = sum_raw << lz;
    // Bit 27 is leading 1; bits [26:4] are 23-bit mantissa; bit 3 is round bit
    wire [23:0] mant_rnd = {1'b0, norm28[26:4]} + {23'd0, norm28[3] & (norm28[4] | (|norm28[2:0]))};
    wire signed [9:0] exp_adj = $signed({2'b00, hi_exp}) + 10'sd1 - $signed({5'd0, lz}) + {9'd0, mant_rnd[23]};
    wire [31:0] next_fp32 = (sum_raw == 28'd0 || exp_adj <= 0) ? 32'd0
                          : (exp_adj >= 255) ? {hi_sign, 8'd254, 23'h7FFFFF}
                          : {hi_sign, exp_adj[7:0], mant_rnd[22:0]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)      acc_fp32 <= 32'd0;
        else if (clear)  acc_fp32 <= 32'd0;
        else if (valid)  acc_fp32 <= next_fp32;
    end
endmodule

// 3. Conventional bfloat16 x bfloat16 -> FP32 MAC PE
module bf16_mac_pe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear,
    input  wire        valid,
    input  wire [15:0] a_in,
    input  wire [15:0] b_in,
    output wire [31:0] acc_fp32
);
    fp_to_fp32_mac_core #(.EXP_W(8), .MANT_W(7), .BIAS(127)) u_core (
        .clk(clk), .rst_n(rst_n), .clear(clear), .valid(valid),
        .a_in(a_in), .b_in(b_in), .acc_fp32(acc_fp32)
    );
endmodule

// 4. Conventional IEEE FP16 x FP16 -> FP32 MAC PE
module fp16_mac_pe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear,
    input  wire        valid,
    input  wire [15:0] a_in,
    input  wire [15:0] b_in,
    output wire [31:0] acc_fp32
);
    fp_to_fp32_mac_core #(.EXP_W(5), .MANT_W(10), .BIAS(15)) u_core (
        .clk(clk), .rst_n(rst_n), .clear(clear), .valid(valid),
        .a_in(a_in), .b_in(b_in), .acc_fp32(acc_fp32)
    );
endmodule
