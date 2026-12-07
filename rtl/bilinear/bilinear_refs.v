// Naive reference Verilog-2001 modules matching the exact ports/widths of
// `winograd_f23_4mult`, `quat_8mult`, `cmat2_21mult`, and `cl30_21mult`,
// used for bit-exact RTL simulation and apples-to-apples Yosys synthesis gating.

module winograd_f23_ref (
    input clk,
    input signed [31:0] a0, input signed [31:0] a1, input signed [31:0] a2,
    input signed [31:0] b0, input signed [31:0] b1, input signed [31:0] b2, input signed [31:0] b3,
    output reg signed [63:0] out0, output reg signed [63:0] out1
);
    always @(posedge clk) begin
        out0 <= $signed(a0) * $signed(b0) + $signed(a1) * $signed(b1) + $signed(a2) * $signed(b2);
        out1 <= $signed(a0) * $signed(b1) + $signed(a1) * $signed(b2) + $signed(a2) * $signed(b3);
    end
endmodule

module quat_ref #(parameter W = 16) (
    input signed [W-1:0] a0,
    input signed [W-1:0] a1,
    input signed [W-1:0] a2,
    input signed [W-1:0] a3,
    input signed [W-1:0] b0,
    input signed [W-1:0] b1,
    input signed [W-1:0] b2,
    input signed [W-1:0] b3,
    output signed [2*W+4:0] out0,
    output signed [2*W+4:0] out1,
    output signed [2*W+4:0] out2,
    output signed [2*W+4:0] out3
);
    assign out0 = a0*b0 - a1*b1 - a2*b2 - a3*b3;
    assign out1 = a0*b1 + a1*b0 + a2*b3 - a3*b2;
    assign out2 = a0*b2 - a1*b3 + a2*b0 + a3*b1;
    assign out3 = a0*b3 + a1*b2 - a2*b1 + a3*b0;
endmodule

module cmat2_ref #(parameter W = 16) (
    input signed [W-1:0] a0,
    input signed [W-1:0] a1,
    input signed [W-1:0] a2,
    input signed [W-1:0] a3,
    input signed [W-1:0] a4,
    input signed [W-1:0] a5,
    input signed [W-1:0] a6,
    input signed [W-1:0] a7,
    input signed [W-1:0] b0,
    input signed [W-1:0] b1,
    input signed [W-1:0] b2,
    input signed [W-1:0] b3,
    input signed [W-1:0] b4,
    input signed [W-1:0] b5,
    input signed [W-1:0] b6,
    input signed [W-1:0] b7,
    output signed [2*W+4:0] out0,
    output signed [2*W+4:0] out1,
    output signed [2*W+4:0] out2,
    output signed [2*W+4:0] out3,
    output signed [2*W+4:0] out4,
    output signed [2*W+4:0] out5,
    output signed [2*W+4:0] out6,
    output signed [2*W+4:0] out7
);
    assign out0 = a0*b0 - a1*b1 + a2*b4 - a3*b5;
    assign out1 = a0*b1 + a1*b0 + a2*b5 + a3*b4;
    assign out2 = a0*b2 - a1*b3 + a2*b6 - a3*b7;
    assign out3 = a0*b3 + a1*b2 + a2*b7 + a3*b6;
    assign out4 = a4*b0 - a5*b1 + a6*b4 - a7*b5;
    assign out5 = a4*b1 + a5*b0 + a6*b5 + a7*b4;
    assign out6 = a4*b2 - a5*b3 + a6*b6 - a7*b7;
    assign out7 = a4*b3 + a5*b2 + a6*b7 + a7*b6;
endmodule

module cl30_ref (
    input clk,
    input signed [31:0] a0, input signed [31:0] a1, input signed [31:0] a2, input signed [31:0] a3,
    input signed [31:0] a4, input signed [31:0] a5, input signed [31:0] a6, input signed [31:0] a7,
    input signed [31:0] b0, input signed [31:0] b1, input signed [31:0] b2, input signed [31:0] b3,
    input signed [31:0] b4, input signed [31:0] b5, input signed [31:0] b6, input signed [31:0] b7,
    output reg signed [63:0] out0, output reg signed [63:0] out1, output reg signed [63:0] out2, output reg signed [63:0] out3,
    output reg signed [63:0] out4, output reg signed [63:0] out5, output reg signed [63:0] out6, output reg signed [63:0] out7
);
    always @(posedge clk) begin
        out0 <= $signed(a0)*$signed(b0) + $signed(a1)*$signed(b1) + $signed(a2)*$signed(b2) - $signed(a3)*$signed(b3) + $signed(a4)*$signed(b4) - $signed(a5)*$signed(b5) - $signed(a6)*$signed(b6) - $signed(a7)*$signed(b7);
        out1 <= $signed(a0)*$signed(b1) + $signed(a1)*$signed(b0) - $signed(a2)*$signed(b3) + $signed(a3)*$signed(b2) - $signed(a4)*$signed(b5) + $signed(a5)*$signed(b4) - $signed(a6)*$signed(b7) - $signed(a7)*$signed(b6);
        out2 <= $signed(a0)*$signed(b2) + $signed(a1)*$signed(b3) + $signed(a2)*$signed(b0) - $signed(a3)*$signed(b1) - $signed(a4)*$signed(b6) + $signed(a5)*$signed(b7) + $signed(a6)*$signed(b4) + $signed(a7)*$signed(b5);
        out3 <= $signed(a0)*$signed(b3) + $signed(a1)*$signed(b2) - $signed(a2)*$signed(b1) + $signed(a3)*$signed(b0) + $signed(a4)*$signed(b7) - $signed(a5)*$signed(b6) + $signed(a6)*$signed(b5) + $signed(a7)*$signed(b4);
        out4 <= $signed(a0)*$signed(b4) + $signed(a1)*$signed(b5) + $signed(a2)*$signed(b6) - $signed(a3)*$signed(b7) + $signed(a4)*$signed(b0) - $signed(a5)*$signed(b1) - $signed(a6)*$signed(b2) - $signed(a7)*$signed(b3);
        out5 <= $signed(a0)*$signed(b5) + $signed(a1)*$signed(b4) - $signed(a2)*$signed(b7) + $signed(a3)*$signed(b6) - $signed(a4)*$signed(b1) + $signed(a5)*$signed(b0) - $signed(a6)*$signed(b3) - $signed(a7)*$signed(b2);
        out6 <= $signed(a0)*$signed(b6) + $signed(a1)*$signed(b7) + $signed(a2)*$signed(b4) - $signed(a3)*$signed(b5) - $signed(a4)*$signed(b2) + $signed(a5)*$signed(b3) + $signed(a6)*$signed(b0) + $signed(a7)*$signed(b1);
        out7 <= $signed(a0)*$signed(b7) + $signed(a1)*$signed(b6) - $signed(a2)*$signed(b5) + $signed(a3)*$signed(b4) + $signed(a4)*$signed(b3) - $signed(a5)*$signed(b2) + $signed(a6)*$signed(b1) + $signed(a7)*$signed(b0);
    end
endmodule
