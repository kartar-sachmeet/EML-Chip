/* Exact Verilog-2001 RTL: quat_8mult (multipliers=8, div=2)
 * Origin: ExperimentEML `eml-fast-bilinear` v1.1.0, width-tightened for eml-chip Yosys DSP48E1 mapping.
 * Every 2-term pre-sum fits in signed [W+1:0] (18b at W=16 -> 1 DSP48E1 per product, 100% overflow-free).
 */
module quat_8mult #(parameter W = 16) (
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
    wire signed [W+1:0] la0 = -a0 + a1, lb0 = -b1 + b2;
    wire signed [W+1:0] la1 =  a0 + a1, lb1 =  b0 - b3;
    wire signed [W+1:0] la2 = -a2 + a3, lb2 =  b1 + b2;
    wire signed [W+1:0] la3 = -a1 + a2, lb3 =  b0 + b1;
    wire signed [W+1:0] la4 =  a2 + a3, lb4 =  b0 + b3;
    wire signed [W+1:0] la5 = -a1 - a2, lb5 =  b2 - b3;
    wire signed [W+1:0] la6 =  a0 - a3, lb6 = -b2 - b3;
    wire signed [W+1:0] la7 =  a0 + a3, lb7 = -b0 + b1;

    wire signed [2*W+3:0] m0 = la0 * lb0;
    wire signed [2*W+3:0] m1 = la1 * lb1;
    wire signed [2*W+3:0] m2 = la2 * lb2;
    wire signed [2*W+3:0] m3 = la3 * lb3;
    wire signed [2*W+3:0] m4 = la4 * lb4;
    wire signed [2*W+3:0] m5 = la5 * lb5;
    wire signed [2*W+3:0] m6 = la6 * lb6;
    wire signed [2*W+3:0] m7 = la7 * lb7;

    assign out0 = (m0 + m1 + m2 + m3 - m4 + m5 - m6 - m7) >>> 1;
    assign out1 = (m0 + m1 - m2 - m3 + m4 + m5 - m6 + m7) >>> 1;
    assign out2 = (-m0 + m1 + m2 + m3 + m4 - m5 - m6 + m7) >>> 1;
    assign out3 = (m0 - m1 + m2 - m3 + m4 - m5 - m6 - m7) >>> 1;
endmodule
