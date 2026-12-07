/* Exact Verilog-2001 RTL: cmat2_21mult (multipliers=21, div=1)
 * Origin: ExperimentEML `eml-fast-bilinear` v1.1.0, width-tightened for eml-chip Yosys DSP48E1 mapping.
 * Explicit overflow-free pre-adder widths (W for 1-term, W+2 for 2-term, W+3 for 4-term) prevent
 * Verilog context-width inflation into 37x37 multipliers while remaining 100% overflow-free at all inputs.
 */
module cmat2_21mult #(parameter W = 16) (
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
    wire signed [W+1:0] la0  = a0 + a6,             lb0  = b0 + b6;
    wire signed [W+1:0] la1  = a1 + a7,             lb1  = b1 + b7;
    wire signed [W+2:0] la2  = a0 + a1 + a6 + a7,   lb2  = b0 + b1 + b6 + b7;
    wire signed [W+1:0] la3  = a4 + a6;             wire signed [W-1:0] lb3 = b0;
    wire signed [W+1:0] la4  = a5 + a7;             wire signed [W-1:0] lb4 = b1;
    wire signed [W+2:0] la5  = a4 + a5 + a6 + a7;   wire signed [W+1:0] lb5 = b0 + b1;
    wire signed [W-1:0] la6  = a0;                  wire signed [W+1:0] lb6 = b2 - b6;
    wire signed [W-1:0] la7  = a1;                  wire signed [W+1:0] lb7 = b3 - b7;
    wire signed [W+1:0] la8  = a0 + a1;             wire signed [W+2:0] lb8 = b2 + b3 - b6 - b7;
    wire signed [W-1:0] la9  = a6;                  wire signed [W+1:0] lb9 = -b0 + b4;
    wire signed [W-1:0] la10 = a7;                  wire signed [W+1:0] lb10 = -b1 + b5;
    wire signed [W+1:0] la11 = a6 + a7;             wire signed [W+2:0] lb11 = -b0 - b1 + b4 + b5;
    wire signed [W+1:0] la12 = a0 + a2;             wire signed [W-1:0] lb12 = b6;
    wire signed [W+1:0] la13 = a1 + a3;             wire signed [W-1:0] lb13 = b7;
    wire signed [W+2:0] la14 = a0 + a1 + a2 + a3;   wire signed [W+1:0] lb14 = b6 + b7;
    wire signed [W+1:0] la15 = -a0 + a4,            lb15 = b0 + b2;
    wire signed [W+1:0] la16 = -a1 + a5,            lb16 = b1 + b3;
    wire signed [W+2:0] la17 = -a0 - a1 + a4 + a5,  lb17 = b0 + b1 + b2 + b3;
    wire signed [W+1:0] la18 = a2 - a6,             lb18 = b4 + b6;
    wire signed [W+1:0] la19 = a3 - a7,             lb19 = b5 + b7;
    wire signed [W+2:0] la20 = a2 + a3 - a6 - a7,   lb20 = b4 + b5 + b6 + b7;

    wire signed [2*W+3:0] m0  = la0  * lb0;
    wire signed [2*W+3:0] m1  = la1  * lb1;
    wire signed [2*W+4:0] m2  = la2  * lb2;
    wire signed [2*W+1:0] m3  = la3  * lb3;
    wire signed [2*W+1:0] m4  = la4  * lb4;
    wire signed [2*W+4:0] m5  = la5  * lb5;
    wire signed [2*W+1:0] m6  = la6  * lb6;
    wire signed [2*W+1:0] m7  = la7  * lb7;
    wire signed [2*W+4:0] m8  = la8  * lb8;
    wire signed [2*W+1:0] m9  = la9  * lb9;
    wire signed [2*W+1:0] m10 = la10 * lb10;
    wire signed [2*W+4:0] m11 = la11 * lb11;
    wire signed [2*W+1:0] m12 = la12 * lb12;
    wire signed [2*W+1:0] m13 = la13 * lb13;
    wire signed [2*W+4:0] m14 = la14 * lb14;
    wire signed [2*W+3:0] m15 = la15 * lb15;
    wire signed [2*W+3:0] m16 = la16 * lb16;
    wire signed [2*W+4:0] m17 = la17 * lb17;
    wire signed [2*W+3:0] m18 = la18 * lb18;
    wire signed [2*W+3:0] m19 = la19 * lb19;
    wire signed [2*W+4:0] m20 = la20 * lb20;

    assign out0 = m0 - m1 + m9 - m10 - m12 + m13 + m18 - m19;
    assign out1 = -m0 - m1 + m2 - m9 - m10 + m11 + m12 + m13 - m14 - m18 - m19 + m20;
    assign out2 = m6 - m7 + m12 - m13;
    assign out3 = -m6 - m7 + m8 - m12 - m13 + m14;
    assign out4 = m3 - m4 + m9 - m10;
    assign out5 = -m3 - m4 + m5 - m9 - m10 + m11;
    assign out6 = m0 - m1 - m3 + m4 + m6 - m7 + m15 - m16;
    assign out7 = -m0 - m1 + m2 + m3 + m4 - m5 - m6 - m7 + m8 - m15 - m16 + m17;
endmodule
