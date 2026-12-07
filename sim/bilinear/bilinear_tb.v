`timescale 1ns/1ps
// Bit-exact verification of all 4 imported `eml-fast-bilinear` v1.1.0 RTL tiles
// against their naive algebraic references across 200 seeded random vectors.
module bilinear_tb;
    reg clk = 0;
    always #5 clk = ~clk;

    reg signed [31:0] a0, a1, a2, a3, a4, a5, a6, a7;
    reg signed [31:0] b0, b1, b2, b3, b4, b5, b6, b7;

    wire signed [63:0] w_f0, w_f1, w_r0, w_r1;
    winograd_f23_4mult u_wino_fast (.clk(clk), .a0(a0), .a1(a1), .a2(a2), .b0(b0), .b1(b1), .b2(b2), .b3(b3), .out0(w_f0), .out1(w_f1));
    winograd_f23_ref   u_wino_ref  (.clk(clk), .a0(a0), .a1(a1), .a2(a2), .b0(b0), .b1(b1), .b2(b2), .b3(b3), .out0(w_r0), .out1(w_r1));

    wire signed [36:0] q_f0, q_f1, q_f2, q_f3, q_r0, q_r1, q_r2, q_r3;
    quat_8mult #(.W(16)) u_quat_fast (
        .a0(a0[15:0]), .a1(a1[15:0]), .a2(a2[15:0]), .a3(a3[15:0]),
        .b0(b0[15:0]), .b1(b1[15:0]), .b2(b2[15:0]), .b3(b3[15:0]),
        .out0(q_f0), .out1(q_f1), .out2(q_f2), .out3(q_f3)
    );
    quat_ref #(.W(16)) u_quat_ref (
        .a0(a0[15:0]), .a1(a1[15:0]), .a2(a2[15:0]), .a3(a3[15:0]),
        .b0(b0[15:0]), .b1(b1[15:0]), .b2(b2[15:0]), .b3(b3[15:0]),
        .out0(q_r0), .out1(q_r1), .out2(q_r2), .out3(q_r3)
    );

    wire signed [36:0] cm_f0, cm_f1, cm_f2, cm_f3, cm_f4, cm_f5, cm_f6, cm_f7;
    wire signed [36:0] cm_r0, cm_r1, cm_r2, cm_r3, cm_r4, cm_r5, cm_r6, cm_r7;
    cmat2_21mult #(.W(16)) u_cmat_fast (
        .a0(a0[15:0]), .a1(a1[15:0]), .a2(a2[15:0]), .a3(a3[15:0]),
        .a4(a4[15:0]), .a5(a5[15:0]), .a6(a6[15:0]), .a7(a7[15:0]),
        .b0(b0[15:0]), .b1(b1[15:0]), .b2(b2[15:0]), .b3(b3[15:0]),
        .b4(b4[15:0]), .b5(b5[15:0]), .b6(b6[15:0]), .b7(b7[15:0]),
        .out0(cm_f0), .out1(cm_f1), .out2(cm_f2), .out3(cm_f3),
        .out4(cm_f4), .out5(cm_f5), .out6(cm_f6), .out7(cm_f7)
    );
    cmat2_ref #(.W(16)) u_cmat_ref (
        .a0(a0[15:0]), .a1(a1[15:0]), .a2(a2[15:0]), .a3(a3[15:0]),
        .a4(a4[15:0]), .a5(a5[15:0]), .a6(a6[15:0]), .a7(a7[15:0]),
        .b0(b0[15:0]), .b1(b1[15:0]), .b2(b2[15:0]), .b3(b3[15:0]),
        .b4(b4[15:0]), .b5(b5[15:0]), .b6(b6[15:0]), .b7(b7[15:0]),
        .out0(cm_r0), .out1(cm_r1), .out2(cm_r2), .out3(cm_r3),
        .out4(cm_r4), .out5(cm_r5), .out6(cm_r6), .out7(cm_r7)
    );

    wire signed [63:0] cl_f0, cl_f1, cl_f2, cl_f3, cl_f4, cl_f5, cl_f6, cl_f7;
    wire signed [63:0] cl_r0, cl_r1, cl_r2, cl_r3, cl_r4, cl_r5, cl_r6, cl_r7;
    cl30_21mult u_cl30_fast (
        .clk(clk),
        .a0(a0), .a1(a1), .a2(a2), .a3(a3), .a4(a4), .a5(a5), .a6(a6), .a7(a7),
        .b0(b0), .b1(b1), .b2(b2), .b3(b3), .b4(b4), .b5(b5), .b6(b6), .b7(b7),
        .out0(cl_f0), .out1(cl_f1), .out2(cl_f2), .out3(cl_f3),
        .out4(cl_f4), .out5(cl_f5), .out6(cl_f6), .out7(cl_f7)
    );
    cl30_ref u_cl30_ref (
        .clk(clk),
        .a0(a0), .a1(a1), .a2(a2), .a3(a3), .a4(a4), .a5(a5), .a6(a6), .a7(a7),
        .b0(b0), .b1(b1), .b2(b2), .b3(b3), .b4(b4), .b5(b5), .b6(b6), .b7(b7),
        .out0(cl_r0), .out1(cl_r1), .out2(cl_r2), .out3(cl_r3),
        .out4(cl_r4), .out5(cl_r5), .out6(cl_r6), .out7(cl_r7)
    );

    integer i, seed, errors;

    initial begin
        seed = 32'h2026_1206;
        errors = 0;
        for (i = 0; i < 200; i = i + 1) begin
            // Keep 32-bit inputs within +/-2^23 so intermediate sums stay within 64-bit signed range.
            a0 = $signed($random(seed)) >>> 8; a1 = $signed($random(seed)) >>> 8;
            a2 = $signed($random(seed)) >>> 8; a3 = $signed($random(seed)) >>> 8;
            a4 = $signed($random(seed)) >>> 8; a5 = $signed($random(seed)) >>> 8;
            a6 = $signed($random(seed)) >>> 8; a7 = $signed($random(seed)) >>> 8;
            b0 = $signed($random(seed)) >>> 8; b1 = $signed($random(seed)) >>> 8;
            b2 = $signed($random(seed)) >>> 8; b3 = $signed($random(seed)) >>> 8;
            b4 = $signed($random(seed)) >>> 8; b5 = $signed($random(seed)) >>> 8;
            b6 = $signed($random(seed)) >>> 8; b7 = $signed($random(seed)) >>> 8;
            @(posedge clk);
            #1;
            if (w_f0 !== w_r0 || w_f1 !== w_r1) begin
                $display("FAIL winograd_f23_4mult iter=%0d", i);
                errors = errors + 1;
            end
            if (q_f0 !== q_r0 || q_f1 !== q_r1 || q_f2 !== q_r2 || q_f3 !== q_r3) begin
                $display("FAIL quat_8mult iter=%0d", i);
                errors = errors + 1;
            end
            if (cm_f0 !== cm_r0 || cm_f1 !== cm_r1 || cm_f2 !== cm_r2 || cm_f3 !== cm_r3 ||
                cm_f4 !== cm_r4 || cm_f5 !== cm_r5 || cm_f6 !== cm_r6 || cm_f7 !== cm_r7) begin
                $display("FAIL cmat2_21mult iter=%0d", i);
                errors = errors + 1;
            end
            if (cl_f0 !== cl_r0 || cl_f1 !== cl_r1 || cl_f2 !== cl_r2 || cl_f3 !== cl_r3 ||
                cl_f4 !== cl_r4 || cl_f5 !== cl_r5 || cl_f6 !== cl_r6 || cl_f7 !== cl_r7) begin
                $display("FAIL cl30_21mult iter=%0d", i);
                errors = errors + 1;
            end
        end
        if (errors == 0)
            $display("PASS: all 4 bilinear RTL tiles matched naive references across 200 vectors (4,400 scalar checks)");
        else
            $display("FAIL: %0d mismatches", errors);
        $finish;
    end
endmodule
