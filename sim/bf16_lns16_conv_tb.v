`timescale 1ns/1ps
// Exhaustively verifies `bf16_lns16_conv.v` across ALL 65,536 bf16 inputs AND ALL 65,536 LNS16 inputs
// (131,072 total checks) bit-exact against `model/lns_model.py`.
module bf16_lns16_conv_tb;
    reg        clk = 1'b0;
    reg        rst_n = 1'b0;
    reg        valid_in = 1'b0;
    reg        dir_lns_to_bf16 = 1'b0;
    reg [15:0] word_in = 16'd0;
    wire       valid_out;
    wire [15:0] word_out;

    bf16_lns16_conv dut (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(valid_in),
        .dir_lns_to_bf16(dir_lns_to_bf16),
        .word_in(word_in),
        .valid_out(valid_out),
        .word_out(word_out)
    );

    always #5 clk = ~clk;

    reg [15:0] b2l_exp [0:65535];
    reg [15:0] l2b_exp [0:65535];

    integer i, checked, mismatches;

    initial begin
        $readmemh("build/lns/b2l_all65536.hex", b2l_exp);
        $readmemh("build/lns/l2b_all65536.hex", l2b_exp);
        checked = 0;
        mismatches = 0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        // 1. Exhaustive bf16 -> LNS16 (all 65,536 words)
        for (i = 0; i < 65536; i = i + 1) begin
            @(negedge clk);
            valid_in = 1'b1;
            dir_lns_to_bf16 = 1'b0;
            word_in = i[15:0];
            @(posedge clk);
            #1;
            if (valid_out) begin
                checked = checked + 1;
                if (word_out !== b2l_exp[i]) begin
                    if (mismatches < 10)
                        $display("MISMATCH b2l in=%04h got=%04h want=%04h", i[15:0], word_out, b2l_exp[i]);
                    mismatches = mismatches + 1;
                end
            end
        end

        // 2. Exhaustive LNS16 -> bf16 (all 65,536 words)
        for (i = 0; i < 65536; i = i + 1) begin
            @(negedge clk);
            valid_in = 1'b1;
            dir_lns_to_bf16 = 1'b1;
            word_in = i[15:0];
            @(posedge clk);
            #1;
            if (valid_out) begin
                checked = checked + 1;
                if (word_out !== l2b_exp[i]) begin
                    if (mismatches < 10)
                        $display("MISMATCH l2b in=%04h got=%04h want=%04h", i[15:0], word_out, l2b_exp[i]);
                    mismatches = mismatches + 1;
                end
            end
        end

        valid_in = 1'b0;
        @(posedge clk);
        if (mismatches == 0 && checked == 131072) begin
            $display("PASS: bf16_lns16_conv exhaustively verified %0d words (all 65536 bf16 + all 65536 LNS16, 0 mismatches)", checked);
        end else begin
            $display("FAIL: bf16_lns16_conv mismatches=%0d checked=%0d/131072", mismatches, checked);
        end
        $finish;
    end
endmodule
