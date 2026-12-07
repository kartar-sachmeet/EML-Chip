`timescale 1ns/1ps
// Bit-exact verification of `rtl/eml_lns_unit.v` across all 5 multiplierless modes:
//   0: bf16 EML(a, b) = exp(a) - ln(b)
//   1: LNS16 Multiply (0 multipliers)
//   2: LNS16 Add / bipartite logaddexp-logsubexp (11.03 kbit LUT, 0 multipliers)
//   3: LNS16 Sub (0 multipliers)
//   4: LNS16 Fused-MAC (c + a * b in 1 issue, 0 multipliers)
module eml_lns_unit_tb;
    localparam MAX_VECTORS = 65536;

    reg        clk = 1'b0;
    reg        rst_n = 1'b0;
    reg        start = 1'b0;
    reg  [2:0] op_mode = 3'b000;
    reg [15:0] a_word = 16'd0;
    reg [15:0] b_word = 16'd0;
    reg [15:0] c_word = 16'h4000;
    wire       done;
    wire [15:0] result;
    wire       busy;

    eml_lns_unit dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .op_mode(op_mode),
        .a_word(a_word),
        .b_word(b_word),
        .c_word(c_word),
        .done(done),
        .result(result),
        .busy(busy)
    );

    always #5 clk = ~clk;

    reg  [2:0] m_mem   [0:MAX_VECTORS-1];
    reg [15:0] a_mem   [0:MAX_VECTORS-1];
    reg [15:0] b_mem   [0:MAX_VECTORS-1];
    reg [15:0] c_mem   [0:MAX_VECTORS-1];
    reg [15:0] exp_mem [0:MAX_VECTORS-1];

    integer fd, rc, num_vecs, i, checked, mismatches, vm;
    reg [15:0] va, vb, vc, ve;
    reg [1023:0] vec_path;

    always @(posedge clk) begin
        if (rst_n && done) begin
            if (result !== exp_mem[checked]) begin
                if (mismatches < 10) begin
                    $display("MISMATCH idx=%0d mode=%0d a=%04h b=%04h c=%04h got=%04h want=%04h",
                             checked, m_mem[checked], a_mem[checked], b_mem[checked], c_mem[checked],
                             result, exp_mem[checked]);
                end
                mismatches = mismatches + 1;
            end
            checked = checked + 1;
        end
    end

    initial begin
        if (!$value$plusargs("vectors=%s", vec_path)) begin
            vec_path = "build/lns/lns_unit_vectors.txt";
        end
        fd = $fopen(vec_path, "r");
        if (fd == 0) begin
            $display("FAIL: could not open %0s", vec_path);
            $finish;
        end

        num_vecs = 0;
        while (!$feof(fd) && num_vecs < MAX_VECTORS) begin
            rc = $fscanf(fd, "%d %h %h %h %h\n", vm, va, vb, vc, ve);
            if (rc == 5) begin
                m_mem[num_vecs]   = vm[2:0];
                a_mem[num_vecs]   = va;
                b_mem[num_vecs]   = vb;
                c_mem[num_vecs]   = vc;
                exp_mem[num_vecs] = ve;
                num_vecs = num_vecs + 1;
            end
        end
        $fclose(fd);

        checked = 0;
        mismatches = 0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        for (i = 0; i < num_vecs; i = i + 1) begin
            @(negedge clk);
            start   = 1'b1;
            op_mode = m_mem[i];
            a_word  = a_mem[i];
            b_word  = b_mem[i];
            c_word  = c_mem[i];
        end

        @(negedge clk);
        start = 1'b0;
        repeat (8) @(posedge clk);

        if (mismatches == 0 && checked == num_vecs && num_vecs > 0) begin
            $display("PASS: multiplierless 11.03-kbit bipartite eml_lns_unit (with FMAC) checked %0d vectors (0 mismatches)",
                     checked);
        end else begin
            $display("FAIL: eml_lns_unit mismatches=%0d checked=%0d/%0d", mismatches, checked, num_vecs);
        end
        $finish;
    end
endmodule
