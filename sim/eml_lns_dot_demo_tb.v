`timescale 1ns/1ps
// Verifies 4-way interleaved scheduled FMAC dot-product engine (`eml_lns_dot_demo.v`)
// on K=64 and K=256 against exact Python 4-way interleaved LNS16 reference, reporting
// measured cycle count, stall cycles, and sustained MACs/cycle!
module eml_lns_dot_demo_tb;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         start = 1'b0;
    reg  [8:0]  vec_len = 9'd0;
    reg         load_we = 1'b0;
    reg  [7:0]  load_addr = 8'd0;
    reg  [15:0] load_x = 16'd0;
    reg  [15:0] load_w = 16'd0;
    wire        busy, done;
    wire [15:0] result_word, total_cycles, stall_cycles;

    eml_lns_dot_demo #(.MAX_K(256)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .vec_len(vec_len),
        .load_we(load_we), .load_addr(load_addr), .load_x(load_x), .load_w(load_w),
        .busy(busy), .done(done), .result_word(result_word),
        .total_cycles(total_cycles), .stall_cycles(stall_cycles)
    );

    always #5 clk = ~clk;

    integer fd, rc, k, K, mismatches;
    reg [15:0] vx, vw, want;
    real mac_per_cyc;

    initial begin
        mismatches = 0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        fd = $fopen("build/lns/dot_demo_vectors.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open build/lns/dot_demo_vectors.txt");
            $finish;
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "DOT %d %h\n", K, want);
            if (rc == 2) begin
                for (k = 0; k < K; k = k + 1) begin
                    rc = $fscanf(fd, "%h %h\n", vx, vw);
                    @(negedge clk);
                    load_we   = 1'b1;
                    load_addr = k[7:0];
                    load_x    = vx;
                    load_w    = vw;
                end
                @(negedge clk);
                load_we = 1'b0;
                vec_len = K[8:0];
                start   = 1'b1;
                @(negedge clk);
                start   = 1'b0;

                wait (done == 1'b1);
                @(posedge clk);
                #1;
                mac_per_cyc = (K * 1.0) / total_cycles;
                if (result_word !== want) begin
                    $display("MISMATCH K=%0d got=%04h want=%04h", K, result_word, want);
                    mismatches = mismatches + 1;
                end else begin
                    $display("OK K=%3d | result=%04h | cycles=%3d | stalls=%2d | sustained=%.3f MAC/cyc",
                             K, result_word, total_cycles, stall_cycles, mac_per_cyc);
                end
            end
        end
        $fclose(fd);

        if (mismatches == 0)
            $display("PASS: 4-way interleaved scheduled FMAC dot-product demo verified (0 mismatches)");
        else
            $display("FAIL: dot_demo mismatches=%0d", mismatches);
        $finish;
    end
endmodule
