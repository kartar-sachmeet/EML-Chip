`timescale 1ns/1ps
// Bit-exact verification of 16-lane multiplierless `eml_bf16_simd` against `build/eml_unit_vectors.txt`.
module eml_bf16_simd_tb;
    localparam LANES = 16;
    localparam MAX_BATCHES = 4096;

    reg                 clk = 1'b0;
    reg                 rst_n = 1'b0;
    reg                 valid_in = 1'b0;
    reg  [1:0]          mode = 2'b00;
    reg  [LANES*16-1:0] x_vec = {(LANES*16){1'b0}};
    reg  [LANES*16-1:0] y_vec = {(LANES*16){1'b0}};
    wire                valid_out;
    wire [LANES*16-1:0] result_vec;
    wire                busy;

    eml_bf16_simd #(.LANES(LANES)) dut (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(valid_in),
        .mode(mode),
        .x_vec(x_vec),
        .y_vec(y_vec),
        .valid_out(valid_out),
        .result_vec(result_vec),
        .busy(busy)
    );

    always #5 clk = ~clk;

    reg [LANES*16-1:0] x_mem   [0:MAX_BATCHES-1];
    reg [LANES*16-1:0] y_mem   [0:MAX_BATCHES-1];
    reg [LANES*16-1:0] exp_mem [0:MAX_BATCHES-1];

    integer fd, rc, b, lane_idx, num_batches, checked_batches, total_lanes, mismatches;
    reg [15:0] vx, vy, ve;
    reg [1023:0] vec_path;

    always @(posedge clk) begin
        if (rst_n && valid_out) begin
            for (lane_idx = 0; lane_idx < LANES; lane_idx = lane_idx + 1) begin
                total_lanes = total_lanes + 1;
                if (result_vec[lane_idx*16 +: 16] !== exp_mem[checked_batches][lane_idx*16 +: 16]) begin
                    if (mismatches < 10) begin
                        $display("MISMATCH batch=%0d lane=%0d x=%04h y=%04h got=%04h want=%04h",
                                 checked_batches, lane_idx,
                                 x_mem[checked_batches][lane_idx*16 +: 16],
                                 y_mem[checked_batches][lane_idx*16 +: 16],
                                 result_vec[lane_idx*16 +: 16],
                                 exp_mem[checked_batches][lane_idx*16 +: 16]);
                    end
                    mismatches = mismatches + 1;
                end
            end
            checked_batches = checked_batches + 1;
        end
    end

    initial begin
        if (!$value$plusargs("vectors=%s", vec_path)) begin
            vec_path = "build/eml_unit_vectors.txt";
        end
        fd = $fopen(vec_path, "r");
        if (fd == 0) begin
            $display("FAIL: could not open %0s", vec_path);
            $finish;
        end

        num_batches = 0;
        while (!$feof(fd) && num_batches < MAX_BATCHES) begin
            for (lane_idx = 0; lane_idx < LANES; lane_idx = lane_idx + 1) begin
                rc = $fscanf(fd, "%h %h %h\n", vx, vy, ve);
                if (rc != 3) begin
                    vx = 16'h3F80; vy = 16'h3F80; ve = 16'h402E;
                end
                x_mem[num_batches][lane_idx*16 +: 16]   = vx;
                y_mem[num_batches][lane_idx*16 +: 16]   = vy;
                exp_mem[num_batches][lane_idx*16 +: 16] = ve;
            end
            num_batches = num_batches + 1;
        end
        $fclose(fd);

        checked_batches = 0;
        total_lanes = 0;
        mismatches = 0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;

        for (b = 0; b < num_batches; b = b + 1) begin
            @(negedge clk);
            mode     = 2'b00;
            valid_in = 1'b1;
            x_vec    = x_mem[b];
            y_vec    = y_mem[b];
        end

        @(negedge clk);
        valid_in = 1'b0;
        repeat (8) @(posedge clk);

        if (mismatches == 0 && checked_batches == num_batches && total_lanes > 0) begin
            $display("PASS: 16-lane multiplierless eml_bf16_simd checked %0d vector lanes (%0d batches, 0 mismatches)",
                     total_lanes, checked_batches);
        end else begin
            $display("FAIL: eml_bf16_simd mismatches=%0d checked_batches=%0d/%0d",
                     mismatches, checked_batches, num_batches);
        end
        $finish;
    end
endmodule
