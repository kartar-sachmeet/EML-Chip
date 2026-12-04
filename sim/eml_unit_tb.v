// Streams "x y expected" vectors through the pipelined unit, one per cycle, and checks each
// result against the model. Usage: vvp eml_unit_tb +vectors=build/eml_unit_vectors.txt
`timescale 1ns / 1ps
module eml_unit_tb;
  localparam MAX_VECTORS = 1 << 19;
  localparam PIPELINE_DRAIN_CYCLES = 8;

  reg clk = 1'b0;
  reg rst_n = 1'b0;
  reg start = 1'b0;
  reg [15:0] x_word, y_word;
  wire done, busy;
  wire [15:0] result;

  eml_unit unit (.clk(clk), .rst_n(rst_n), .start(start), .x_word(x_word), .y_word(y_word),
                 .done(done), .result(result), .busy(busy));

  always #5 clk = ~clk;

  reg [15:0] x_vectors [0:MAX_VECTORS-1];
  reg [15:0] y_vectors [0:MAX_VECTORS-1];
  reg [15:0] expected  [0:MAX_VECTORS-1];
  integer vector_count, issued, checked, mismatches, file, fields;
  reg [1023:0] path;

  always @(posedge clk) begin
    if (done) begin
      if (result !== expected[checked]) begin
        mismatches = mismatches + 1;
        if (mismatches <= 10)
          $display("MISMATCH x=%h y=%h rtl=%h model=%h", x_vectors[checked], y_vectors[checked],
                   result, expected[checked]);
      end
      checked = checked + 1;
    end
  end

  initial begin
    if (!$value$plusargs("vectors=%s", path)) path = "build/eml_unit_vectors.txt";
    file = $fopen(path, "r");
    if (file == 0) begin $display("cannot open %0s", path); $finish; end
    vector_count = 0;
    fields = 3;
    while (fields == 3 && vector_count < MAX_VECTORS) begin
      fields = $fscanf(file, "%h %h %h\n", x_vectors[vector_count], y_vectors[vector_count],
                       expected[vector_count]);
      if (fields == 3) vector_count = vector_count + 1;
    end
    $fclose(file);

    checked = 0; mismatches = 0;
    repeat (3) @(posedge clk);
    rst_n = 1'b1;
    for (issued = 0; issued < vector_count; issued = issued + 1) begin
      @(negedge clk);
      start = 1'b1; x_word = x_vectors[issued]; y_word = y_vectors[issued];
    end
    @(negedge clk) start = 1'b0;
    repeat (PIPELINE_DRAIN_CYCLES) @(posedge clk);
    $display("%0d vectors, %0d checked, %0d mismatches", vector_count, checked, mismatches);
    if (mismatches == 0 && checked == vector_count) $display("PASS"); else $display("FAIL");
    $finish;
  end
endmodule
