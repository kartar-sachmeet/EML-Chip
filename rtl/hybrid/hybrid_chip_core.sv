// SPDX-License-Identifier: Apache-2.0
//
// wafer.space GF180MCU `chip_core` padring wrapper for `hybrid_ternary_eml_top`.
//
// Pin mapping (compatible with hardwired-classifier/chip/src/chip_top.sv):
//   input_in[0]   pixel_valid      high while clocking in 196 pixel bits (pixel 0 first)
//   input_in[1]   pixel_in         pixel bit
//   input_in[2]   read_low_byte    0 -> bidir_out[12:5] shows bf16 EML high byte, 1 -> low byte
//   bidir[3:0]    digit            classified digit (0..9)
//   bidir[4]      digit_valid      one-cycle pulse 5 cycles after last pixel
//   bidir[12:5]   eml_byte_out     bfloat16 softmax numerator exp((score[c]-max)/4) byte
//   bidir[16:13]  eml_out_class    class index (0..9) matching eml_byte_out
//   bidir[17]     eml_out_valid    high while each of the 10 EML softmax outputs streams out
//   analog[...]   reserved for optional GF180 subthreshold auto-zeroed analog softmax test cell

`default_nettype none

module hybrid_chip_core #(
    parameter NUM_INPUT_PADS  = 12,
    parameter NUM_BIDIR_PADS  = 24,
    parameter NUM_ANALOG_PADS = 2
) (
    `ifdef USE_POWER_PINS
    inout  wire VDD,
    inout  wire VSS,
    `endif

    input  wire clk,
    input  wire rst_n,

    input  wire [NUM_INPUT_PADS-1:0]  input_in,
    output wire [NUM_INPUT_PADS-1:0]  input_pu,
    output wire [NUM_INPUT_PADS-1:0]  input_pd,

    input  wire [NUM_BIDIR_PADS-1:0]  bidir_in,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_out,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_oe,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_cs,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_sl,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_ie,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_pu,
    output wire [NUM_BIDIR_PADS-1:0]  bidir_pd,

    inout  wire [NUM_ANALOG_PADS-1:0] analog
);
    assign input_pu = '0;
    assign input_pd = '1;

    assign bidir_oe = '1;
    assign bidir_cs = '0;
    assign bidir_sl = '0;
    assign bidir_ie = ~bidir_oe;
    assign bidir_pu = '0;
    assign bidir_pd = '0;

    wire _unused = &{bidir_in, input_in[NUM_INPUT_PADS-1:3]};

    // Two-stage synchronous reset release (avoids high-fanout pad reset in OpenROAD CTS).
    reg [1:0] reset_release;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) reset_release <= 2'b00;
        else        reset_release <= {reset_release[0], 1'b1};
    end
    wire core_rst_n = reset_release[1];

    // Capture input pads in flops to isolate pad hold-delay buffers from core critical paths.
    reg pixel_valid_q, pixel_in_q, read_low_byte_q;
    always @(posedge clk or negedge core_rst_n) begin
        if (!core_rst_n) begin
            pixel_valid_q   <= 1'b0;
            pixel_in_q      <= 1'b0;
            read_low_byte_q <= 1'b0;
        end else begin
            pixel_valid_q   <= input_in[0];
            pixel_in_q      <= input_in[1];
            read_low_byte_q <= input_in[2];
        end
    end

    wire [3:0]  digit;
    wire        digit_valid;
    wire [5:0]  winning_score;
    wire        eml_out_valid;
    wire [3:0]  eml_out_class;
    wire [15:0] eml_out_word;
    wire        eml_out_is_direct;
    wire        softmax_busy;

    hybrid_ternary_eml_top hybrid_core (
        .clk               (clk),
        .rst_n             (core_rst_n),
        .pixel_valid       (pixel_valid_q),
        .pixel_in          (pixel_in_q),
        .eml_direct_start  (1'b0),
        .eml_direct_x      (16'h0000),
        .eml_direct_y      (16'h3F80),
        .digit             (digit),
        .digit_valid       (digit_valid),
        .winning_score     (winning_score),
        .eml_out_valid     (eml_out_valid),
        .eml_out_class     (eml_out_class),
        .eml_out_word      (eml_out_word),
        .eml_out_is_direct (eml_out_is_direct),
        .softmax_busy      (softmax_busy)
    );

    wire [7:0] eml_byte = read_low_byte_q ? eml_out_word[7:0] : eml_out_word[15:8];
    assign bidir_out = {
        {(NUM_BIDIR_PADS - 18){1'b0}},
        eml_out_valid,
        eml_out_class,
        eml_byte,
        digit_valid,
        digit
    };
endmodule

`default_nettype wire
