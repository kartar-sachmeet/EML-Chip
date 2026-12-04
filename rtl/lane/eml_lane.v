// One complex eml lane: eml(a, b) = exp(a) - Log(b) on e11m23 parts, one result per cycle,
// LANE_LATENCY cycles after its operands. Bit-exact with model/complex_eml_model.py.
`include "eml_lane_wide.vh"

module eml_lane (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] a_real,
    input  wire [`PART_BITS-1:0] a_imaginary,
    input  wire [`PART_BITS-1:0] b_real,
    input  wire [`PART_BITS-1:0] b_imaginary,
    output wire [`PART_BITS-1:0] result_real,
    output wire [`PART_BITS-1:0] result_imaginary
);
    `include "eml_lane_schedule.vh"
    wire [`WIDE_BITS-1:0] exp_real, exp_imaginary, log_magnitude, log_angle;
    eml_exponential exponential (clock, a_real, a_imaginary, exp_real, exp_imaginary);
    eml_logarithm logarithm (clock, b_real, b_imaginary, log_magnitude, log_angle);

    wire [`WIDE_BITS-1:0] exp_real_ready, exp_imaginary_ready, log_magnitude_ready, log_angle_ready;
    delay_line #(.WIDTH(2 * `WIDE_BITS), .DEPTH(TERMS_READY - EXPONENTIAL_LATENCY)) exponential_to_terms (
        clock, {exp_real, exp_imaginary}, {exp_real_ready, exp_imaginary_ready});
    delay_line #(.WIDTH(2 * `WIDE_BITS), .DEPTH(TERMS_READY - LOGARITHM_LATENCY)) logarithm_to_terms (
        clock, {log_magnitude, log_angle}, {log_magnitude_ready, log_angle_ready});

    round_sum real_sum (clock, exp_real_ready, `WIDE_NEGATED(log_magnitude_ready), result_real);
    round_sum imaginary_sum (clock, exp_imaginary_ready, `WIDE_NEGATED(log_angle_ready), result_imaginary);
endmodule
