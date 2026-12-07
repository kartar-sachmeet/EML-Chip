// Simulation-only top: the lane plus separate exponential and logarithm instances, so the
// testbench can compare their intermediates with the model as well as the final words.
`include "eml_lane_wide.vh"

module eml_lane_test_top (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] a_real,
    input  wire [`PART_BITS-1:0] a_imaginary,
    input  wire [`PART_BITS-1:0] b_real,
    input  wire [`PART_BITS-1:0] b_imaginary,
    output wire [`PART_BITS-1:0] result_real,
    output wire [`PART_BITS-1:0] result_imaginary,
    output wire [`WIDE_BITS-1:0] exp_real,
    output wire [`WIDE_BITS-1:0] exp_imaginary,
    output wire [`WIDE_BITS-1:0] log_magnitude,
    output wire [`WIDE_BITS-1:0] log_angle,
    output wire [7:0]            lane_latency,
    output wire [7:0]            exponential_latency,
    output wire [7:0]            logarithm_latency
);
    `include "eml_lane_schedule.vh"
    eml_lane lane (clock, a_real, a_imaginary, b_real, b_imaginary, result_real, result_imaginary);
    eml_exponential exponential (clock, a_real, a_imaginary, exp_real, exp_imaginary);
    eml_logarithm logarithm (clock, b_real, b_imaginary, log_magnitude, log_angle);
    assign lane_latency = LANE_LATENCY;
    assign exponential_latency = EXPONENTIAL_LATENCY;
    assign logarithm_latency = LOGARITHM_LATENCY;
endmodule
