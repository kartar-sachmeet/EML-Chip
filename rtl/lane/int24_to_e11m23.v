// Lossless signed 24-bit integer -> 35-bit e11m23 float converter with power-of-2 scale.
// Computes e11m23(val_in * 2^exp_shift) bit-exact with `complex_eml_model.to_word()`.
`include "eml_lane_wide.vh"

module int24_to_e11m23 (
    input  wire signed [23:0]       val_in,
    input  wire signed [7:0]        exp_shift,
    output reg  [`PART_BITS-1:0]    float_out
);
    `include "eml_lane_parameters.vh"

    wire        sign = val_in[23];
    wire [23:0] mag  = sign ? (~val_in + 24'd1) : val_in;

    reg [4:0]  msb;
    reg [23:0] shifted;
    integer i;
    always @(*) begin
        msb = 5'd0;
        shifted = 24'd0;
        for (i = 0; i < 24; i = i + 1) begin
            if (mag[i]) msb = i[4:0];
        end
        if (val_in == 24'sd0) begin
            float_out = {`PART_BITS{1'b0}};
        end else begin
            // Shift leading 1 into bit 23; bits [22:0] become the 23-bit mantissa.
            shifted = mag << (5'd23 - msb);
            float_out = {
                sign,
                11'd1023 + {6'd0, msb} + {{3{exp_shift[7]}}, exp_shift},
                shifted[22:0]
            };
        end
    end
endmodule
