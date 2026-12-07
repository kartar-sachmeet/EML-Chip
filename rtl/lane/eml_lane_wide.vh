// The lane's internal float, the RTL form of the model's Wide:
//   {nan, infinite, sign, exponent (two's complement), significand}
// value = (-1)^sign * significand * 2^(exponent - WIDE_SIGNIFICAND_BITS + 1). A zero
// significand is zero whatever the exponent; the model gives zeros a sentinel exponent that
// only matters for ordering, which round_sum handles with an explicit zero test.
`ifndef EML_LANE_WIDE_VH
`define EML_LANE_WIDE_VH
`include "eml_lane_formats.vh"

`define WIDE_BITS (3 + `WIDE_EXPONENT_BITS + `WIDE_SIGNIFICAND_BITS)
`define WIDE_NAN(w) w[`WIDE_BITS - 1]
`define WIDE_INFINITE(w) w[`WIDE_BITS - 2]
`define WIDE_SIGN(w) w[`WIDE_BITS - 3]
`define WIDE_EXPONENT(w) w[`WIDE_EXPONENT_BITS + `WIDE_SIGNIFICAND_BITS - 1 : `WIDE_SIGNIFICAND_BITS]
`define WIDE_SIGNIFICAND(w) w[`WIDE_SIGNIFICAND_BITS - 1 : 0]
`define WIDE_IS_ZERO(w) (!`WIDE_NAN(w) && !`WIDE_INFINITE(w) && `WIDE_SIGNIFICAND(w) == 0)

`define WIDE_FINITE(sign, exponent, significand) {2'b00, sign, exponent, significand}
`define WIDE_NAN_VALUE {1'b1, {(`WIDE_BITS - 1){1'b0}}}
`define WIDE_INFINITY(sign) {2'b01, sign, {(`WIDE_EXPONENT_BITS + `WIDE_SIGNIFICAND_BITS){1'b0}}}
`define WIDE_ZERO_VALUE {(`WIDE_BITS){1'b0}}
`define WIDE_ONE_VALUE {3'b000, {(`WIDE_EXPONENT_BITS){1'b0}}, 1'b1, {(`WIDE_SIGNIFICAND_BITS - 1){1'b0}}}
`define WIDE_NEGATED(w) {w[`WIDE_BITS - 1 : `WIDE_BITS - 2], ~w[`WIDE_BITS - 3], w[`WIDE_BITS - 4 : 0]}
`endif
