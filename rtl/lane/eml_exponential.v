// exp(a) = e^ar (cos ai + i sin ai) as two wide floats, as the model's exponential().
`include "eml_lane_wide.vh"

// e^ar = 2^(ar log2 e): the integer part of the power is the exponent, 2^fraction a table.
module exp_magnitude (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] real_part,
    output reg  [`WIDE_BITS-1:0] magnitude
);
    `include "eml_lane_parameters.vh"
    `include "eml_lane_schedule.vh"
    localparam PRODUCT_BITS = SIGNIFICAND_BITS + LOG2E_BITS;
    // significand * LOG2E has this many fraction bits beyond the power's at exponent 0.
    localparam PRODUCT_SHIFT = MANTISSA_BITS + LOG2E_FRACTION_BITS - POWER_FRACTION_BITS;
    // Largest exponent that reaches the table is EXP_OVERFLOW_EXPONENT - 1, so the shift
    // before rounding is at least this, which bounds the kept bits.
    localparam MIN_SHIFT_LESS_ONE = PRODUCT_SHIFT - (EXP_OVERFLOW_EXPONENT - 1) - 1;
    localparam TRUNCATED_BITS = PRODUCT_BITS - MIN_SHIFT_LESS_ONE;
    localparam EXPONENT_ALL_ONES = (1 << EXPONENT_BITS) - 1;
    localparam EXPONENT = `WIDE_EXPONENT_BITS;
    localparam [2:0] KIND_COMPUTE = 3'd0, KIND_NAN = 3'd1, KIND_INFINITE = 3'd2, KIND_ZERO = 3'd3,
                     KIND_ONE = 3'd4;

    wire sign, is_zero, is_nan, is_infinite;
    wire signed [11:0] unbiased;
    wire [SIGNIFICAND_BITS-1:0] significand;
    part_decoder decoded (.word(real_part), .sign(sign), .exponent(), .mantissa(), .is_zero(is_zero),
                          .is_special(), .is_nan(is_nan), .is_infinite(is_infinite), .unbiased(unbiased),
                          .significand(significand));
    wire saturates = is_infinite || unbiased >= EXP_OVERFLOW_EXPONENT;
    wire [2:0] input_kind = is_nan ? KIND_NAN
                          : saturates ? (sign ? KIND_ZERO : KIND_INFINITE)
                          : is_zero ? KIND_ONE : KIND_COMPUTE;
    // Round (P + 2^(s-1)) >> s computed as ((P >> (s-1)) + 1) >> 1; shifts past P give 0.
    wire signed [12:0] shift_less_one = PRODUCT_SHIFT - 1 - unbiased;
    wire [6:0] clamped_shift = shift_less_one > PRODUCT_BITS ? PRODUCT_BITS : shift_less_one[6:0];

    wire [PRODUCT_BITS-1:0] product;
    pipelined_multiplier #(.A_BITS(SIGNIFICAND_BITS), .B_BITS(LOG2E_BITS)) times_log2e (
        clock, significand, LOG2E, product);
    wire [10:0] at_product;
    delay_line #(.WIDTH(11), .DEPTH(MULTIPLY_LATENCY)) to_product (
        clock, {input_kind, sign, clamped_shift}, at_product);

    reg [TRUNCATED_BITS-1:0] truncated;
    reg [2:0] kind_1;
    reg sign_1;
    always @(posedge clock) begin
        truncated <= product >> at_product[6:0];
        {kind_1, sign_1} <= at_product[10:7];
    end
    wire [TRUNCATED_BITS-1:0] rounded = (truncated + 1'b1) >> 1;
    reg signed [TRUNCATED_BITS:0] power;
    reg [2:0] kind_2;
    always @(posedge clock) begin
        power <= sign_1 ? -$signed({1'b0, rounded}) : $signed({1'b0, rounded});
        kind_2 <= kind_1;
    end

    // POWER_READY: split the power, catch exponents beyond the format, look up 2^fraction.
    wire signed [EXPONENT-1:0] integer_part = power >>> POWER_FRACTION_BITS;
    wire [POWER_FRACTION_BITS-1:0] fraction = power[POWER_FRACTION_BITS-1:0];
    wire signed [EXPONENT:0] biased = integer_part + EXPONENT_BIAS;
    wire [2:0] kind = kind_2 != KIND_COMPUTE ? kind_2
                    : biased >= EXPONENT_ALL_ONES ? KIND_INFINITE
                    : biased <= 0 ? KIND_ZERO : KIND_COMPUTE;
    wire [35:0] power_of_two;
    quadratic_table #(
        .INDEX_BITS(EXP2_TABLE_INDEX_BITS), .POSITION_BITS(EXP2_TABLE_POSITION_BITS),
        .DROPPED_BITS(EXP2_TABLE_DROPPED_BITS), .FRACTION_BITS(EXP2_TABLE_FRACTION_BITS),
        .C0_BITS(EXP2_TABLE_C0_BITS), .C1_BITS(EXP2_TABLE_C1_BITS), .C2_BITS(EXP2_TABLE_C2_BITS),
        .HAS_ENDPOINT(EXP2_TABLE_HAS_ENDPOINT), .ENDPOINT_VALUE(EXP2_TABLE_ENDPOINT_VALUE),
        .ROM_FILE(EXP2_TABLE_ROM_FILE)
    ) exp2_table (clock, {1'b0, fraction}, power_of_two);

    wire [`WIDE_SIGNIFICAND_BITS-1:0] power_significand;
    wire [5:0] leading_one;
    normalizer #(.INPUT_BITS(36), .POSITION_BITS(6)) normalize (clock, power_of_two, power_significand, leading_one);
    wire [EXPONENT+2:0] at_normalized;
    delay_line #(.WIDTH(EXPONENT + 3), .DEPTH(TABLE_LATENCY + NORMALIZE_LATENCY)) to_normalized (
        clock, {kind, integer_part}, at_normalized);
    wire signed [EXPONENT-1:0] integer_at_normalized = at_normalized[EXPONENT-1:0];
    wire [EXPONENT-1:0] exponent = integer_at_normalized + $signed({1'b0, leading_one}) - TABLE_VALUE_BITS;

    always @(posedge clock) begin
        case (at_normalized[EXPONENT+2:EXPONENT])
            KIND_NAN: magnitude <= `WIDE_NAN_VALUE;
            KIND_INFINITE: magnitude <= `WIDE_INFINITY(1'b0);
            KIND_ZERO: magnitude <= `WIDE_ZERO_VALUE;
            KIND_ONE: magnitude <= `WIDE_ONE_VALUE;
            default: magnitude <= `WIDE_FINITE(1'b0, exponent, power_significand);
        endcase
    end
endmodule


// cos ai and sin ai. |ai| / (pi/2) is the quadrant and the position p in it;
// sin(pi/2 p) = p S(p) rises through the quadrant and cos(pi/2 p) = (1 - p) S(1 - p) falls,
// both from one dual-port table.
module cos_sin (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] imaginary_part,
    output reg  [`WIDE_BITS-1:0] cosine,
    output reg  [`WIDE_BITS-1:0] sine
);
    `include "eml_lane_parameters.vh"
    `include "eml_lane_schedule.vh"
    localparam PRODUCT_BITS = SIGNIFICAND_BITS + INV_2PI_BITS;
    localparam QUARTER_TURN_BITS = QUARTER_POSITION_BITS + 2;  // quadrant and position
    localparam FALLING_BITS = QUARTER_POSITION_BITS + 1;  // 1 - p reaches 1
    localparam TABLE_SHIFT = QUARTER_POSITION_BITS - SINE_TABLE_POSITION_BITS;
    localparam EXPONENT = `WIDE_EXPONENT_BITS;
    localparam SIGNIFICAND = `WIDE_SIGNIFICAND_BITS;
    localparam [1:0] KIND_COMPUTE = 2'd0, KIND_NAN = 2'd1, KIND_ZERO = 2'd2, KIND_TINY = 2'd3;

    wire sign, is_zero, is_special;
    wire signed [11:0] unbiased;
    wire [SIGNIFICAND_BITS-1:0] significand;
    part_decoder decoded (.word(imaginary_part), .sign(sign), .exponent(), .mantissa(), .is_zero(is_zero),
                          .is_special(is_special), .is_nan(), .is_infinite(), .unbiased(unbiased),
                          .significand(significand));
    wire [1:0] kind = is_special || unbiased > TRIG_MAX_EXPONENT ? KIND_NAN
                    : is_zero ? KIND_ZERO
                    : unbiased <= TRIG_TINY_EXPONENT ? KIND_TINY : KIND_COMPUTE;
    // Below 2^-15, sin ai = ai: the input itself as a wide float.
    wire signed [EXPONENT-1:0] input_exponent = unbiased;
    wire [`WIDE_BITS-1:0] tiny_sine = `WIDE_FINITE(sign, input_exponent,
                                                   {significand, {(SIGNIFICAND - SIGNIFICAND_BITS){1'b0}}});
    wire [`WIDE_BITS-1:0] tiny_sine_at_end;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(COS_SIN_LATENCY - 1)) to_end (clock, tiny_sine, tiny_sine_at_end);

    // Quarter turns of |ai| with QUARTER_POSITION_BITS fraction bits; whole turns drop off the top.
    wire signed [12:0] turn_shift = QUARTER_TURN_SHIFT - unbiased;
    wire [4:0] shift = kind == KIND_COMPUTE ? turn_shift[4:0] : 5'd0;
    wire [PRODUCT_BITS-1:0] product;
    pipelined_multiplier #(.A_BITS(SIGNIFICAND_BITS), .B_BITS(INV_2PI_BITS)) times_inverse_two_pi (
        clock, significand, INV_2PI, product);
    wire [7:0] at_product;
    delay_line #(.WIDTH(8), .DEPTH(MULTIPLY_LATENCY)) to_product (clock, {kind, sign, shift}, at_product);

    reg [QUARTER_TURN_BITS-1:0] quarter_turns;
    reg [2:0] kind_sign_1;
    always @(posedge clock) begin
        quarter_turns <= product >> at_product[4:0];
        kind_sign_1 <= at_product[7:5];
    end
    reg [FALLING_BITS-1:0] rising, falling;
    reg [1:0] quadrant;
    reg [2:0] kind_sign_2;
    always @(posedge clock) begin
        rising <= {1'b0, quarter_turns[QUARTER_POSITION_BITS-1:0]};
        falling <= ({{(FALLING_BITS - 1){1'b0}}, 1'b1} << QUARTER_POSITION_BITS)
                   - {1'b0, quarter_turns[QUARTER_POSITION_BITS-1:0]};
        quadrant <= quarter_turns[QUARTER_TURN_BITS-1 -: 2];
        kind_sign_2 <= kind_sign_1;
    end

    // QUARTER_POSITION_READY: S(p) and S(1 - p); the positions as wide floats meanwhile.
    wire [SINE_TABLE_POSITION_BITS:0] rising_table_position = rising[FALLING_BITS-1:TABLE_SHIFT];
    wire [SINE_TABLE_POSITION_BITS:0] falling_table_position = falling[FALLING_BITS-1:TABLE_SHIFT];
    wire [71:0] factors;
    quadratic_table #(
        .INDEX_BITS(SINE_TABLE_INDEX_BITS), .POSITION_BITS(SINE_TABLE_POSITION_BITS),
        .DROPPED_BITS(SINE_TABLE_DROPPED_BITS), .FRACTION_BITS(SINE_TABLE_FRACTION_BITS),
        .C0_BITS(SINE_TABLE_C0_BITS), .C1_BITS(SINE_TABLE_C1_BITS), .C2_BITS(SINE_TABLE_C2_BITS),
        .HAS_ENDPOINT(SINE_TABLE_HAS_ENDPOINT), .ENDPOINT_VALUE(SINE_TABLE_ENDPOINT_VALUE),
        .ROM_FILE(SINE_TABLE_ROM_FILE), .LOOKUPS(2)
    ) sine_table (clock, {falling_table_position, rising_table_position}, factors);

    wire [SIGNIFICAND-1:0] rising_significand, falling_significand;
    wire [5:0] rising_leading_one, falling_leading_one;
    normalizer #(.INPUT_BITS(FALLING_BITS), .POSITION_BITS(6)) normalize_rising (
        clock, rising, rising_significand, rising_leading_one);
    normalizer #(.INPUT_BITS(FALLING_BITS), .POSITION_BITS(6)) normalize_falling (
        clock, falling, falling_significand, falling_leading_one);
    wire [EXPONENT-1:0] rising_exponent = rising_leading_one - QUARTER_POSITION_BITS;
    wire [EXPONENT-1:0] falling_exponent = falling_leading_one - QUARTER_POSITION_BITS;
    wire [`WIDE_BITS-1:0] rising_position, falling_position;
    delay_line #(.WIDTH(2 * `WIDE_BITS), .DEPTH(TABLE_LATENCY)) positions_to_factors (
        clock,
        {`WIDE_FINITE(1'b0, rising_exponent, rising_significand),
         `WIDE_FINITE(1'b0, falling_exponent, falling_significand)},
        {rising_position, falling_position});

    wire [SIGNIFICAND-1:0] rising_factor_significand, falling_factor_significand;
    wire [5:0] rising_factor_leading_one, falling_factor_leading_one;
    normalizer #(.INPUT_BITS(36), .POSITION_BITS(6)) normalize_rising_factor (
        clock, factors[35:0], rising_factor_significand, rising_factor_leading_one);
    normalizer #(.INPUT_BITS(36), .POSITION_BITS(6)) normalize_falling_factor (
        clock, factors[71:36], falling_factor_significand, falling_factor_leading_one);
    wire [EXPONENT-1:0] rising_factor_exponent = rising_factor_leading_one - TABLE_VALUE_BITS;
    wire [EXPONENT-1:0] falling_factor_exponent = falling_factor_leading_one - TABLE_VALUE_BITS;

    wire [`WIDE_BITS-1:0] rising_value, falling_value;
    wide_multiplier rising_product (
        clock, rising_position, `WIDE_FINITE(1'b0, rising_factor_exponent, rising_factor_significand),
        rising_value);
    wire [`WIDE_BITS-1:0] falling_factor = `WIDE_FINITE(1'b0, falling_factor_exponent, falling_factor_significand);
    wide_multiplier falling_product (clock, falling_position, falling_factor, falling_value);

    wire [4:0] at_values;
    delay_line #(.WIDTH(5), .DEPTH(TABLE_LATENCY + NORMALIZE_LATENCY + WIDE_MULTIPLY_LATENCY)) to_values (
        clock, {kind_sign_2, quadrant}, at_values);
    wire [1:0] kind_at_values = at_values[4:3];
    wire negative_angle = at_values[2];

    // Quadrant q of |ai| turns (sin, cos) of p into those of |ai|; sin is odd in ai.
    reg [`WIDE_BITS-1:0] rotated_sine, rotated_cosine;
    always @* begin
        case (at_values[1:0])
            2'd0: begin rotated_sine = rising_value; rotated_cosine = falling_value; end
            2'd1: begin rotated_sine = falling_value; rotated_cosine = `WIDE_NEGATED(rising_value); end
            2'd2: begin rotated_sine = `WIDE_NEGATED(rising_value); rotated_cosine = `WIDE_NEGATED(falling_value); end
            default: begin rotated_sine = `WIDE_NEGATED(falling_value); rotated_cosine = rising_value; end
        endcase
    end
    always @(posedge clock) begin
        case (kind_at_values)
            KIND_NAN: begin cosine <= `WIDE_NAN_VALUE; sine <= `WIDE_NAN_VALUE; end
            KIND_ZERO: begin cosine <= `WIDE_ONE_VALUE; sine <= `WIDE_ZERO_VALUE; end
            KIND_TINY: begin cosine <= `WIDE_ONE_VALUE; sine <= tiny_sine_at_end; end
            default: begin
                cosine <= rotated_cosine;
                sine <= negative_angle ? `WIDE_NEGATED(rotated_sine) : rotated_sine;
            end
        endcase
    end
endmodule


module eml_exponential (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] real_part,
    input  wire [`PART_BITS-1:0] imaginary_part,
    output wire [`WIDE_BITS-1:0] real_term,
    output wire [`WIDE_BITS-1:0] imaginary_term
);
    `include "eml_lane_parameters.vh"
    `include "eml_lane_schedule.vh"
    wire [`WIDE_BITS-1:0] magnitude, cosine, sine;
    exp_magnitude magnitude_path (clock, real_part, magnitude);
    cos_sin angle_path (clock, imaginary_part, cosine, sine);

    // cos_sin is the longer path (COS_SIN_LATENCY > EXP_MAGNITUDE_LATENCY).
    wire [`WIDE_BITS-1:0] magnitude_at_angle;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(COS_SIN_LATENCY - EXP_MAGNITUDE_LATENCY)) to_angle (
        clock, magnitude, magnitude_at_angle);
    wire imaginary_is_nan = &imaginary_part[`PART_BITS-2 -: EXPONENT_BITS] && imaginary_part[MANTISSA_BITS-1:0] != 0;
    wire imaginary_is_nan_at_angle;
    delay_line #(.WIDTH(1), .DEPTH(COS_SIN_LATENCY)) nan_to_angle (clock, imaginary_is_nan, imaginary_is_nan_at_angle);

    // e^ar underflowed: the product is zero even where cos and sin are NaN, unless ai is NaN.
    wire underflowed = `WIDE_IS_ZERO(magnitude_at_angle) && !imaginary_is_nan_at_angle;
    wide_multiplier real_product (clock, magnitude_at_angle, underflowed ? `WIDE_ZERO_VALUE : cosine, real_term);
    wide_multiplier imaginary_product (clock, magnitude_at_angle, underflowed ? `WIDE_ZERO_VALUE : sine,
                                       imaginary_term);
endmodule
