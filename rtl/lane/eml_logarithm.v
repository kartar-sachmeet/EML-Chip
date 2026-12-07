// Log(b) = ln|b| + i arg b as two wide floats, as the model's logarithm().
`include "eml_lane_wide.vh"

module eml_logarithm (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] real_part,
    input  wire [`PART_BITS-1:0] imaginary_part,
    output wire [`WIDE_BITS-1:0] magnitude,  // ln|b|, at LOGARITHM_LATENCY
    output wire [`WIDE_BITS-1:0] angle       // arg b, at LOGARITHM_LATENCY
);
    `include "eml_lane_parameters.vh"
    `include "eml_lane_schedule.vh"
    localparam EXPONENT = `WIDE_EXPONENT_BITS;
    localparam SIGNIFICAND = `WIDE_SIGNIFICAND_BITS;
    localparam KEY_BITS = EXPONENT_BITS + MANTISSA_BITS;
    localparam SQUARE_BITS = 2 * SIGNIFICAND_BITS;
    localparam SQUARE_EXTRA_BITS = SQUARE_FRACTION_BITS - 2 * MANTISSA_BITS;
    localparam ALIGNED_SQUARE_BITS = SQUARE_BITS + SQUARE_EXTRA_BITS;
    localparam SUM_SQUARE_BITS = ALIGNED_SQUARE_BITS + 1;  // |b|^2 / 2^(2u) is in [1, 8)
    localparam OFFSET_BITS = SUM_SQUARE_BITS + 1;  // signed x
    localparam LOG_TABLE_SHIFT = SQUARE_FRACTION_BITS - LOG_TABLE_POSITION_BITS;
    localparam RATIO_PRODUCT_BITS = SIGNIFICAND_BITS + 36;
    localparam RATIO_FRACTION = MANTISSA_BITS + TABLE_VALUE_BITS;
    localparam HALF_LOG_FIXED_BITS = LOG_FRACTION_BITS + 2;
    localparam TERM_BITS = EXPONENT + HALF_LN2_BITS + 1;  // k ln2 / 2, |k| < 2^12
    localparam SUM_BITS = TERM_BITS + 1;
    localparam ANGLE_BITS = PI_FIXED_BITS + 1;

    // ---------------------------------------------------------------- stage 0: order the parts
    wire real_sign, real_zero, real_nan, imaginary_sign, imaginary_zero, imaginary_nan;
    wire [10:0] real_exponent, imaginary_exponent;
    wire [22:0] real_mantissa, imaginary_mantissa;
    part_decoder decode_real (.word(real_part), .sign(real_sign), .exponent(real_exponent),
                              .mantissa(real_mantissa), .is_zero(real_zero), .is_special(), .is_nan(real_nan),
                              .is_infinite(), .unbiased(), .significand());
    part_decoder decode_imaginary (.word(imaginary_part), .sign(imaginary_sign), .exponent(imaginary_exponent),
                                   .mantissa(imaginary_mantissa), .is_zero(imaginary_zero), .is_special(),
                                   .is_nan(imaginary_nan), .is_infinite(), .unbiased(), .significand());
    // Magnitude order with subnormals as zero, as Part.magnitude_key.
    wire [KEY_BITS-1:0] real_key = {real_exponent, real_zero ? {MANTISSA_BITS{1'b0}} : real_mantissa};
    wire [KEY_BITS-1:0] imaginary_key = {imaginary_exponent, imaginary_zero ? {MANTISSA_BITS{1'b0}} : imaginary_mantissa};
    wire imaginary_is_larger = imaginary_key > real_key;

    reg [`PART_BITS-1:0] larger_word, smaller_word;
    reg any_nan, both_zero, larger_is_imaginary, real_is_negative, angle_is_negative;
    always @(posedge clock) begin
        larger_word <= imaginary_is_larger ? imaginary_part : real_part;
        smaller_word <= imaginary_is_larger ? real_part : imaginary_part;
        any_nan <= real_nan || imaginary_nan;
        both_zero <= real_zero && imaginary_zero;
        larger_is_imaginary <= imaginary_is_larger;
        real_is_negative <= real_sign;
        angle_is_negative <= imaginary_sign && !imaginary_zero;
    end

    // ---------------------------------------------------------------- PARTS_ORDERED
    wire larger_infinite, smaller_infinite, smaller_zero;
    wire signed [11:0] larger_unbiased, smaller_unbiased;
    wire [22:0] larger_mantissa;
    wire [SIGNIFICAND_BITS-1:0] larger_significand, smaller_significand;
    part_decoder decode_larger (.word(larger_word), .sign(), .exponent(), .mantissa(larger_mantissa),
                                .is_zero(), .is_special(), .is_nan(), .is_infinite(larger_infinite),
                                .unbiased(larger_unbiased), .significand(larger_significand));
    part_decoder decode_smaller (.word(smaller_word), .sign(), .exponent(), .mantissa(), .is_zero(smaller_zero),
                                 .is_special(), .is_nan(), .is_infinite(smaller_infinite),
                                 .unbiased(smaller_unbiased), .significand(smaller_significand));
    wire [11:0] exponent_gap = larger_unbiased - smaller_unbiased;  // >= 0 by the ordering

    // Flags every later stage needs, from here on.
    localparam FLAG_BITS = 8;
    wire [FLAG_BITS-1:0] flags = {any_nan, both_zero, larger_infinite, smaller_infinite, smaller_zero,
                                  larger_is_imaginary, real_is_negative, angle_is_negative};

    // ================================================================ ln|b|
    // |b|^2 / 2^(2u), u the larger part's exponent: both squares exactly, the smaller aligned.
    wire [SQUARE_BITS-1:0] larger_square, smaller_square;
    pipelined_multiplier #(.A_BITS(SIGNIFICAND_BITS), .B_BITS(SIGNIFICAND_BITS)) square_larger (
        clock, larger_significand, larger_significand, larger_square);
    pipelined_multiplier #(.A_BITS(SIGNIFICAND_BITS), .B_BITS(SIGNIFICAND_BITS)) square_smaller (
        clock, smaller_significand, smaller_significand, smaller_square);
    wire [6:0] square_shift = smaller_zero || exponent_gap >= ALIGNED_SQUARE_BITS / 2 ? ALIGNED_SQUARE_BITS
                                                                                   : {exponent_gap[5:0], 1'b0};
    wire [6:0] square_shift_at_squares;
    delay_line #(.WIDTH(7), .DEPTH(MULTIPLY_LATENCY)) shift_to_squares (clock, square_shift, square_shift_at_squares);
    reg [ALIGNED_SQUARE_BITS-1:0] larger_term, smaller_term;
    reg [SUM_SQUARE_BITS-1:0] square;
    always @(posedge clock) begin
        larger_term <= {larger_square, {SQUARE_EXTRA_BITS{1'b0}}};
        smaller_term <= {smaller_square, {SQUARE_EXTRA_BITS{1'b0}}} >> square_shift_at_squares;
        square <= larger_term + smaller_term;
    end

    // SQUARE_READY: |b|^2 = 2^octave (1 + x) with x in [-1/4, 1/2).
    wire [1:0] top_octave = square[SUM_SQUARE_BITS-1] ? 2'd2 : square[SUM_SQUARE_BITS-2] ? 2'd1 : 2'd0;
    wire halves = square[SQUARE_FRACTION_BITS - 1 + top_octave];  // 1 + x >= 1.5: use the next octave
    wire [1:0] octave = top_octave + halves;
    reg signed [OFFSET_BITS-1:0] offset;
    reg [1:0] octave_1;
    always @(posedge clock) begin
        offset <= $signed({1'b0, square}) - $signed({{(OFFSET_BITS - 1){1'b0}}, 1'b1} << (SQUARE_FRACTION_BITS + octave));
        octave_1 <= octave;
    end
    wire signed [11:0] larger_unbiased_at_offset;
    delay_line #(.WIDTH(12), .DEPTH(SQUARE_READY + 1 - PARTS_ORDERED)) exponent_to_offset (
        clock, larger_unbiased, larger_unbiased_at_offset);
    // Position of x + 1/2 in the table domain [-1/2, 1/2).
    wire signed [OFFSET_BITS-1:0] scaled_offset = offset >>> (LOG_TABLE_SHIFT + octave_1);
    reg [LOG_TABLE_POSITION_BITS-1:0] log_position;
    reg [SUM_SQUARE_BITS-1:0] offset_magnitude;
    reg offset_negative;
    reg [1:0] octave_2;
    reg signed [EXPONENT-1:0] exponent_term;  // k = 2u + octave
    always @(posedge clock) begin
        log_position <= scaled_offset[LOG_TABLE_POSITION_BITS-1:0] + (1'b1 << (LOG_TABLE_POSITION_BITS - 1));
        offset_magnitude <= offset < 0 ? -offset : offset;
        offset_negative <= offset < 0;
        octave_2 <= octave_1;
        exponent_term <= 2 * larger_unbiased_at_offset + $signed({1'b0, octave_1});
    end

    // LOG_POSITION_READY: G(x) = ln(1 + x) / x from the table; x as a wide float meanwhile.
    wire [35:0] log_ratio;
    quadratic_table #(
        .INDEX_BITS(LOG_TABLE_INDEX_BITS), .POSITION_BITS(LOG_TABLE_POSITION_BITS),
        .DROPPED_BITS(LOG_TABLE_DROPPED_BITS), .FRACTION_BITS(LOG_TABLE_FRACTION_BITS),
        .C0_BITS(LOG_TABLE_C0_BITS), .C1_BITS(LOG_TABLE_C1_BITS), .C2_BITS(LOG_TABLE_C2_BITS),
        .HAS_ENDPOINT(LOG_TABLE_HAS_ENDPOINT), .ENDPOINT_VALUE(LOG_TABLE_ENDPOINT_VALUE),
        .ROM_FILE(LOG_TABLE_ROM_FILE)
    ) log_table (clock, {1'b0, log_position}, log_ratio);
    wire [SIGNIFICAND-1:0] offset_significand;
    wire [6:0] offset_leading_one;
    normalizer #(.INPUT_BITS(SUM_SQUARE_BITS), .POSITION_BITS(7)) normalize_offset (
        clock, offset_magnitude, offset_significand, offset_leading_one);
    wire [2:0] sign_octave_at_offset;
    delay_line #(.WIDTH(3), .DEPTH(NORMALIZE_LATENCY)) offset_sign_to_normalized (
        clock, {offset_negative, octave_2}, sign_octave_at_offset);
    wire [EXPONENT-1:0] offset_exponent = offset_leading_one - SQUARE_FRACTION_BITS - sign_octave_at_offset[1:0];
    wire [`WIDE_BITS-1:0] offset_wide_at_ratio;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(TABLE_LATENCY)) offset_to_ratio (
        clock, `WIDE_FINITE(sign_octave_at_offset[2], offset_exponent, offset_significand), offset_wide_at_ratio);
    wire [SIGNIFICAND-1:0] ratio_significand;
    wire [5:0] ratio_leading_one;
    normalizer #(.INPUT_BITS(36), .POSITION_BITS(6)) normalize_log_ratio (
        clock, log_ratio, ratio_significand, ratio_leading_one);
    // The table holds G with TABLE_VALUE_BITS fraction bits; reading it with one more halves it.
    wire [EXPONENT-1:0] log_ratio_exponent = ratio_leading_one - (TABLE_VALUE_BITS + 1);
    wire [`WIDE_BITS-1:0] half_log;  // x G(x) / 2 = ln(1 + x) / 2
    wide_multiplier times_log_ratio (
        clock, offset_wide_at_ratio, `WIDE_FINITE(1'b0, log_ratio_exponent, ratio_significand), half_log);

    // k ln 2 / 2, ready long before half_log.
    wire signed [TERM_BITS-1:0] octave_term;
    pipelined_multiplier #(.A_BITS(EXPONENT), .B_BITS(HALF_LN2_BITS + 1), .SIGNED(1)) times_half_ln2 (
        clock, exponent_term, {1'b0, HALF_LN2}, octave_term);
    wire signed [TERM_BITS-1:0] octave_term_at_sum;
    delay_line #(.WIDTH(TERM_BITS), .DEPTH(HALF_LOG_READY + 1 - (LOG_POSITION_READY + MULTIPLY_LATENCY))) term_to_sum (
        clock, octave_term, octave_term_at_sum);
    wire exponent_term_is_zero_at_end;
    delay_line #(.WIDTH(1), .DEPTH(LOG_MAGNITUDE_LATENCY - 1 - LOG_POSITION_READY)) term_zero_to_end (
        clock, exponent_term == 0, exponent_term_is_zero_at_end);

    // HALF_LOG_READY: (k ln 2 + x G(x)) / 2 in fixed point, then back to a wide float.
    wire [HALF_LOG_FIXED_BITS-1:0] half_log_fixed_magnitude;
    wide_to_fixed #(.FRACTION_BITS(LOG_FRACTION_BITS), .OUTPUT_BITS(HALF_LOG_FIXED_BITS)) half_log_to_fixed (
        half_log, half_log_fixed_magnitude);
    reg signed [HALF_LOG_FIXED_BITS:0] half_log_fixed;
    reg signed [SUM_BITS-1:0] log_sum;
    reg [SUM_BITS-1:0] log_sum_magnitude;
    reg log_sum_negative;
    always @(posedge clock) begin
        half_log_fixed <= `WIDE_SIGN(half_log) ? -$signed({1'b0, half_log_fixed_magnitude})
                                               : $signed({1'b0, half_log_fixed_magnitude});
        log_sum <= octave_term_at_sum + half_log_fixed;
        log_sum_magnitude <= log_sum < 0 ? -log_sum : log_sum;
        log_sum_negative <= log_sum < 0;
    end
    wire [SIGNIFICAND-1:0] log_sum_significand;
    wire [6:0] log_sum_leading_one;
    normalizer #(.INPUT_BITS(SUM_BITS), .POSITION_BITS(7)) normalize_log_sum (
        clock, log_sum_magnitude, log_sum_significand, log_sum_leading_one);
    wire log_sum_negative_at_end;
    delay_line #(.WIDTH(1), .DEPTH(NORMALIZE_LATENCY)) log_sign_to_end (clock, log_sum_negative, log_sum_negative_at_end);
    wire [EXPONENT-1:0] log_sum_exponent = log_sum_leading_one - LOG_FRACTION_BITS;
    wire [`WIDE_BITS-1:0] half_log_at_end;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(3 + NORMALIZE_LATENCY)) half_log_to_end (clock, half_log, half_log_at_end);
    wire [FLAG_BITS-1:0] flags_at_magnitude;
    delay_line #(.WIDTH(FLAG_BITS), .DEPTH(LOG_MAGNITUDE_LATENCY - 1 - PARTS_ORDERED)) flags_to_magnitude (
        clock, flags, flags_at_magnitude);

    reg [`WIDE_BITS-1:0] log_magnitude;
    always @(posedge clock) begin
        if (flags_at_magnitude[7])
            log_magnitude <= `WIDE_NAN_VALUE;
        else if (flags_at_magnitude[6])
            log_magnitude <= `WIDE_INFINITY(1'b1);
        else if (flags_at_magnitude[5])
            log_magnitude <= `WIDE_INFINITY(1'b0);
        else if (exponent_term_is_zero_at_end)
            log_magnitude <= half_log_at_end;  // keeps its relative accuracy however close |b| is to 1
        else
            log_magnitude <= `WIDE_FINITE(log_sum_negative_at_end, log_sum_exponent, log_sum_significand);
    end
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(LOGARITHM_LATENCY - LOG_MAGNITUDE_LATENCY)) magnitude_to_output (
        clock, log_magnitude, magnitude);

    // ================================================================ arg b
    // r = smaller / larger = smaller significand * (1 / larger significand), from a table.
    wire [35:0] reciprocal;
    quadratic_table #(
        .INDEX_BITS(RECIPROCAL_TABLE_INDEX_BITS), .POSITION_BITS(RECIPROCAL_TABLE_POSITION_BITS),
        .DROPPED_BITS(RECIPROCAL_TABLE_DROPPED_BITS), .FRACTION_BITS(RECIPROCAL_TABLE_FRACTION_BITS),
        .C0_BITS(RECIPROCAL_TABLE_C0_BITS), .C1_BITS(RECIPROCAL_TABLE_C1_BITS),
        .C2_BITS(RECIPROCAL_TABLE_C2_BITS), .HAS_ENDPOINT(RECIPROCAL_TABLE_HAS_ENDPOINT),
        .ENDPOINT_VALUE(RECIPROCAL_TABLE_ENDPOINT_VALUE), .ROM_FILE(RECIPROCAL_TABLE_ROM_FILE)
    ) reciprocal_table (clock, {1'b0, larger_mantissa}, reciprocal);
    wire [SIGNIFICAND_BITS-1:0] smaller_significand_at_reciprocal;
    delay_line #(.WIDTH(SIGNIFICAND_BITS), .DEPTH(TABLE_LATENCY)) smaller_to_reciprocal (
        clock, smaller_significand, smaller_significand_at_reciprocal);
    wire [RATIO_PRODUCT_BITS-1:0] ratio_product;
    pipelined_multiplier #(.A_BITS(SIGNIFICAND_BITS), .B_BITS(36)) times_reciprocal (
        clock, smaller_significand_at_reciprocal, reciprocal, ratio_product);
    wire [SIGNIFICAND-1:0] ratio_product_significand;
    wire [5:0] ratio_product_leading_one;
    normalizer #(.INPUT_BITS(RATIO_PRODUCT_BITS), .POSITION_BITS(6)) normalize_ratio (
        clock, ratio_product, ratio_product_significand, ratio_product_leading_one);
    wire [11:0] gap_at_ratio;
    delay_line #(.WIDTH(12), .DEPTH(RATIO_READY - 1 - PARTS_ORDERED)) gap_to_ratio (clock, exponent_gap, gap_at_ratio);
    wire [FLAG_BITS-1:0] flags_at_ratio;
    delay_line #(.WIDTH(FLAG_BITS), .DEPTH(RATIO_READY - 1 - PARTS_ORDERED)) flags_to_ratio (
        clock, flags, flags_at_ratio);
    wire [EXPONENT-1:0] ratio_exponent = $signed({1'b0, ratio_product_leading_one}) - RATIO_FRACTION
                                         - $signed({1'b0, gap_at_ratio});
    reg [`WIDE_BITS-1:0] ratio;
    always @(posedge clock) begin
        if (flags_at_ratio[5])  // larger infinite: r is 1 when both are, 0 otherwise
            ratio <= flags_at_ratio[4] ? `WIDE_ONE_VALUE : `WIDE_ZERO_VALUE;
        else if (flags_at_ratio[3])
            ratio <= `WIDE_ZERO_VALUE;
        else
            ratio <= `WIDE_FINITE(1'b0, ratio_exponent, ratio_product_significand);
    end

    // RATIO_READY: atan r = r A(r), A(r) = atan(r) / r from a table at min(r, 1).
    wire [RATIO_FRACTION_BITS+1:0] ratio_fixed;
    wide_to_fixed #(.FRACTION_BITS(RATIO_FRACTION_BITS), .OUTPUT_BITS(RATIO_FRACTION_BITS + 2)) ratio_to_fixed (
        ratio, ratio_fixed);
    reg [RATIO_FRACTION_BITS:0] atan_position;  // {r >= 1, r}
    always @(posedge clock)
        atan_position <= ratio_fixed >= {1'b1, {RATIO_FRACTION_BITS{1'b0}}} ? {1'b1, {RATIO_FRACTION_BITS{1'b0}}}
                                                                   : {1'b0, ratio_fixed[RATIO_FRACTION_BITS-1:0]};
    wire [35:0] atan_ratio;
    quadratic_table #(
        .INDEX_BITS(ATAN_TABLE_INDEX_BITS), .POSITION_BITS(ATAN_TABLE_POSITION_BITS),
        .DROPPED_BITS(ATAN_TABLE_DROPPED_BITS), .FRACTION_BITS(ATAN_TABLE_FRACTION_BITS),
        .C0_BITS(ATAN_TABLE_C0_BITS), .C1_BITS(ATAN_TABLE_C1_BITS), .C2_BITS(ATAN_TABLE_C2_BITS),
        .HAS_ENDPOINT(ATAN_TABLE_HAS_ENDPOINT), .ENDPOINT_VALUE(ATAN_TABLE_ENDPOINT_VALUE),
        .ROM_FILE(ATAN_TABLE_ROM_FILE)
    ) atan_table (clock, atan_position, atan_ratio);
    wire [SIGNIFICAND-1:0] atan_significand;
    wire [5:0] atan_leading_one;
    normalizer #(.INPUT_BITS(36), .POSITION_BITS(6)) normalize_atan (clock, atan_ratio, atan_significand, atan_leading_one);
    wire [EXPONENT-1:0] atan_exponent = atan_leading_one - TABLE_VALUE_BITS;
    wire [`WIDE_BITS-1:0] ratio_at_atan;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(1 + TABLE_LATENCY + NORMALIZE_LATENCY)) ratio_to_atan (
        clock, ratio, ratio_at_atan);
    wire [`WIDE_BITS-1:0] base_angle;  // atan r: the angle from the nearer axis
    wide_multiplier times_atan_ratio (
        clock, ratio_at_atan, `WIDE_FINITE(1'b0, atan_exponent, atan_significand), base_angle);

    // BASE_ANGLE_READY: fold into the octant. The angle is K + a or K - a with K one of pi/2, pi.
    wire [FLAG_BITS-1:0] flags_at_base;
    delay_line #(.WIDTH(FLAG_BITS), .DEPTH(BASE_ANGLE_READY + 1 - PARTS_ORDERED)) flags_to_base (
        clock, flags, flags_at_base);
    wire larger_is_imaginary_at_base = flags_at_base[2];
    wire real_is_negative_at_base = flags_at_base[1];
    wire [LOG_FRACTION_BITS+1:0] base_fixed;
    wide_to_fixed #(.FRACTION_BITS(LOG_FRACTION_BITS), .OUTPUT_BITS(LOG_FRACTION_BITS + 2)) base_to_fixed (
        base_angle, base_fixed);
    reg [LOG_FRACTION_BITS+1:0] base_fixed_1;
    always @(posedge clock) base_fixed_1 <= base_fixed;
    reg [ANGLE_BITS-1:0] folded_angle;
    always @(posedge clock) begin
        case ({larger_is_imaginary_at_base, real_is_negative_at_base})
            2'b10: folded_angle <= HALF_PI_FIXED - base_fixed_1;
            2'b01: folded_angle <= PI_FIXED - base_fixed_1;
            default: folded_angle <= HALF_PI_FIXED + base_fixed_1;  // 2'b00 takes the direct path
        endcase
    end
    wire [SIGNIFICAND-1:0] folded_significand;
    wire [5:0] folded_leading_one;
    normalizer #(.INPUT_BITS(ANGLE_BITS), .POSITION_BITS(6)) normalize_folded (
        clock, folded_angle, folded_significand, folded_leading_one);
    wire [EXPONENT-1:0] folded_exponent = folded_leading_one - LOG_FRACTION_BITS;
    wire [`WIDE_BITS-1:0] base_at_end;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(2 + NORMALIZE_LATENCY)) base_to_end (clock, base_angle, base_at_end);
    wire [FLAG_BITS-1:0] flags_at_angle;
    delay_line #(.WIDTH(FLAG_BITS), .DEPTH(1 + NORMALIZE_LATENCY)) flags_to_angle (clock, flags_at_base, flags_at_angle);
    wire negative_at_angle = flags_at_angle[0];
    wire direct = !flags_at_angle[2] && !flags_at_angle[1];

    reg [`WIDE_BITS-1:0] argument;
    always @(posedge clock) begin
        if (flags_at_angle[7])
            argument <= `WIDE_NAN_VALUE;
        else if (flags_at_angle[6])
            argument <= `WIDE_ZERO_VALUE;
        else if (direct)
            argument <= negative_at_angle && !`WIDE_IS_ZERO(base_at_end) ? `WIDE_NEGATED(base_at_end) : base_at_end;
        else
            argument <= `WIDE_FINITE(negative_at_angle, folded_exponent, folded_significand);
    end
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(LOGARITHM_LATENCY - ARGUMENT_LATENCY)) angle_to_output (
        clock, argument, angle);
endmodule
