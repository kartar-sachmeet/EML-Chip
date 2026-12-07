// eml(x, y) = exp(x) - ln(y) on bfloat16 words, matching model/eml_model.py bit for bit.
//
// The lookup tables include the constant products. Four stages separate the arithmetic:
//   1. decode; |x| to fixed point and scale by log2(e); ln table lookup and scale by ln(2)
//   2. exp table lookup; normalise ln(y) to a floating-point operand
//   3. align the smaller operand and add or subtract
//   4. normalise, round to nearest even, pack, apply special values
// The result is combinational in the cycle `done` is high; the memory that issued the
// operation latches it, so the unit holds no result register of its own.
module eml_unit (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        start,
  input  wire [15:0] x_word,
  input  wire [15:0] y_word,
  output wire        done,
  output wire [15:0] result,
  output wire        busy
);
  `include "eml_constants.vh"

  localparam EXPONENT_WIDTH = 10;    // signed; holds every operand exponent and the zero sentinel
  localparam POWER_WIDTH = 18;       // signed x*log2(e) with EXP_TABLE_INDEX_BITS fraction bits
  localparam [7:0] EXPONENT_ALL_ONES = 8'hFF;
  localparam signed [EXPONENT_WIDTH-1:0] ZERO_EXPONENT = ZERO_OPERAND_EXPONENT;
  localparam signed [EXPONENT_WIDTH:0] OVERFLOW_BIASED = 255;

  // ---------------------------------------------------------------- stage 1
  wire       x_sign = x_word[15];
  wire [7:0] x_exponent = x_word[14:7];
  wire [6:0] x_mantissa = x_word[6:0];
  wire       y_sign = y_word[15];
  wire [7:0] y_exponent = y_word[14:7];
  wire [6:0] y_mantissa = y_word[6:0];

  wire signed [EXPONENT_WIDTH-1:0] x_unbiased = $signed({2'b0, x_exponent}) - EXPONENT_BIAS;
  wire x_special = x_exponent == EXPONENT_ALL_ONES;
  wire x_zero = x_exponent == 8'd0;
  wire x_out_of_range = x_unbiased >= EXP_INPUT_OVERFLOW_EXPONENT;

  // The original fixed-point conversion truncates small inputs before scaling.
  wire [7:0] x_sig = {1'b1, x_mantissa};
  // At biased exponent 121 the input significand already has 13 fraction bits.
  wire small_input = x_exponent < 121;
  wire [7:0] shift_small = 8'd121 - x_exponent;
  wire [7:0] table_sig = small_input ? x_sig >> shift_small : x_sig;
  wire [17:0] exp_product;
  eml_exp_product scale_sig (.index(table_sig), .value(exp_product));
  // For ordinary inputs, exponents 121 through 133 select shifts 12 through 0.
  wire [3:0] product_shift = small_input ? 4'd12 : 8'd133 - x_exponent;
  wire [17:0] with_round_bit = exp_product >> product_shift;
  wire [17:0] power_magnitude = {1'b0, with_round_bit[17:1]} + with_round_bit[0];
  wire [POWER_WIDTH-1:0] power = x_sign ? -power_magnitude : power_magnitude;

  // Separate the integer and fractional contributions before multiplying by ln(2).
  wire [31:0] ln_fraction;
  wire [23:0] ln_exponent_high;
  wire [19:0] ln_exponent_low;
  eml_ln_fraction scale_fraction (.index(y_mantissa), .value(ln_fraction));
  eml_ln_exponent_high scale_high (.index(y_exponent[7:4]), .value(ln_exponent_high));
  eml_ln_exponent_low scale_low (.index(y_exponent[3:0]), .value(ln_exponent_low));
  wire ln_negative = y_exponent < EXPONENT_BIAS;
  wire [23:0] ln_integer = ln_exponent_high + ln_exponent_low + ln_fraction[31:16];
  wire [38:0] ln_signed = {ln_integer[22:0], ln_fraction[15:0]};
  wire [LN_PRODUCT_BITS-1:0] y_ln_magnitude = ln_negative ? -ln_signed : ln_signed;

  reg                     s1_valid;
  reg [POWER_WIDTH-1:0]   s1_power;
  reg                     s1_exp_nan, s1_exp_infinite, s1_exp_zero, s1_exp_one;
  reg [LN_PRODUCT_BITS-1:0] s1_ln_magnitude;
  reg                     s1_ln_sign, s1_ln_nan, s1_ln_infinite, s1_ln_zero;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) s1_valid <= 1'b0;
    else        s1_valid <= start;
  end

  always @(posedge clk) begin
    s1_power <= power;
    s1_exp_nan <= x_special && x_mantissa != 7'd0;
    s1_exp_infinite <= !x_sign && (x_special ? x_mantissa == 7'd0 : !x_zero && x_out_of_range);
    s1_exp_zero <= x_sign && (x_special ? x_mantissa == 7'd0 : !x_zero && x_out_of_range);
    s1_exp_one <= x_zero;
    s1_ln_magnitude <= y_ln_magnitude;
    s1_ln_sign <= ln_negative;  // ln(0) = -infinity
    s1_ln_nan <= (y_exponent == EXPONENT_ALL_ONES && (y_mantissa != 7'd0 || y_sign))
                 || (y_sign && y_exponent != 8'd0);
    s1_ln_infinite <= y_exponent == EXPONENT_ALL_ONES || y_exponent == 8'd0;
    s1_ln_zero <= y_exponent == EXPONENT_BIAS && y_mantissa == 0;
  end

  // ---------------------------------------------------------------- stage 2
  wire signed [EXPONENT_WIDTH-1:0] power_integer = $signed(s1_power) >>> EXP_TABLE_INDEX_BITS;
  wire signed [EXPONENT_WIDTH:0] power_biased = power_integer + EXPONENT_BIAS;
  wire [EXP_TABLE_FRACTION_BITS-1:0] exp2_fraction;
  eml_exp2_table exp2_table (.index(s1_power[EXP_TABLE_INDEX_BITS-1:0]), .value(exp2_fraction));

  // Only an ordinary x goes through the table; the flags already cover every other case.
  wire exp_regular = !(s1_exp_nan || s1_exp_infinite || s1_exp_zero || s1_exp_one);
  wire exp_overflow = exp_regular && power_biased >= OVERFLOW_BIASED;
  wire exp_underflow = exp_regular && power_biased <= 0;
  wire [SIGNIFICAND_BITS-1:0] exp_significand =
      {1'b1, exp2_fraction, {(SIGNIFICAND_BITS - 1 - EXP_TABLE_FRACTION_BITS){1'b0}}};

  // Normalise ln(y): the leading one becomes bit SIGNIFICAND_BITS-1 of the significand.
  wire [5:0] ln_leading_zeros = count_leading_zeros(s1_ln_magnitude);
  wire [LN_PRODUCT_BITS-1:0] ln_normalised = s1_ln_magnitude << ln_leading_zeros;

  function [5:0] count_leading_zeros(input [LN_PRODUCT_BITS-1:0] value);
    integer bit_index;
    begin
      count_leading_zeros = LN_PRODUCT_BITS;
      for (bit_index = 0; bit_index < LN_PRODUCT_BITS; bit_index = bit_index + 1)
        if (value[bit_index]) count_leading_zeros = LN_PRODUCT_BITS - 1 - bit_index;
    end
  endfunction

  reg                              s2_valid;
  reg                              s2_result_nan, s2_result_positive_infinity, s2_result_negative_infinity;
  reg signed [EXPONENT_WIDTH-1:0]  s2_exp_exponent, s2_ln_exponent;
  reg [SIGNIFICAND_BITS-1:0]       s2_exp_significand, s2_ln_significand;
  reg                              s2_negated_ln_sign;

  wire exp_infinite = s1_exp_infinite || exp_overflow;
  wire exp_zero = s1_exp_zero || exp_underflow;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) s2_valid <= 1'b0;
    else        s2_valid <= s1_valid;
  end

  always @(posedge clk) begin
    s2_result_nan <= s1_exp_nan || s1_ln_nan || (exp_infinite && s1_ln_infinite && !s1_ln_sign);
    s2_result_positive_infinity <= exp_infinite || (s1_ln_infinite && s1_ln_sign);
    s2_result_negative_infinity <= s1_ln_infinite && !s1_ln_sign;
    s2_exp_exponent <= s1_exp_one ? 0 : exp_zero ? ZERO_EXPONENT : power_integer;
    s2_exp_significand <= s1_exp_one ? (1 << (SIGNIFICAND_BITS - 1)) : exp_zero ? 0 : exp_significand;
    s2_ln_exponent <= s1_ln_zero ? ZERO_EXPONENT
                      : $signed(LN_PRODUCT_BITS - 1 - LN_PRODUCT_FRACTION_BITS) - $signed({4'b0, ln_leading_zeros});
    s2_ln_significand <= s1_ln_zero ? 0 : ln_normalised[LN_PRODUCT_BITS-1 -: SIGNIFICAND_BITS];
    s2_negated_ln_sign <= !s1_ln_sign;
  end

  // ---------------------------------------------------------------- stage 3
  // exp(x) is never negative, so subtracting ln(y) is adding an operand of the opposite sign.
  wire exp_is_larger = s2_exp_exponent > s2_ln_exponent
                       || (s2_exp_exponent == s2_ln_exponent && s2_exp_significand >= s2_ln_significand);
  wire signed [EXPONENT_WIDTH-1:0] larger_exponent = exp_is_larger ? s2_exp_exponent : s2_ln_exponent;
  wire [SIGNIFICAND_BITS-1:0] larger_significand = exp_is_larger ? s2_exp_significand : s2_ln_significand;
  wire [SIGNIFICAND_BITS-1:0] smaller_significand = exp_is_larger ? s2_ln_significand : s2_exp_significand;
  wire larger_sign = exp_is_larger ? 1'b0 : s2_negated_ln_sign;
  wire signs_differ = s2_negated_ln_sign;

  // Compute both distances in parallel with the magnitude comparison. Any
  // shift of 32 or more can use 31, which already discards every data bit.
  wire [EXPONENT_WIDTH-1:0] exp_gap = s2_exp_exponent - s2_ln_exponent;
  wire [EXPONENT_WIDTH-1:0] ln_gap = s2_ln_exponent - s2_exp_exponent;
  wire [4:0] exp_shift = |exp_gap[EXPONENT_WIDTH-1:5] ? 5'd31 : exp_gap[4:0];
  wire [4:0] ln_shift = |ln_gap[EXPONENT_WIDTH-1:5] ? 5'd31 : ln_gap[4:0];
  wire [4:0] alignment = exp_is_larger ? exp_shift : ln_shift;
  wire [EXTENDED_BITS-1:0] smaller_extended = {smaller_significand, {EXTRA_ALIGNMENT_BITS{1'b0}}};
  wire [EXTENDED_BITS-1:0] smaller_shifted = smaller_extended >> alignment;
  wire [EXTENDED_BITS-1:0] discarded_mask = ~({EXTENDED_BITS{1'b1}} << alignment);
  wire alignment_lost_bits = |(smaller_extended & discarded_mask);
  wire [EXTENDED_BITS-1:0] smaller_aligned = smaller_shifted | alignment_lost_bits;
  wire [EXTENDED_BITS-1:0] larger_extended = {larger_significand, {EXTRA_ALIGNMENT_BITS{1'b0}}};
  wire [EXTENDED_BITS:0] addend = {1'b0, smaller_aligned} ^ {(EXTENDED_BITS+1){signs_differ}};
  wire [EXTENDED_BITS:0] total = {1'b0, larger_extended} + addend + signs_differ;

  reg                             s3_valid;
  reg                             s3_result_nan, s3_result_positive_infinity, s3_result_negative_infinity;
  reg [EXTENDED_BITS:0]           s3_total;
  reg signed [EXPONENT_WIDTH-1:0] s3_exponent;
  reg                             s3_sign;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) s3_valid <= 1'b0;
    else        s3_valid <= s2_valid;
  end

  always @(posedge clk) begin
    s3_result_nan <= s2_result_nan;
    s3_result_positive_infinity <= s2_result_positive_infinity;
    s3_result_negative_infinity <= s2_result_negative_infinity;
    s3_total <= total;
    s3_exponent <= larger_exponent;
    s3_sign <= larger_sign;
  end

  // ---------------------------------------------------------------- stage 4
  wire carried = s3_total[EXTENDED_BITS];
  wire [4:0] total_leading_zeros = count_total_leading_zeros(s3_total[EXTENDED_BITS-1:0]);
  wire [EXTENDED_BITS-1:0] normalised = carried
      ? {s3_total[EXTENDED_BITS:2], s3_total[1] | s3_total[0]}
      : s3_total[EXTENDED_BITS-1:0] << total_leading_zeros;
  wire signed [EXPONENT_WIDTH+1:0] normalised_exponent = carried
      ? s3_exponent + 1
      : s3_exponent - $signed({1'b0, total_leading_zeros});

  function [4:0] count_total_leading_zeros(input [EXTENDED_BITS-1:0] value);
    integer bit_index;
    begin
      count_total_leading_zeros = EXTENDED_BITS;
      for (bit_index = 0; bit_index < EXTENDED_BITS; bit_index = bit_index + 1)
        if (value[bit_index]) count_total_leading_zeros = EXTENDED_BITS - 1 - bit_index;
    end
  endfunction

  wire [RESULT_SIGNIFICAND_BITS-1:0] kept = normalised[EXTENDED_BITS-1 -: RESULT_SIGNIFICAND_BITS];
  wire round_bit = normalised[ROUNDED_AWAY_BITS-1];
  wire sticky = |normalised[ROUNDED_AWAY_BITS-2:0];
  wire round_up = round_bit && (sticky || kept[0]);
  wire [RESULT_SIGNIFICAND_BITS:0] rounded = kept + round_up;
  wire rounding_carried = rounded[RESULT_SIGNIFICAND_BITS];
  wire signed [EXPONENT_WIDTH+1:0] biased_exponent = normalised_exponent + rounding_carried + EXPONENT_BIAS;
  wire [MANTISSA_BITS-1:0] mantissa = rounding_carried ? {MANTISSA_BITS{1'b0}} : rounded[MANTISSA_BITS-1:0];

  reg [15:0] packed_result;
  always @(*) begin
    if (s3_result_nan)                    packed_result = CANONICAL_NAN;
    else if (s3_result_positive_infinity) packed_result = POSITIVE_INFINITY;
    else if (s3_result_negative_infinity) packed_result = NEGATIVE_INFINITY;
    else if (s3_total == 0)               packed_result = 16'h0000;
    else if (biased_exponent >= 255)      packed_result = {s3_sign, 15'h7F80};
    else if (biased_exponent <= 0)        packed_result = {s3_sign, 15'h0000};
    else                                  packed_result = {s3_sign, biased_exponent[7:0], mantissa};
  end

  assign done = s3_valid;
  assign result = packed_result;
  assign busy = s1_valid || s2_valid || s3_valid;
endmodule
