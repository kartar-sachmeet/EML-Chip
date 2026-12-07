// Real-only e11m23 EML lane: eml(a, b) = exp(a) - ln(b) for real inputs (b >= 0).
// Drops cos/sin/atan/arg and |b|^2 squarers -> ~3.4x fewer DSPs and 30-cycle latency (vs 49).
`include "eml_lane_wide.vh"

module eml_real_logarithm (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] b_real,
    output reg  [`WIDE_BITS-1:0] ln_b
);
    `include "eml_lane_parameters.vh"
    `include "eml_lane_schedule.vh"

    localparam EXPONENT = `WIDE_EXPONENT_BITS;
    localparam SIGNIFICAND = `WIDE_SIGNIFICAND_BITS;
    localparam LOG_FIXED_BITS = LOG_FRACTION_BITS + 2;
    localparam TERM_BITS = EXPONENT + HALF_LN2_BITS + 1;
    localparam SUM_BITS = TERM_BITS + 1;

    localparam REAL_LOG_POS_READY = 1;
    localparam REAL_LOG_PROD_READY = REAL_LOG_POS_READY + TABLE_LATENCY + NORMALIZE_LATENCY + WIDE_MULTIPLY_LATENCY;
    localparam REAL_LOG_LATENCY = REAL_LOG_PROD_READY + 3 + NORMALIZE_LATENCY + 1;

    // Stage 0: decode b_real = 2^u * (1.m), write as 2^k * (1 + x) with x in [-1/4, 1/2).
    wire b_sign, b_zero, b_nan, b_inf;
    wire signed [11:0] b_unbiased;
    wire [22:0] b_mantissa;
    part_decoder decode_b (
        .word(b_real), .sign(b_sign), .exponent(), .mantissa(b_mantissa),
        .is_zero(b_zero), .is_special(), .is_nan(b_nan), .is_infinite(b_inf),
        .unbiased(b_unbiased), .significand()
    );

    // If 1.m >= 1.5 (b_mantissa[22] == 1), shift up one octave: k = u + 1, x = (1.m)/2 - 1 in [-1/4, 0).
    // Otherwise k = u, x = 0.m in [0, 1/2). Represent x with 24 fraction bits.
    wire halves = b_mantissa[22];
    wire signed [24:0] x_pos = {2'b00, b_mantissa, 1'b0};             //  0.m * 2^24 in [0, 2^23)
    wire signed [24:0] x_neg = {2'b01, b_mantissa} - 25'sd16777216;   // ((1.m)/2 - 1) * 2^24 in [-2^22, 0)
    wire signed [24:0] x_fixed = halves ? x_neg : x_pos;

    reg [LOG_TABLE_POSITION_BITS-1:0] log_position;
    reg [24:0]                        x_mag;
    reg                               x_is_neg;
    reg signed [EXPONENT-1:0]         k_term;       // 2 * k so k*ln2 = (2k) * (ln2/2)
    reg [2:0]                         flags_s1;     // {is_nan_or_neg, is_zero, is_inf}

    always @(posedge clock) begin
        log_position <= x_fixed[LOG_TABLE_POSITION_BITS-1:0] + (1'b1 << (LOG_TABLE_POSITION_BITS - 1));
        x_mag        <= x_fixed < 0 ? -x_fixed : x_fixed;
        x_is_neg     <= x_fixed < 0;
        k_term       <= (b_unbiased + (halves ? 12'sd1 : 12'sd0)) <<< 1;
        flags_s1     <= {b_nan || (b_sign && !b_zero), b_zero, b_inf};
    end

    // Table lookup G(x) = ln(1 + x) / x in parallel with normalising x
    wire [35:0] log_ratio;
    quadratic_table #(
        .INDEX_BITS(LOG_TABLE_INDEX_BITS), .POSITION_BITS(LOG_TABLE_POSITION_BITS),
        .DROPPED_BITS(LOG_TABLE_DROPPED_BITS), .FRACTION_BITS(LOG_TABLE_FRACTION_BITS),
        .C0_BITS(LOG_TABLE_C0_BITS), .C1_BITS(LOG_TABLE_C1_BITS), .C2_BITS(LOG_TABLE_C2_BITS),
        .HAS_ENDPOINT(LOG_TABLE_HAS_ENDPOINT), .ENDPOINT_VALUE(LOG_TABLE_ENDPOINT_VALUE),
        .ROM_FILE(LOG_TABLE_ROM_FILE)
    ) log_table (clock, {1'b0, log_position}, log_ratio);

    wire [SIGNIFICAND-1:0] x_sig;
    wire [4:0]             x_lead;
    normalizer #(.INPUT_BITS(25), .POSITION_BITS(5)) norm_x (clock, x_mag, x_sig, x_lead);
    wire x_neg_at_norm;
    delay_line #(.WIDTH(1), .DEPTH(NORMALIZE_LATENCY)) x_sign_delay (clock, x_is_neg, x_neg_at_norm);
    wire [EXPONENT-1:0] x_exp = x_lead - 13'd24;
    wire [`WIDE_BITS-1:0] x_wide_at_ratio;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(TABLE_LATENCY)) x_to_ratio (
        clock, `WIDE_FINITE(x_neg_at_norm, x_exp, x_sig), x_wide_at_ratio);

    wire [SIGNIFICAND-1:0] ratio_sig;
    wire [5:0]             ratio_lead;
    normalizer #(.INPUT_BITS(36), .POSITION_BITS(6)) norm_ratio (clock, log_ratio, ratio_sig, ratio_lead);
    wire [EXPONENT-1:0] ratio_exp = ratio_lead - TABLE_VALUE_BITS;

    wire [`WIDE_BITS-1:0] ln1px;
    wide_multiplier times_ratio (clock, x_wide_at_ratio, `WIDE_FINITE(1'b0, ratio_exp, ratio_sig), ln1px);

    // k * ln(2) = (2k) * (ln2 / 2)
    wire signed [TERM_BITS-1:0] k_ln2;
    pipelined_multiplier #(.A_BITS(EXPONENT), .B_BITS(HALF_LN2_BITS + 1), .SIGNED(1)) times_ln2 (
        clock, k_term, {1'b0, HALF_LN2}, k_ln2);
    wire signed [TERM_BITS-1:0] k_ln2_at_sum;
    delay_line #(.WIDTH(TERM_BITS), .DEPTH(REAL_LOG_PROD_READY + 1 - (REAL_LOG_POS_READY + MULTIPLY_LATENCY))) k_delay (
        clock, k_ln2, k_ln2_at_sum);
    wire k_zero_at_end;
    delay_line #(.WIDTH(1), .DEPTH(REAL_LOG_LATENCY - 1 - REAL_LOG_POS_READY)) k_zero_delay (
        clock, k_term == 0, k_zero_at_end);

    wire [LOG_FIXED_BITS-1:0] ln1px_fixed_mag;
    wide_to_fixed #(.FRACTION_BITS(LOG_FRACTION_BITS), .OUTPUT_BITS(LOG_FIXED_BITS)) ln1px_to_fixed (
        ln1px, ln1px_fixed_mag);
    reg signed [LOG_FIXED_BITS:0] ln1px_fixed;
    reg signed [SUM_BITS-1:0]     log_sum;
    reg [SUM_BITS-1:0]            log_sum_mag;
    reg                           log_sum_neg;
    always @(posedge clock) begin
        ln1px_fixed <= `WIDE_SIGN(ln1px) ? -$signed({1'b0, ln1px_fixed_mag})
                                         : $signed({1'b0, ln1px_fixed_mag});
        log_sum     <= k_ln2_at_sum + ln1px_fixed;
        log_sum_mag <= log_sum < 0 ? -log_sum : log_sum;
        log_sum_neg <= log_sum < 0;
    end

    wire [SIGNIFICAND-1:0] sum_sig;
    wire [6:0]             sum_lead;
    normalizer #(.INPUT_BITS(SUM_BITS), .POSITION_BITS(7)) norm_sum (clock, log_sum_mag, sum_sig, sum_lead);
    wire sum_neg_at_end;
    delay_line #(.WIDTH(1), .DEPTH(NORMALIZE_LATENCY)) sum_sign_delay (clock, log_sum_neg, sum_neg_at_end);
    wire [EXPONENT-1:0] sum_exp = sum_lead - LOG_FRACTION_BITS;

    wire [`WIDE_BITS-1:0] ln1px_at_end;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(3 + NORMALIZE_LATENCY)) ln1px_delay (clock, ln1px, ln1px_at_end);
    wire [2:0] flags_at_end;
    delay_line #(.WIDTH(3), .DEPTH(REAL_LOG_LATENCY - 1 - REAL_LOG_POS_READY)) flags_delay (
        clock, flags_s1, flags_at_end);

    always @(posedge clock) begin
        if (flags_at_end[2])      ln_b <= `WIDE_NAN_VALUE;
        else if (flags_at_end[1]) ln_b <= `WIDE_INFINITY(1'b1);
        else if (flags_at_end[0]) ln_b <= `WIDE_INFINITY(1'b0);
        else if (k_zero_at_end)   ln_b <= ln1px_at_end;
        else                      ln_b <= `WIDE_FINITE(sum_neg_at_end, sum_exp, sum_sig);
    end
endmodule


module eml_real_lane (
    input  wire                  clock,
    input  wire [`PART_BITS-1:0] a_real,
    input  wire [`PART_BITS-1:0] b_real,
    output wire [`PART_BITS-1:0] result_real,
    output wire [7:0]            real_lane_latency
);
    `include "eml_lane_schedule.vh"
    localparam REAL_LOG_LATENCY = 1 + TABLE_LATENCY + NORMALIZE_LATENCY + WIDE_MULTIPLY_LATENCY
                                  + 3 + NORMALIZE_LATENCY + 1;
    localparam REAL_TERMS_READY = EXP_MAGNITUDE_LATENCY > REAL_LOG_LATENCY
                                  ? EXP_MAGNITUDE_LATENCY : REAL_LOG_LATENCY;

    wire [`WIDE_BITS-1:0] exp_a, ln_b;
    exp_magnitude exp_inst (clock, a_real, exp_a);
    eml_real_logarithm log_inst (clock, b_real, ln_b);

    wire [`WIDE_BITS-1:0] exp_ready, ln_ready;
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(REAL_TERMS_READY - EXP_MAGNITUDE_LATENCY)) align_exp (
        clock, exp_a, exp_ready);
    delay_line #(.WIDTH(`WIDE_BITS), .DEPTH(REAL_TERMS_READY - REAL_LOG_LATENCY)) align_ln (
        clock, ln_b, ln_ready);

    round_sum diff (clock, exp_ready, `WIDE_NEGATED(ln_ready), result_real);
    assign real_lane_latency = REAL_TERMS_READY + ROUND_SUM_LATENCY;
endmodule
