// Building blocks of the complex eml lane. Each has a fixed latency from eml_lane_schedule.vh.
`include "eml_lane_wide.vh"

// Carries side signals alongside the arithmetic. No reset, so synthesis maps long chains to
// shift-register LUTs (SRL16E/SRLC32E) instead of flip-flops.
module delay_line #(
    parameter WIDTH = 1,
    parameter DEPTH = 1
) (
    input  wire             clock,
    input  wire [WIDTH-1:0] in,
    output wire [WIDTH-1:0] out
);
    generate
        if (DEPTH == 0) begin : wire_through
            assign out = in;
        end else if (DEPTH == 1) begin : one_stage
            reg [WIDTH-1:0] stage;
            always @(posedge clock) stage <= in;
            assign out = stage;
        end else begin : chain_of_stages
            reg [WIDTH*DEPTH-1:0] chain;
            always @(posedge clock) chain <= {chain[WIDTH*(DEPTH-1)-1:0], in};
            assign out = chain[WIDTH*DEPTH-1 -: WIDTH];
        end
    endgenerate
endmodule


// a * b over MULTIPLY_LATENCY cycles, tiled explicitly onto DSP48E1 slices so the slice count
// does not depend on the synthesis tool. a is cut into 24-bit and b into 17-bit unsigned chunks
// (the top chunk of a signed operand keeps the sign, 25 or 18 bits), so each pair of chunks is
// one 25 x 18 signed DSP product. A chunk of at most LUT_CHUNK_BITS unsigned bits is cheaper as
// a LUT shift-and-add than a whole slice. The operands swap when that needs fewer slices.
// Stages: operands, partial products (DSP M register), their sum, output (P register).
module pipelined_multiplier #(
    parameter A_BITS = 24,
    parameter B_BITS = 17,
    parameter SIGNED = 0
) (
    input  wire                     clock,
    input  wire [A_BITS-1:0]        a,
    input  wire [B_BITS-1:0]        b,
    output wire [A_BITS+B_BITS-1:0] product
);
    localparam A_CHUNK_BITS = 24;
    localparam B_CHUNK_BITS = 17;
    localparam LUT_CHUNK_BITS = 6;

    function integer chunk_count(input integer bits, input integer chunk_bits);
        chunk_count = SIGNED ? (bits - 1 + chunk_bits - 1) / chunk_bits : (bits + chunk_bits - 1) / chunk_bits;
    endfunction
    function integer top_chunk_bits(input integer bits, input integer chunk_bits);
        top_chunk_bits = bits - chunk_bits * (chunk_count(bits, chunk_bits) - 1);
    endfunction
    // Slices for a on the 25-bit port and b on the 18-bit port, not counting LUT chunks.
    function integer slice_count(input integer a_bits, input integer b_bits);
        integer a_slices, b_slices;
        begin
            a_slices = chunk_count(a_bits, A_CHUNK_BITS)
                       - (!SIGNED && top_chunk_bits(a_bits, A_CHUNK_BITS) <= LUT_CHUNK_BITS);
            b_slices = chunk_count(b_bits, B_CHUNK_BITS)
                       - (!SIGNED && top_chunk_bits(b_bits, B_CHUNK_BITS) <= LUT_CHUNK_BITS);
            slice_count = a_slices * b_slices;
        end
    endfunction
    localparam SWAP = slice_count(B_BITS, A_BITS) < slice_count(A_BITS, B_BITS);

    generate
        if (SWAP) begin : swapped
            tiled_multiplier #(.A_BITS(B_BITS), .B_BITS(A_BITS), .SIGNED(SIGNED), .A_CHUNK_BITS(A_CHUNK_BITS),
                               .B_CHUNK_BITS(B_CHUNK_BITS), .LUT_CHUNK_BITS(LUT_CHUNK_BITS)) core (clock, b, a, product);
        end else begin : direct
            tiled_multiplier #(.A_BITS(A_BITS), .B_BITS(B_BITS), .SIGNED(SIGNED), .A_CHUNK_BITS(A_CHUNK_BITS),
                               .B_CHUNK_BITS(B_CHUNK_BITS), .LUT_CHUNK_BITS(LUT_CHUNK_BITS)) core (clock, a, b, product);
        end
    endgenerate
endmodule


module tiled_multiplier #(
    parameter A_BITS = 24,
    parameter B_BITS = 17,
    parameter SIGNED = 0,
    parameter A_CHUNK_BITS = 24,
    parameter B_CHUNK_BITS = 17,
    parameter LUT_CHUNK_BITS = 6
) (
    input  wire                     clock,
    input  wire [A_BITS-1:0]        a,
    input  wire [B_BITS-1:0]        b,
    output reg  [A_BITS+B_BITS-1:0] product
);
    `include "eml_lane_schedule.vh"
    localparam PRODUCT_BITS = A_BITS + B_BITS;
    localparam A_CHUNKS = SIGNED ? (A_BITS - 1 + A_CHUNK_BITS - 1) / A_CHUNK_BITS : (A_BITS + A_CHUNK_BITS - 1) / A_CHUNK_BITS;
    localparam B_CHUNKS = SIGNED ? (B_BITS - 1 + B_CHUNK_BITS - 1) / B_CHUNK_BITS : (B_BITS + B_CHUNK_BITS - 1) / B_CHUNK_BITS;
    localparam PARTIAL_BITS = A_CHUNK_BITS + B_CHUNK_BITS + 3;  // two operand sign bits and the signed tops

    reg [A_BITS-1:0] a_stage;
    reg [B_BITS-1:0] b_stage;
    reg [A_CHUNKS*B_CHUNKS*PARTIAL_BITS-1:0] partials;
    always @(posedge clock) begin
        a_stage <= a;
        b_stage <= b;
    end

    genvar a_chunk, b_chunk;
    generate
        for (a_chunk = 0; a_chunk < A_CHUNKS; a_chunk = a_chunk + 1) begin : rows
            localparam A_LOW = a_chunk * A_CHUNK_BITS;
            localparam A_TOP = a_chunk == A_CHUNKS - 1;
            localparam A_WIDTH = A_TOP ? A_BITS - A_LOW : A_CHUNK_BITS;
            localparam A_SIGNED = SIGNED && A_TOP;
            // Exactly the port width: a signed top chunk as is, an unsigned chunk with a zero sign.
            localparam A_OPERAND_BITS = A_SIGNED ? A_WIDTH : A_WIDTH + 1;
            wire signed [A_OPERAND_BITS-1:0] a_operand = A_SIGNED ? a_stage[A_LOW +: A_WIDTH]
                                                                  : {1'b0, a_stage[A_LOW +: A_WIDTH]};
            for (b_chunk = 0; b_chunk < B_CHUNKS; b_chunk = b_chunk + 1) begin : columns
                localparam B_LOW = b_chunk * B_CHUNK_BITS;
                localparam B_TOP = b_chunk == B_CHUNKS - 1;
                localparam B_WIDTH = B_TOP ? B_BITS - B_LOW : B_CHUNK_BITS;
                localparam B_SIGNED = SIGNED && B_TOP;
                localparam B_OPERAND_BITS = B_SIGNED ? B_WIDTH : B_WIDTH + 1;
                localparam INDEX = a_chunk * B_CHUNKS + b_chunk;
                wire signed [B_OPERAND_BITS-1:0] b_operand = B_SIGNED ? b_stage[B_LOW +: B_WIDTH]
                                                                      : {1'b0, b_stage[B_LOW +: B_WIDTH]};
                wire signed [PARTIAL_BITS-1:0] partial;
                if (!A_SIGNED && A_WIDTH <= LUT_CHUNK_BITS) begin : lut_rows_of_a
                    lut_multiplier #(.SHORT_BITS(A_WIDTH), .LONG_BITS(B_OPERAND_BITS), .PRODUCT_BITS(PARTIAL_BITS)) rows (
                        a_operand[A_WIDTH-1:0], b_operand, partial);
                end else if (!B_SIGNED && B_WIDTH <= LUT_CHUNK_BITS) begin : lut_rows_of_b
                    lut_multiplier #(.SHORT_BITS(B_WIDTH), .LONG_BITS(A_OPERAND_BITS), .PRODUCT_BITS(PARTIAL_BITS)) rows (
                        b_operand[B_WIDTH-1:0], a_operand, partial);
                end else begin : one_slice
                    assign partial = a_operand * b_operand;
                end
                always @(posedge clock) partials[INDEX*PARTIAL_BITS +: PARTIAL_BITS] <= partial;
            end
        end
    endgenerate

    reg signed [PRODUCT_BITS:0] total, aligned_partial;
    reg [PRODUCT_BITS-1:0] sum;
    integer row, column;
    always @* begin
        total = 0;
        for (row = 0; row < A_CHUNKS; row = row + 1)
            for (column = 0; column < B_CHUNKS; column = column + 1) begin
                aligned_partial = $signed(partials[(row * B_CHUNKS + column) * PARTIAL_BITS +: PARTIAL_BITS]);
                total = total + (aligned_partial <<< (row * A_CHUNK_BITS + column * B_CHUNK_BITS));
            end
    end
    always @(posedge clock) begin
        sum <= total[PRODUCT_BITS-1:0];
        product <= sum;
    end
endmodule


// short_operand * long_operand as shifted copies of long_operand, for a chunk too narrow to deserve a DSP slice.
module lut_multiplier #(
    parameter SHORT_BITS = 6,
    parameter LONG_BITS = 18,  // signed
    parameter PRODUCT_BITS = 44
) (
    input  wire [SHORT_BITS-1:0]          short_operand,
    input  wire signed [LONG_BITS-1:0]   long_operand,
    output reg  signed [PRODUCT_BITS-1:0] product
);
    reg signed [PRODUCT_BITS-1:0] extended;
    integer row;
    always @* begin
        extended = long_operand;
        product = 0;
        for (row = 0; row < SHORT_BITS; row = row + 1)
            if (short_operand[row]) product = product + (extended <<< row);
    end
endmodule


// The significand half of the model's wide_from_fixed: moves the leading one of `magnitude` to
// the top and keeps WIDE_SIGNIFICAND_BITS, truncating. The caller forms the exponent from
// `leading_one`. A zero magnitude gives a zero significand.
module normalizer #(
    parameter INPUT_BITS = 64,
    parameter POSITION_BITS = 7  // holds INPUT_BITS - 1
) (
    input  wire                              clock,
    input  wire [INPUT_BITS-1:0]             magnitude,
    output reg  [`WIDE_SIGNIFICAND_BITS-1:0] significand,
    output reg  [POSITION_BITS-1:0]          leading_one
);
    localparam ALIGNED_BITS = INPUT_BITS + `WIDE_SIGNIFICAND_BITS;
    reg [INPUT_BITS-1:0] held;
    reg [POSITION_BITS-1:0] found;
    reg [POSITION_BITS-1:0] search;
    integer bit_index;
    always @* begin
        search = {POSITION_BITS{1'b0}};
        for (bit_index = 0; bit_index < INPUT_BITS; bit_index = bit_index + 1)
            if (magnitude[bit_index]) search = bit_index[POSITION_BITS-1:0];
    end
    // Zero bits below the input cover inputs narrower than the significand.
    wire [ALIGNED_BITS-1:0] aligned = {held, {`WIDE_SIGNIFICAND_BITS{1'b0}}} << (INPUT_BITS - 1 - found);
    always @(posedge clock) begin
        held <= magnitude;
        found <= search;
        significand <= aligned[ALIGNED_BITS-1 -: `WIDE_SIGNIFICAND_BITS];
        leading_one <= found;
    end
endmodule


// Fields of an e11m23 part word, as the model's Part.
module part_decoder (
    input  wire [`PART_BITS-1:0] word,
    output wire                  sign,
    output wire [10:0]           exponent,
    output wire [22:0]           mantissa,
    output wire                  is_zero,      // subnormals flush to zero
    output wire                  is_special,
    output wire                  is_nan,
    output wire                  is_infinite,
    output wire signed [11:0]    unbiased,
    output wire [23:0]           significand
);
    `include "eml_lane_parameters.vh"
    assign sign = word[`PART_BITS-1];
    assign exponent = word[`PART_BITS-2 -: EXPONENT_BITS];
    assign mantissa = word[MANTISSA_BITS-1:0];
    assign is_zero = exponent == 0;
    assign is_special = &exponent;
    assign is_nan = is_special && mantissa != 0;
    assign is_infinite = is_special && mantissa == 0;
    assign unbiased = $signed({1'b0, exponent}) - EXPONENT_BIAS;
    assign significand = {1'b1, mantissa};
endmodule


// f(position) from a quadratic-interpolated table, as QuadraticTable.evaluate. LOOKUPS
// positions share one ROM through the block RAM's two read ports. Each position is
// {at_end, position}; at_end selects the value at the end of the domain.
module quadratic_table #(
    parameter INDEX_BITS = 9,
    parameter POSITION_BITS = 36,
    parameter DROPPED_BITS = 3,
    parameter FRACTION_BITS = 24,
    parameter C0_BITS = 35,
    parameter C1_BITS = 26,
    parameter C2_BITS = 17,
    parameter HAS_ENDPOINT = 0,
    parameter [35:0] ENDPOINT_VALUE = 36'd0,
    parameter ROM_FILE = "",
    parameter LOOKUPS = 1
) (
    input  wire                               clock,
    input  wire [LOOKUPS*(POSITION_BITS+1)-1:0] positions,
    output wire [LOOKUPS*36-1:0]              values
);
    `include "eml_lane_schedule.vh"
    localparam VALUE_BITS = 36;
    localparam WORD_BITS = C0_BITS + C1_BITS + C2_BITS;
    localparam REMAINDER_BITS = POSITION_BITS - INDEX_BITS;
    localparam SLOPE_BITS = (C1_BITS > C2_BITS ? C1_BITS : C2_BITS) + 1;
    localparam CURVATURE_BITS = C2_BITS + FRACTION_BITS + 1;
    localparam CORRECTION_BITS = SLOPE_BITS + FRACTION_BITS + 1;
    localparam signed [CORRECTION_BITS-1:0] ROUNDING = 1 << (FRACTION_BITS - 1);

    (* rom_style = "block" *) reg [WORD_BITS-1:0] rom [0:(1 << INDEX_BITS) - 1];
    initial $readmemh(ROM_FILE, rom);

    genvar lookup;
    generate
        for (lookup = 0; lookup < LOOKUPS; lookup = lookup + 1) begin : lookups
            wire [POSITION_BITS:0] position = positions[lookup*(POSITION_BITS+1) +: POSITION_BITS+1];
            wire at_end = HAS_ENDPOINT != 0 && position[POSITION_BITS];
            wire [INDEX_BITS-1:0] index = position[POSITION_BITS-1 -: INDEX_BITS];
            wire [FRACTION_BITS-1:0] fraction = position[REMAINDER_BITS-1 : DROPPED_BITS];

            // ROM_LATENCY: read, then the block RAM's output register.
            reg [WORD_BITS-1:0] word_read, word;
            always @(posedge clock) begin
                word_read <= rom[index];
                word <= word_read;
            end
            wire [FRACTION_BITS:0] fraction_at_word;
            delay_line #(.WIDTH(FRACTION_BITS + 1), .DEPTH(ROM_LATENCY)) to_word (
                clock, {at_end, fraction}, fraction_at_word);

            wire [C0_BITS-1:0] start = word[C0_BITS-1:0];
            wire [C1_BITS-1:0] linear = word[C0_BITS +: C1_BITS];
            wire [C2_BITS-1:0] square = word[C0_BITS + C1_BITS +: C2_BITS];

            // slope = c1 + (c2 f >> FRACTION_BITS)
            wire signed [CURVATURE_BITS-1:0] curvature;
            pipelined_multiplier #(.A_BITS(FRACTION_BITS + 1), .B_BITS(C2_BITS), .SIGNED(1)) curvature_product (
                clock, {1'b0, fraction_at_word[FRACTION_BITS-1:0]}, square, curvature);
            wire [C0_BITS+C1_BITS+FRACTION_BITS:0] held_for_slope;
            delay_line #(.WIDTH(C0_BITS + C1_BITS + FRACTION_BITS + 1), .DEPTH(MULTIPLY_LATENCY)) to_slope (
                clock, {start, linear, fraction_at_word}, held_for_slope);
            wire signed [C1_BITS-1:0] linear_at_slope = held_for_slope[FRACTION_BITS+1 +: C1_BITS];
            reg signed [SLOPE_BITS-1:0] slope;
            always @(posedge clock) slope <= linear_at_slope + (curvature >>> FRACTION_BITS);

            // value = c0 + round(slope f >> FRACTION_BITS)
            wire [FRACTION_BITS:0] fraction_at_slope = held_for_slope[FRACTION_BITS:0];
            wire [C0_BITS:0] held_for_value_input = {held_for_slope[FRACTION_BITS+1+C1_BITS +: C0_BITS],
                                                     fraction_at_slope[FRACTION_BITS]};
            reg [FRACTION_BITS-1:0] fraction_for_correction;
            reg [C0_BITS:0] held_beside_slope;
            always @(posedge clock) begin
                fraction_for_correction <= fraction_at_slope[FRACTION_BITS-1:0];
                held_beside_slope <= held_for_value_input;
            end
            wire signed [CORRECTION_BITS-1:0] correction;
            pipelined_multiplier #(.A_BITS(FRACTION_BITS + 1), .B_BITS(SLOPE_BITS), .SIGNED(1)) slope_product (
                clock, {1'b0, fraction_for_correction}, slope, correction);
            wire [C0_BITS:0] held_for_value;
            delay_line #(.WIDTH(C0_BITS + 1), .DEPTH(MULTIPLY_LATENCY)) to_value (
                clock, held_beside_slope, held_for_value);
            wire [C0_BITS-1:0] start_at_value = held_for_value[C0_BITS:1];
            wire at_end_at_value = held_for_value[0];
            wire signed [VALUE_BITS:0] interpolated =
                $signed({1'b0, start_at_value}) + ((correction + ROUNDING) >>> FRACTION_BITS);
            reg [VALUE_BITS-1:0] value;
            always @(posedge clock) value <= at_end_at_value ? ENDPOINT_VALUE : interpolated[VALUE_BITS-1:0];
            assign values[lookup*VALUE_BITS +: VALUE_BITS] = value;
        end
    endgenerate
endmodule


// The model's wide_multiply: the 30 x 30 significand product truncated to 30 bits, with NaN
// first, then zero (so infinity times zero is zero), then infinity.
module wide_multiplier (
    input  wire                  clock,
    input  wire [`WIDE_BITS-1:0] first,
    input  wire [`WIDE_BITS-1:0] second,
    output reg  [`WIDE_BITS-1:0] product
);
    `include "eml_lane_schedule.vh"
    localparam SIGNIFICAND = `WIDE_SIGNIFICAND_BITS;
    wire [2*SIGNIFICAND-1:0] significands;
    pipelined_multiplier #(.A_BITS(SIGNIFICAND), .B_BITS(SIGNIFICAND)) significand_product (
        clock, `WIDE_SIGNIFICAND(first), `WIDE_SIGNIFICAND(second), significands);

    wire any_nan = `WIDE_NAN(first) || `WIDE_NAN(second);
    wire any_zero = `WIDE_IS_ZERO(first) || `WIDE_IS_ZERO(second);
    wire any_infinite = `WIDE_INFINITE(first) || `WIDE_INFINITE(second);
    wire sign = `WIDE_SIGN(first) ^ `WIDE_SIGN(second);
    wire [`WIDE_EXPONENT_BITS-1:0] exponent_sum = `WIDE_EXPONENT(first) + `WIDE_EXPONENT(second);
    wire [`WIDE_EXPONENT_BITS+3:0] held;
    delay_line #(.WIDTH(`WIDE_EXPONENT_BITS + 4), .DEPTH(MULTIPLY_LATENCY)) to_product (
        clock, {any_nan, any_zero, any_infinite, sign, exponent_sum}, held);
    wire [`WIDE_EXPONENT_BITS-1:0] exponent = held[`WIDE_EXPONENT_BITS-1:0];
    wire product_sign = held[`WIDE_EXPONENT_BITS];
    wire carried = significands[2*SIGNIFICAND-1];

    always @(posedge clock) begin
        if (held[`WIDE_EXPONENT_BITS+3])
            product <= `WIDE_NAN_VALUE;
        else if (held[`WIDE_EXPONENT_BITS+2])
            product <= `WIDE_FINITE(product_sign, {`WIDE_EXPONENT_BITS{1'b0}}, {SIGNIFICAND{1'b0}});
        else if (held[`WIDE_EXPONENT_BITS+1])
            product <= `WIDE_INFINITY(product_sign);
        else if (carried)
            product <= `WIDE_FINITE(product_sign, exponent + 1'b1, significands[2*SIGNIFICAND-1 -: SIGNIFICAND]);
        else
            product <= `WIDE_FINITE(product_sign, exponent, significands[2*SIGNIFICAND-2 -: SIGNIFICAND]);
    end
endmodule


// Converts a wide float to fixed point with FRACTION_BITS, truncating toward zero, as the
// model's fixed_from_wide (magnitude only; the caller applies the sign). Combinational.
module wide_to_fixed #(
    parameter FRACTION_BITS = 48,
    parameter OUTPUT_BITS = 50
) (
    input  wire [`WIDE_BITS-1:0]  value,
    output wire [OUTPUT_BITS-1:0] magnitude
);
    localparam SIGNIFICAND = `WIDE_SIGNIFICAND_BITS;
    wire signed [`WIDE_EXPONENT_BITS+1:0] shift =
        $signed(`WIDE_EXPONENT(value)) - (SIGNIFICAND - 1) + FRACTION_BITS;
    wire [`WIDE_EXPONENT_BITS+1:0] right_shift = -shift;
    wire [OUTPUT_BITS-1:0] significand = {{(OUTPUT_BITS - SIGNIFICAND){1'b0}}, `WIDE_SIGNIFICAND(value)};
    assign magnitude = shift >= 0 ? significand << shift
                     : right_shift >= SIGNIFICAND ? {OUTPUT_BITS{1'b0}}
                     : significand >> right_shift;
endmodule


// The model's round_sum: first + second rounded to nearest even as a part word.
module round_sum (
    input  wire                  clock,
    input  wire [`WIDE_BITS-1:0] first,
    input  wire [`WIDE_BITS-1:0] second,
    output reg  [`PART_BITS-1:0] sum
);
    `include "eml_lane_parameters.vh"
    localparam SIGNIFICAND = `WIDE_SIGNIFICAND_BITS;
    localparam EXTENDED_BITS = SIGNIFICAND + GUARD_BITS;
    localparam ROUNDED_AWAY_BITS = EXTENDED_BITS - SIGNIFICAND_BITS;
    localparam MAX_DISTANCE = EXTENDED_BITS + 1;
    localparam EXPONENT = `WIDE_EXPONENT_BITS;
    localparam [`PART_BITS-1:0] CANONICAL_NAN = {1'b0, {EXPONENT_BITS{1'b1}}, 1'b1, {(MANTISSA_BITS - 1){1'b0}}};
    localparam [10:0] EXPONENT_ALL_ONES = {EXPONENT_BITS{1'b1}};

    // Stage 0: specials, order by magnitude, align the smaller.
    wire any_nan = `WIDE_NAN(first) || `WIDE_NAN(second);
    wire both_infinite = `WIDE_INFINITE(first) && `WIDE_INFINITE(second);
    wire infinite_sign = `WIDE_INFINITE(first) ? `WIDE_SIGN(first) : `WIDE_SIGN(second);
    wire special = any_nan || `WIDE_INFINITE(first) || `WIDE_INFINITE(second);
    wire [`PART_BITS-1:0] special_word =
        any_nan || (both_infinite && `WIDE_SIGN(first) != `WIDE_SIGN(second)) ? CANONICAL_NAN
        : {infinite_sign, EXPONENT_ALL_ONES, {MANTISSA_BITS{1'b0}}};

    wire first_zero = `WIDE_SIGNIFICAND(first) == 0;
    wire second_zero = `WIDE_SIGNIFICAND(second) == 0;
    wire signed [EXPONENT-1:0] first_exponent = `WIDE_EXPONENT(first);
    wire signed [EXPONENT-1:0] second_exponent = `WIDE_EXPONENT(second);
    wire first_is_larger = second_zero ? 1'b1 : first_zero ? 1'b0
                         : first_exponent > second_exponent
                           || (first_exponent == second_exponent
                               && `WIDE_SIGNIFICAND(first) >= `WIDE_SIGNIFICAND(second));
    wire [`WIDE_BITS-1:0] larger = first_is_larger ? first : second;
    wire [`WIDE_BITS-1:0] smaller = first_is_larger ? second : first;
    wire signed [EXPONENT:0] exponent_gap = $signed(`WIDE_EXPONENT(larger)) - $signed(`WIDE_EXPONENT(smaller));
    wire [5:0] distance = (`WIDE_SIGNIFICAND(smaller) == 0 || exponent_gap > MAX_DISTANCE) ? MAX_DISTANCE
                                                                                        : exponent_gap[5:0];
    wire [EXTENDED_BITS-1:0] smaller_extended = {`WIDE_SIGNIFICAND(smaller), {GUARD_BITS{1'b0}}};
    wire [EXTENDED_BITS-1:0] lost_mask = ({{(EXTENDED_BITS - 1){1'b0}}, 1'b1} << distance) - 1'b1;
    wire [EXTENDED_BITS-1:0] aligned = (smaller_extended >> distance)
                                       | {{(EXTENDED_BITS - 1){1'b0}}, |(smaller_extended & lost_mask)};

    reg special_1, subtract_1, sign_1;
    reg [`PART_BITS-1:0] special_word_1;
    reg signed [EXPONENT:0] exponent_1;
    reg [EXTENDED_BITS-1:0] larger_1, aligned_1;
    always @(posedge clock) begin
        special_1 <= special;
        special_word_1 <= special_word;
        subtract_1 <= `WIDE_SIGN(larger) != `WIDE_SIGN(smaller);
        sign_1 <= `WIDE_SIGN(larger);
        exponent_1 <= $signed(`WIDE_EXPONENT(larger));
        larger_1 <= {`WIDE_SIGNIFICAND(larger), {GUARD_BITS{1'b0}}};
        aligned_1 <= aligned;
    end

    // Stage 1: add or subtract.
    reg special_2, sign_2;
    reg [`PART_BITS-1:0] special_word_2;
    reg signed [EXPONENT:0] exponent_2;
    reg [EXTENDED_BITS:0] total_2;
    always @(posedge clock) begin
        special_2 <= special_1;
        special_word_2 <= special_word_1;
        sign_2 <= sign_1;
        exponent_2 <= exponent_1;
        total_2 <= subtract_1 ? {1'b0, larger_1} - {1'b0, aligned_1} : {1'b0, larger_1} + {1'b0, aligned_1};
    end

    // Stage 2: normalise so the leading one sits at bit EXTENDED_BITS - 1.
    reg [5:0] leading_zeros;
    integer bit_index;
    always @* begin
        leading_zeros = 6'd0;
        for (bit_index = 0; bit_index < EXTENDED_BITS; bit_index = bit_index + 1)
            if (total_2[bit_index]) leading_zeros = EXTENDED_BITS - 1 - bit_index;
    end
    reg special_3, sign_3, zero_3;
    reg [`PART_BITS-1:0] special_word_3;
    reg signed [EXPONENT:0] exponent_3;
    reg [EXTENDED_BITS-1:0] normalized_3;
    always @(posedge clock) begin
        special_3 <= special_2;
        special_word_3 <= special_word_2;
        sign_3 <= sign_2;
        zero_3 <= total_2 == 0;
        if (total_2[EXTENDED_BITS]) begin
            normalized_3 <= total_2[EXTENDED_BITS:1] | {{(EXTENDED_BITS - 1){1'b0}}, total_2[0]};
            exponent_3 <= exponent_2 + 1'b1;
        end else begin
            normalized_3 <= total_2[EXTENDED_BITS-1:0] << leading_zeros;
            exponent_3 <= exponent_2 - $signed({1'b0, leading_zeros});
        end
    end

    // Stage 3: round to nearest even and pack, saturating to infinity or flushing to zero.
    wire [SIGNIFICAND_BITS-1:0] kept = normalized_3[EXTENDED_BITS-1 -: SIGNIFICAND_BITS];
    wire round_bit = normalized_3[ROUNDED_AWAY_BITS-1];
    wire sticky = |normalized_3[ROUNDED_AWAY_BITS-2:0];
    wire round_up = round_bit && (sticky || kept[0]);
    wire [SIGNIFICAND_BITS:0] rounded = {1'b0, kept} + round_up;
    wire carried = rounded[SIGNIFICAND_BITS];
    wire [MANTISSA_BITS-1:0] mantissa = carried ? rounded[SIGNIFICAND_BITS-1 -: MANTISSA_BITS]
                                                : rounded[MANTISSA_BITS-1:0];
    wire signed [EXPONENT+1:0] biased = exponent_3 + $signed({1'b0, carried}) + EXPONENT_BIAS;
    always @(posedge clock) begin
        if (special_3)
            sum <= special_word_3;
        else if (zero_3)
            sum <= {`PART_BITS{1'b0}};  // exact cancellation gives +0
        else if (biased >= $signed({1'b0, EXPONENT_ALL_ONES}))
            sum <= {sign_3, EXPONENT_ALL_ONES, {MANTISSA_BITS{1'b0}}};
        else if (biased <= 0)
            sum <= {sign_3, {(`PART_BITS - 1){1'b0}}};
        else
            sum <= {sign_3, biased[EXPONENT_BITS-1:0], mantissa};
    end
endmodule
