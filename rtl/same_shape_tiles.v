// Equal-Bit-Width (`W8A8`, OCP MX Block-32) PE & Complete 8x8 Tile Comparison (`rtl/same_shape_tiles.v`).
//
// Directly executes both partners' decisive hardware isolation experiment:
//   Compares FOUR 8-bit x 8-bit -> INT32 PEs and FOUR complete 8x8 output-stationary systolic
//   tiles with IDENTICAL dataflow, skew registers, readout mux, AND boundary converters/scalers:
//     1. `mxint8_pe`      / `mxint8_tile_8x8_complete`      : 8b signed INT8  x 8b signed INT8  -> INT32
//     2. `mxfp8_pe`       / `mxfp8_tile_8x8_complete`       : 8b FP8 E4M3     x 8b FP8 E4M3     -> INT32
//     3. `mxlns8_pe`      / `mxlns8_tile_8x8_complete`      : 8b LNS8 (Q3.4)  x 8b LNS8 (Q3.4)  -> INT32
//                                                             (16-entry x 9b exp2 LUT, 0 mults, 8-octave range)
//     4. `mxlns8_q4_3_pe` / `mxlns8_q4_3_tile_8x8_complete` : 8b LNS8 (Q4.3)  x 8b LNS8 (Q4.3)  -> INT32
//                                                             (8-entry x 9b exp2 LUT, 0 mults, 16-octave range = E4M3!)
//
// Boundary Converter & Block-Scale Accounting Included in Every `*_tile_8x8_complete`:
//   - 8x streaming `BF16 -> {MXINT8 | MXFP8 | MXLNS8}` input activation converters (using the block's
//     8-bit shared E8M0 exponent `act_blk_exp`, plus an on-chip streaming 8-way block-max tracker!).
//   - Shared output block-exponent combiner (`out_blk_exp = act_blk_exp + wt_blk_exp - BIAS`).

// ============================================================================
// 1. PEs (All 8-bit activation x 8-bit weight -> 32-bit signed integer accumulator)
// ============================================================================

module mxint8_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire signed [7:0]  act_in,
    input  wire signed [7:0]  wt_in,
    output reg  signed [31:0] acc_out
);
    wire signed [15:0] prod = act_in * wt_in;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)     acc_out <= 32'sd0;
        else if (clear) acc_out <= 32'sd0;
        else if (valid) acc_out <= acc_out + {{16{prod[15]}}, prod};
    end
endmodule

// OCP MXFP8 (E4M3: 1s + 4e + 3m, bias 7) PE accumulating exact block-aligned integer product
module mxfp8_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire [7:0]         act_in,
    input  wire [7:0]         wt_in,
    output reg  signed [31:0] acc_out
);
    wire       sa = act_in[7];
    wire [3:0] ea = act_in[6:3];
    wire [2:0] ma = act_in[2:0];
    wire       sw = wt_in[7];
    wire [3:0] ew = wt_in[6:3];
    wire [2:0] mw = wt_in[2:0];

    wire       a_zero = (ea == 4'd0) && (ma == 3'd0);
    wire       w_zero = (ew == 4'd0) && (mw == 3'd0);
    wire [3:0] siga   = (ea == 4'd0) ? {1'b0, ma} : {1'b1, ma};
    wire [3:0] sigw   = (ew == 4'd0) ? {1'b0, mw} : {1'b1, mw};
    wire [3:0] eff_ea = (ea == 4'd0) ? 4'd1 : ea;
    wire [3:0] eff_ew = (ew == 4'd0) ? 4'd1 : ew;

    // 4x4 unsigned mantissa multiplier + 5-bit exponent adder + 24-bit right barrel shift
    // (peak ea=15, ew=15 -> e_sum=30 -> {m_prod, 16'd0} <= 196*65536 = 1.28e7, matching MXLNS8 ~2^23 headroom!)
    wire [7:0]  m_prod  = siga * sigw; // 0..225
    wire [4:0]  e_sum   = {1'b0, eff_ea} + {1'b0, eff_ew}; // 2..30
    wire [4:0]  r_shift = 5'd30 - e_sum; // 0..28
    wire [23:0] mag24   = (a_zero || w_zero) ? 24'd0 : ({m_prod, 16'd0} >> r_shift);
    wire signed [31:0] term = (sa ^ sw) ? -$signed({8'd0, mag24}) : $signed({8'd0, mag24});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)     acc_out <= 32'sd0;
        else if (clear) acc_out <= 32'sd0;
        else if (valid) acc_out <= acc_out + term;
    end
endmodule

// MXLNS8 (1b sign + 7b unsigned Q3.4 offset below block E8M0 scale; 7'h7F = ZERO) PE:
// Because both operands have 4 fractional log2 bits (Q3.4), their sum ALSO has ONLY 4 fractional
// bits -> a tiny 16-entry x 8-bit (128-bit = 16-byte!) exp2 table suffices with ZERO multipliers!
module mxlns8_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire [7:0]         act_in,
    input  wire [7:0]         wt_in,
    output reg  signed [31:0] acc_out
);
    wire       sa = act_in[7];
    wire [6:0] ua = act_in[6:0];
    wire       sw = wt_in[7];
    wire [6:0] uw = wt_in[6:0];

    wire       is_zero = (ua == 7'h7F) || (uw == 7'h7F);
    wire       p_sign  = sa ^ sw;
    wire [7:0] p_uneg  = {1'b0, ua} + {1'b0, uw}; // Q4.4 unsigned offset below block scale
    wire [3:0] k_shift = p_uneg[7:4];             // 0..15
    wire [3:0] f_idx   = p_uneg[3:0];             // 0..15 (ONLY 16 entries!)

    // 16 x 9-bit combinational LUT: round(256 * 2^(-f / 16)) for f = 0..15
    reg [8:0] sig9;
    always @(*) begin
        case (f_idx)
            4'd0:  sig9 = 9'd256; 4'd1:  sig9 = 9'd245; 4'd2:  sig9 = 9'd235; 4'd3:  sig9 = 9'd225;
            4'd4:  sig9 = 9'd215; 4'd5:  sig9 = 9'd206; 4'd6:  sig9 = 9'd197; 4'd7:  sig9 = 9'd189;
            4'd8:  sig9 = 9'd181; 4'd9:  sig9 = 9'd173; 4'd10: sig9 = 9'd166; 4'd11: sig9 = 9'd159;
            4'd12: sig9 = 9'd152; 4'd13: sig9 = 9'd146; 4'd14: sig9 = 9'd140; 4'd15: sig9 = 9'd134;
        endcase
    end

    wire [23:0] base24 = {sig9, 15'd0};
    wire [23:0] mag24  = is_zero ? 24'd0 : (base24 >> k_shift);
    wire signed [31:0] term = p_sign ? -$signed({8'd0, mag24}) : $signed({8'd0, mag24});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)     acc_out <= 32'sd0;
        else if (clear) acc_out <= 32'sd0;
        else if (valid) acc_out <= acc_out + term;
    end
endmodule

// MXLNS8 Q4.3 (1b sign + 7b unsigned Q4.3 offset below block E8M0 scale; 7'h7F = ZERO) PE:
// Matches FP8 E4M3's 4 range bits + 3 precision bits (16 octaves dynamic range), while needing
// ONLY an 8-entry x 9-bit (72-bit!) exp2 table and ZERO multipliers!
module mxlns8_q4_3_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire [7:0]         act_in,
    input  wire [7:0]         wt_in,
    output reg  signed [31:0] acc_out
);
    wire       sa = act_in[7];
    wire [6:0] ua = act_in[6:0];
    wire       sw = wt_in[7];
    wire [6:0] uw = wt_in[6:0];

    wire       is_zero = (ua == 7'h7F) || (uw == 7'h7F);
    wire       p_sign  = sa ^ sw;
    wire [7:0] p_uneg  = {1'b0, ua} + {1'b0, uw}; // Q5.3 unsigned offset below combined block scale (0..252)
    wire [4:0] k_shift = p_uneg[7:3];             // 0..31 octaves
    wire [2:0] f_idx   = p_uneg[2:0];             // 0..7 (ONLY 8 entries!)

    // 8 x 9-bit combinational LUT: round(256 * 2^(-f / 8)) for f = 0..7
    reg [8:0] sig9;
    always @(*) begin
        case (f_idx)
            3'd0: sig9 = 9'd256; 3'd1: sig9 = 9'd235; 3'd2: sig9 = 9'd215; 3'd3: sig9 = 9'd197;
            3'd4: sig9 = 9'd181; 3'd5: sig9 = 9'd166; 3'd6: sig9 = 9'd152; 3'd7: sig9 = 9'd140;
        endcase
    end

    wire [23:0] base24 = {sig9, 15'd0};
    wire [23:0] mag24  = is_zero ? 24'd0 : (base24 >> k_shift);
    wire signed [31:0] term = p_sign ? -$signed({8'd0, mag24}) : $signed({8'd0, mag24});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)     acc_out <= 32'sd0;
        else if (clear) acc_out <= 32'sd0;
        else if (valid) acc_out <= acc_out + term;
    end
endmodule

// ============================================================================
// 2. Streaming Boundary Converters + Block-Max Tracker (BF16 -> 8-bit MX Format)
// ============================================================================

// Tracks max BF16 biased exponent across an incoming 8-wide BF16 activation vector (for next block E8M0)
module bf16_vec8_block_max (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         blk_clear,
    input  wire         blk_valid,
    input  wire [127:0] bf16_vec8,
    output reg  [7:0]   max_e8m0
);
    wire [7:0] e0 = bf16_vec8[14:7],   e1 = bf16_vec8[30:23],  e2 = bf16_vec8[46:39],  e3 = bf16_vec8[62:55];
    wire [7:0] e4 = bf16_vec8[78:71],  e5 = bf16_vec8[94:87],  e6 = bf16_vec8[110:103],e7 = bf16_vec8[126:119];
    wire [7:0] m01 = (e0 > e1) ? e0 : e1;
    wire [7:0] m23 = (e2 > e3) ? e2 : e3;
    wire [7:0] m45 = (e4 > e5) ? e4 : e5;
    wire [7:0] m67 = (e6 > e7) ? e6 : e7;
    wire [7:0] m03 = (m01 > m23) ? m01 : m23;
    wire [7:0] m47 = (m45 > m67) ? m45 : m67;
    wire [7:0] cur_max = (m03 > m47) ? m03 : m47;

    // E8M0 ceil scale = max_exp + 1 (so all normalized values in block have magnitude <= 1.0)
    wire [7:0] ceil_exp = (cur_max >= 8'd254) ? 8'd254 : (cur_max + 8'd1);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)          max_e8m0 <= 8'd127;
        else if (blk_clear)  max_e8m0 <= 8'd0;
        else if (blk_valid && ceil_exp > max_e8m0) max_e8m0 <= ceil_exp;
    end
endmodule

// Single BF16 -> MXINT8 / MXFP8 / MXLNS8 Q3.4 / MXLNS8 Q4.3 converter given shared block exponent `blk_e8m0`
module bf16_to_mx8_lane #(
    parameter MODE = 0 // 0: MXINT8, 1: MXFP8 E4M3, 2: MXLNS8 Q3.4, 3: MXLNS8 Q4.3
) (
    input  wire [15:0] bf16_in,
    input  wire [7:0]  blk_e8m0,
    output wire [7:0]  mx8_out
);
    wire       s = bf16_in[15];
    wire [7:0] e = bf16_in[14:7];
    wire [6:0] m = bf16_in[6:0];
    wire [7:0] ediff = (blk_e8m0 >= e) ? (blk_e8m0 - e) : 8'd0; // 1..255 (`ediff=1` -> [0.5, 1.0))

    generate
        if (MODE == 0) begin : gen_mxint8
            // Shift {1'b1, m} (128..255) right by (ediff - 1) into 7-bit magnitude (0..127), then apply 2's comp sign
            wire [7:0] sig8 = {1'b1, m};
            wire [7:0] sh   = (ediff == 8'd0) ? 8'd127 : (ediff > 8'd8) ? 8'd0 : (sig8 >> ediff);
            wire [7:0] mag7 = (sh > 8'd127) ? 8'd127 : sh;
            assign mx8_out  = (e == 8'd0) ? 8'd0 : (s ? -mag7 : mag7);
        end else if (MODE == 1) begin : gen_mxfp8
            // Relative exponent in E4M3 (bias 7, max normal exp 15 -> max relative = 2^8; align block max to E4M3 exp 14)
            wire signed [9:0] fp8_e = 10'sd15 - $signed({2'b00, ediff});
            wire [2:0] fp8_m = m[6:4] + (m[3] && (m[4] || (|m[2:0])) && (m[6:4] != 3'b111));
            assign mx8_out = (e == 8'd0 || fp8_e <= 0) ? 8'd0
                           : (fp8_e >= 15) ? {s, 4'd15, 3'b110}
                           : {s, fp8_e[3:0], fp8_m};
        end else if (MODE == 2) begin : gen_mxlns8_q3_4
            // MXLNS8 Q3.4: value = 2^(e - blk_e8m0) * (1 + m/128) => uneg = (ediff << 4) - round(16 * log2(1 + m/128))
            reg [3:0] log_frac4;
            always @(*) begin
                case (m[6:3])
                    4'd0:  log_frac4 = 4'd0;  4'd1:  log_frac4 = 4'd1;  4'd2:  log_frac4 = 4'd3;  4'd3:  log_frac4 = 4'd4;
                    4'd4:  log_frac4 = 4'd5;  4'd5:  log_frac4 = 4'd6;  4'd6:  log_frac4 = 4'd7;  4'd7:  log_frac4 = 4'd8;
                    4'd8:  log_frac4 = 4'd9;  4'd9:  log_frac4 = 4'd10; 4'd10: log_frac4 = 4'd11; 4'd11: log_frac4 = 4'd12;
                    4'd12: log_frac4 = 4'd13; 4'd13: log_frac4 = 4'd14; 4'd14: log_frac4 = 4'd15; 4'd15: log_frac4 = 4'd15;
                endcase
            end
            wire [11:0] ediff_sh4 = {4'd0, ediff} << 4;
            wire [11:0] uneg_full = (ediff_sh4 >= {8'd0, log_frac4}) ? (ediff_sh4 - {8'd0, log_frac4}) : 12'd0;
            assign mx8_out = (e == 8'd0 || uneg_full >= 12'd127) ? 8'h7F : {s, uneg_full[6:0]};
        end else begin : gen_mxlns8_q4_3
            // MXLNS8 Q4.3: value = 2^(e - blk_e8m0) * (1 + m/128) => uneg = (ediff << 3) - round(8 * log2(1 + m/128))
            reg [3:0] log_frac3;
            always @(*) begin
                case (m[6:3])
                    4'd0:  log_frac3 = 4'd0; 4'd1:  log_frac3 = 4'd1; 4'd2:  log_frac3 = 4'd1; 4'd3:  log_frac3 = 4'd2;
                    4'd4:  log_frac3 = 4'd3; 4'd5:  log_frac3 = 4'd3; 4'd6:  log_frac3 = 4'd4; 4'd7:  log_frac3 = 4'd4;
                    4'd8:  log_frac3 = 4'd5; 4'd9:  log_frac3 = 4'd5; 4'd10: log_frac3 = 4'd6; 4'd11: log_frac3 = 4'd6;
                    4'd12: log_frac3 = 4'd6; 4'd13: log_frac3 = 4'd7; 4'd14: log_frac3 = 4'd7; 4'd15: log_frac3 = 4'd8;
                endcase
            end
            wire [10:0] ediff_sh3 = {3'd0, ediff} << 3;
            wire [10:0] uneg_full = (ediff_sh3 >= {7'd0, log_frac3}) ? (ediff_sh3 - {7'd0, log_frac3}) : 11'd0;
            assign mx8_out = (e == 8'd0 || uneg_full >= 11'd127) ? 8'h7F : {s, uneg_full[6:0]};
        end
    endgenerate
endmodule

// ============================================================================
// 3. Complete Same-Shape 8x8 Systolic Tiles (Including Converters, Block-Max & Scale)
// ============================================================================

module same_shape_mx8_tile_8x8 #(
    parameter MODE = 0 // 0: MXINT8, 1: MXFP8 E4M3, 2: MXLNS8 Q3.4, 3: MXLNS8 Q4.3
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         clear,
    input  wire         blk_max_clear,
    input  wire [7:0]   row_valid_in,
    input  wire [127:0] row_bf16_act_in, // Raw BF16 activations from SRAM/bus -> converted on-tile!
    input  wire [7:0]   act_blk_e8m0,    // Current block shared E8M0 scale
    input  wire [7:0]   wt_blk_e8m0,     // Current weight block shared E8M0 scale
    input  wire [63:0]  col_mx8_wt_in,   // 8 x 8-bit quantized weights from SRAM
    input  wire [2:0]   read_row_sel,
    output wire [255:0] read_row_acc,
    output wire [8:0]   out_combined_e8m0,
    output wire [7:0]   tracked_next_e8m0
);
    localparam [7:0] ZERO_CODE = (MODE >= 2) ? 8'h7F : 8'h00;

    // 1. Streaming 8-wide block-max tracker (for next block's E8M0 scale)
    bf16_vec8_block_max u_bmax (
        .clk(clk), .rst_n(rst_n), .blk_clear(blk_max_clear),
        .blk_valid(|row_valid_in), .bf16_vec8(row_bf16_act_in),
        .max_e8m0(tracked_next_e8m0)
    );

    // 2. 8x streaming BF16 -> 8-bit MX input boundary converters
    wire [63:0] row_mx8_conv;
    genvar gi;
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : gen_conv
            bf16_to_mx8_lane #(.MODE(MODE)) u_conv (
                .bf16_in(row_bf16_act_in[gi*16 +: 16]),
                .blk_e8m0(act_blk_e8m0),
                .mx8_out(row_mx8_conv[gi*8 +: 8])
            );
        end
    endgenerate

    // 3. Combined block scale adder (`e_act + e_wt - 127`)
    assign out_combined_e8m0 = {1'b0, act_blk_e8m0} + {1'b0, wt_blk_e8m0} - 9'd127;

    // 4. Identical 8x8 systolic inter-PE pipeline registers & PEs
    reg  [7:0] act_reg [0:7][0:7];
    reg  [7:0] wt_reg  [0:7][0:7];
    reg        val_reg [0:7][0:7];
    wire signed [31:0] pe_acc [0:7][0:7];

    integer r, c;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (r = 0; r < 8; r = r + 1)
                for (c = 0; c < 8; c = c + 1) begin
                    act_reg[r][c] <= ZERO_CODE;
                    wt_reg[r][c]  <= ZERO_CODE;
                    val_reg[r][c] <= 1'b0;
                end
        end else if (clear) begin
            for (r = 0; r < 8; r = r + 1)
                for (c = 0; c < 8; c = c + 1)
                    val_reg[r][c] <= 1'b0;
        end else begin
            for (r = 0; r < 8; r = r + 1) begin
                for (c = 0; c < 8; c = c + 1) begin
                    if (c == 0) begin
                        act_reg[r][0] <= row_mx8_conv[r*8 +: 8];
                        val_reg[r][0] <= row_valid_in[r];
                    end else begin
                        act_reg[r][c] <= act_reg[r][c-1];
                        val_reg[r][c] <= val_reg[r][c-1];
                    end
                    if (r == 0) wt_reg[0][c] <= col_mx8_wt_in[c*8 +: 8];
                    else        wt_reg[r][c] <= wt_reg[r-1][c];
                end
            end
        end
    end

    genvar gr, gc;
    generate
        for (gr = 0; gr < 8; gr = gr + 1) begin : gen_r
            for (gc = 0; gc < 8; gc = gc + 1) begin : gen_c
                if (MODE == 0) begin : pe_int8
                    mxint8_pe u_pe (.clk(clk), .rst_n(rst_n), .clear(clear), .valid(val_reg[gr][gc]),
                                    .act_in($signed(act_reg[gr][gc])), .wt_in($signed(wt_reg[gr][gc])), .acc_out(pe_acc[gr][gc]));
                end else if (MODE == 1) begin : pe_fp8
                    mxfp8_pe  u_pe (.clk(clk), .rst_n(rst_n), .clear(clear), .valid(val_reg[gr][gc]),
                                    .act_in(act_reg[gr][gc]), .wt_in(wt_reg[gr][gc]), .acc_out(pe_acc[gr][gc]));
                end else if (MODE == 2) begin : pe_lns8_q3_4
                    mxlns8_pe u_pe (.clk(clk), .rst_n(rst_n), .clear(clear), .valid(val_reg[gr][gc]),
                                    .act_in(act_reg[gr][gc]), .wt_in(wt_reg[gr][gc]), .acc_out(pe_acc[gr][gc]));
                end else begin : pe_lns8_q4_3
                    mxlns8_q4_3_pe u_pe (.clk(clk), .rst_n(rst_n), .clear(clear), .valid(val_reg[gr][gc]),
                                         .act_in(act_reg[gr][gc]), .wt_in(wt_reg[gr][gc]), .acc_out(pe_acc[gr][gc]));
                end
            end
        end
        for (gc = 0; gc < 8; gc = gc + 1) begin : gen_read
            assign read_row_acc[gc*32 +: 32] = pe_acc[read_row_sel][gc];
        end
    endgenerate
endmodule

module mxint8_tile_8x8_complete (
    input wire clk, rst_n, clear, blk_max_clear, input wire [7:0] row_valid_in,
    input wire [127:0] row_bf16_act_in, input wire [7:0] act_blk_e8m0, wt_blk_e8m0,
    input wire [63:0] col_mx8_wt_in, input wire [2:0] read_row_sel,
    output wire [255:0] read_row_acc, output wire [8:0] out_combined_e8m0, output wire [7:0] tracked_next_e8m0
);
    same_shape_mx8_tile_8x8 #(.MODE(0)) u (.clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in), .act_blk_e8m0(act_blk_e8m0),
        .wt_blk_e8m0(wt_blk_e8m0), .col_mx8_wt_in(col_mx8_wt_in), .read_row_sel(read_row_sel),
        .read_row_acc(read_row_acc), .out_combined_e8m0(out_combined_e8m0), .tracked_next_e8m0(tracked_next_e8m0));
endmodule

module mxfp8_tile_8x8_complete (
    input wire clk, rst_n, clear, blk_max_clear, input wire [7:0] row_valid_in,
    input wire [127:0] row_bf16_act_in, input wire [7:0] act_blk_e8m0, wt_blk_e8m0,
    input wire [63:0] col_mx8_wt_in, input wire [2:0] read_row_sel,
    output wire [255:0] read_row_acc, output wire [8:0] out_combined_e8m0, output wire [7:0] tracked_next_e8m0
);
    same_shape_mx8_tile_8x8 #(.MODE(1)) u (.clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in), .act_blk_e8m0(act_blk_e8m0),
        .wt_blk_e8m0(wt_blk_e8m0), .col_mx8_wt_in(col_mx8_wt_in), .read_row_sel(read_row_sel),
        .read_row_acc(read_row_acc), .out_combined_e8m0(out_combined_e8m0), .tracked_next_e8m0(tracked_next_e8m0));
endmodule

module mxlns8_tile_8x8_complete (
    input wire clk, rst_n, clear, blk_max_clear, input wire [7:0] row_valid_in,
    input wire [127:0] row_bf16_act_in, input wire [7:0] act_blk_e8m0, wt_blk_e8m0,
    input wire [63:0] col_mx8_wt_in, input wire [2:0] read_row_sel,
    output wire [255:0] read_row_acc, output wire [8:0] out_combined_e8m0, output wire [7:0] tracked_next_e8m0
);
    same_shape_mx8_tile_8x8 #(.MODE(2)) u (.clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in), .act_blk_e8m0(act_blk_e8m0),
        .wt_blk_e8m0(wt_blk_e8m0), .col_mx8_wt_in(col_mx8_wt_in), .read_row_sel(read_row_sel),
        .read_row_acc(read_row_acc), .out_combined_e8m0(out_combined_e8m0), .tracked_next_e8m0(tracked_next_e8m0));
endmodule

module mxlns8_q4_3_tile_8x8_complete (
    input wire clk, rst_n, clear, blk_max_clear, input wire [7:0] row_valid_in,
    input wire [127:0] row_bf16_act_in, input wire [7:0] act_blk_e8m0, wt_blk_e8m0,
    input wire [63:0] col_mx8_wt_in, input wire [2:0] read_row_sel,
    output wire [255:0] read_row_acc, output wire [8:0] out_combined_e8m0, output wire [7:0] tracked_next_e8m0
);
    same_shape_mx8_tile_8x8 #(.MODE(3)) u (.clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in), .act_blk_e8m0(act_blk_e8m0),
        .wt_blk_e8m0(wt_blk_e8m0), .col_mx8_wt_in(col_mx8_wt_in), .read_row_sel(read_row_sel),
        .read_row_acc(read_row_acc), .out_combined_e8m0(out_combined_e8m0), .tracked_next_e8m0(tracked_next_e8m0));
endmodule
