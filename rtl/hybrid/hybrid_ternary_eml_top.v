// Hybrid Hardwired-Ternary + EML GF180MCU ASIC Top Module.
//
// Combines the two silicon-proven blocks in this workspace:
//   1. Hardwired ternary-weight MNIST classifier (`hardwired_layers.v`):
//      13,184 ternary weights in fixed combinational logic (no weight RAM, no multipliers).
//   2. Pipelined bfloat16 EML co-processor (`eml_unit.v` + `eml_tables.v`):
//      Computes `exp((score[c] - max_score) / 4)` in bfloat16 for all 10 classes directly
//      after classification, streaming 1 class per clock through the 4-stage EML pipeline.
//
// Also exposes a direct `eml_direct_start` mode when idle so a host can invoke arbitrary
// `eml(a, b) = exp(a) - ln(b)` operations on the same on-chip EML unit.
module hybrid_ternary_eml_top (
    input  wire        clk,
    input  wire        rst_n,

    // Streaming ternary classifier input (196 pixel bits, pixel 0 first)
    input  wire        pixel_valid,
    input  wire        pixel_in,

    // Optional direct EML co-processor port (active when classifier softmax is idle)
    input  wire        eml_direct_start,
    input  wire [15:0] eml_direct_x,
    input  wire [15:0] eml_direct_y,

    // Classifier result (pulses 4 cycles after pixel 195)
    output reg  [3:0]  digit,
    output reg         digit_valid,
    output reg  [5:0]  winning_score,

    // Pipelined bfloat16 EML softmax-numerator stream (10 classes: exp((score[c] - max_score)/4))
    output wire        eml_out_valid,
    output wire [3:0]  eml_out_class,
    output wire [15:0] eml_out_word,
    output wire        eml_out_is_direct,
    output wire        softmax_busy
);
`include "hardwired_model_params.vh"
`include "eml_constants.vh"

    localparam PIXEL_INDEX_BITS = $clog2(PIXEL_COUNT);
    localparam [PIXEL_INDEX_BITS-1:0] LAST_PIXEL_INDEX = PIXEL_COUNT - 1;
    localparam SUMS_WIDTH = HIDDEN_COUNT * SUM_BITS;
    localparam SCORES_WIDTH = CLASS_COUNT * SCORE_BITS;
    localparam [15:0] BF16_ONE = ONE[15:0];

    // ------------------------------------------------------------------ 1. Hardwired ternary core
    reg  [PIXEL_INDEX_BITS-1:0] pixel_index;
    reg  [SUMS_WIDTH-1:0]       sums;
    reg  [HIDDEN_COUNT-1:0]     count_up_registered;
    reg  [HIDDEN_COUNT-1:0]     count_down_registered;
    reg                         last_pixel_registered;
    reg  [HIDDEN_COUNT-1:0]     hidden_registered;
    reg                         hidden_ready;
    reg  [SCORES_WIDTH-1:0]     scores_registered;
    reg                         scores_ready;

    wire [HIDDEN_COUNT-1:0]     excite;
    wire [HIDDEN_COUNT-1:0]     inhibit;
    wire [SUMS_WIDTH-1:0]       next_sums;
    wire [HIDDEN_COUNT-1:0]     fired;
    wire [SCORES_WIDTH-1:0]     scores;
    wire [DIGIT_BITS-1:0]       winning_digit_wire;
    wire is_last_pixel  = (pixel_index == LAST_PIXEL_INDEX);
    wire frame_complete = pixel_valid && is_last_pixel;
    wire pixel_counts   = pixel_valid && pixel_in;

    hardwired_weight_table      weight_table (.pixel_index(pixel_index), .excite(excite), .inhibit(inhibit));
    hardwired_hidden_thresholds thresholds   (.sums(next_sums), .fired(fired));
    hardwired_output_layer      output_layer (.hidden(hidden_registered), .scores(scores));
    hardwired_argmax            argmax       (.scores(scores_registered), .digit(winning_digit_wire));

    genvar neuron;
    generate
        for (neuron = 0; neuron < HIDDEN_COUNT; neuron = neuron + 1) begin : accumulate
            assign next_sums[neuron*SUM_BITS +: SUM_BITS] =
                sums[neuron*SUM_BITS +: SUM_BITS] + count_up_registered[neuron] - count_down_registered[neuron];
        end
    endgenerate

    // Extract winning class's 6-bit score from scores_registered
    wire [SCORE_BITS-1:0] max_score_wire = scores_registered[winning_digit_wire * SCORE_BITS +: SCORE_BITS];

    // ------------------------------------------------------------------ 2. Softmax EML sequencer
    reg                     sm_active;
    reg [3:0]               sm_class;
    reg [SCORES_WIDTH-1:0]  sm_scores;
    reg [SCORE_BITS-1:0]    sm_max_score;

    assign softmax_busy = sm_active;

    wire [SCORE_BITS-1:0] cur_class_score = sm_scores[sm_class * SCORE_BITS +: SCORE_BITS];
    wire [SCORE_BITS-1:0] score_delta     = sm_max_score - cur_class_score;

    // Exact conversion of unsigned 6-bit delta (0..63) to bfloat16(-delta / 4.0).
    // 6-bit integers fit with zero rounding loss into bfloat16's 8-bit significand.
    reg [15:0] neg_quarter_delta_bf16;
    always @(*) begin
        if (score_delta == 6'd0) begin
            neg_quarter_delta_bf16 = 16'h0000;
        end else if (score_delta[5]) begin
            // msb=5 -> value = -(1.xxxxx) * 2^(5-2) = -... * 2^3 -> exp = 130
            neg_quarter_delta_bf16 = {1'b1, 8'd130, score_delta[4:0], 2'b00};
        end else if (score_delta[4]) begin
            neg_quarter_delta_bf16 = {1'b1, 8'd129, score_delta[3:0], 3'b000};
        end else if (score_delta[3]) begin
            neg_quarter_delta_bf16 = {1'b1, 8'd128, score_delta[2:0], 4'b0000};
        end else if (score_delta[2]) begin
            neg_quarter_delta_bf16 = {1'b1, 8'd127, score_delta[1:0], 5'b00000};
        end else if (score_delta[1]) begin
            neg_quarter_delta_bf16 = {1'b1, 8'd126, score_delta[0],   6'b000000};
        end else begin
            // delta == 1 -> -0.25 = -1.0 * 2^-2 -> exp = 125
            neg_quarter_delta_bf16 = {1'b1, 8'd125, 7'b0000000};
        end
    end

    wire        eml_start = sm_active || eml_direct_start;
    wire [15:0] eml_x_in  = sm_active ? neg_quarter_delta_bf16 : eml_direct_x;
    wire [15:0] eml_y_in  = sm_active ? BF16_ONE               : eml_direct_y;
    wire        eml_done_wire;
    wire [15:0] eml_result_wire;
    wire        eml_unit_busy;

    eml_unit eml_coproc (
        .clk(clk),
        .rst_n(rst_n),
        .start(eml_start),
        .x_word(eml_x_in),
        .y_word(eml_y_in),
        .done(eml_done_wire),
        .result(eml_result_wire),
        .busy(eml_unit_busy)
    );

    // 3-stage metadata pipeline aligned to `eml_unit`'s `done` (s1 -> s2 -> s3 -> combinational s4).
    reg [3:0] tag_class_s1, tag_class_s2, tag_class_s3;
    reg       tag_direct_s1, tag_direct_s2, tag_direct_s3;

    assign eml_out_valid     = eml_done_wire;
    assign eml_out_class     = tag_class_s3;
    assign eml_out_word      = eml_result_wire;
    assign eml_out_is_direct = tag_direct_s3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pixel_index           <= {PIXEL_INDEX_BITS{1'b0}};
            count_up_registered   <= {HIDDEN_COUNT{1'b0}};
            count_down_registered <= {HIDDEN_COUNT{1'b0}};
            last_pixel_registered <= 1'b0;
            sums                  <= {SUMS_WIDTH{1'b0}};
            hidden_registered     <= {HIDDEN_COUNT{1'b0}};
            hidden_ready          <= 1'b0;
            scores_registered     <= {SCORES_WIDTH{1'b0}};
            scores_ready          <= 1'b0;
            digit                 <= {DIGIT_BITS{1'b0}};
            digit_valid           <= 1'b0;
            winning_score         <= {SCORE_BITS{1'b0}};
            sm_active             <= 1'b0;
            sm_class              <= 4'd0;
            sm_scores             <= {SCORES_WIDTH{1'b0}};
            sm_max_score          <= {SCORE_BITS{1'b0}};
            tag_class_s1          <= 4'd0;
            tag_class_s2          <= 4'd0;
            tag_class_s3          <= 4'd0;
            tag_direct_s1         <= 1'b0;
            tag_direct_s2         <= 1'b0;
            tag_direct_s3         <= 1'b0;
        end else begin
            // Classifier pipeline
            count_up_registered   <= pixel_counts ? excite  : {HIDDEN_COUNT{1'b0}};
            count_down_registered <= pixel_counts ? inhibit : {HIDDEN_COUNT{1'b0}};
            last_pixel_registered <= frame_complete;
            hidden_ready          <= last_pixel_registered;
            scores_ready          <= hidden_ready;
            digit_valid           <= scores_ready;

            if (pixel_valid) begin
                pixel_index <= is_last_pixel ? {PIXEL_INDEX_BITS{1'b0}} : pixel_index + 1'b1;
            end
            sums <= last_pixel_registered ? {SUMS_WIDTH{1'b0}} : next_sums;
            if (last_pixel_registered) hidden_registered <= fired;
            if (hidden_ready)          scores_registered <= scores;
            if (scores_ready) begin
                digit         <= winning_digit_wire;
                winning_score <= max_score_wire;
                sm_scores     <= scores_registered;
                sm_max_score  <= max_score_wire;
                sm_class      <= 4'd0;
                sm_active     <= 1'b1;
            end else if (sm_active) begin
                if (sm_class == CLASS_COUNT - 1) begin
                    sm_active <= 1'b0;
                end else begin
                    sm_class <= sm_class + 4'd1;
                end
            end

            // EML metadata pipeline
            tag_class_s1  <= sm_class;
            tag_class_s2  <= tag_class_s1;
            tag_class_s3  <= tag_class_s2;
            tag_direct_s1 <= !sm_active && eml_direct_start;
            tag_direct_s2 <= tag_direct_s1;
            tag_direct_s3 <= tag_direct_s2;
        end
    end
endmodule
