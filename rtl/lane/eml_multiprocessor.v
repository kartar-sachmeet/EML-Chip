// EML-SIMT multiprocessor (Step 3 of docs/architecture.md):
//   - LANES parallel complex e11m23 `eml_lane` pipelines (latency LANE_LATENCY = 49 cycles)
//   - WARP_THREADS threads per warp (64 >= 49 hides pipeline latency without stalls)
//   - Per-thread register file (WARP_THREADS x SLOTS x 70-bit complex, slot 0 fixed at 1.0)
//   - Uniform register file (UNIFORM_SLOTS x 70-bit complex, broadcast to all threads)
//   - Instruction memory holding bundles of up to LANES EML micro-ops + halt bit
//   - Same-cycle writeback bypass so dependent bundles at distance ceil(L/W) see fresh values
`include "eml_lane_wide.vh"

module eml_multiprocessor #(
    parameter LANES         = 4,
    parameter REAL_LANES    = 0,  // trailing lanes use lean real-only `eml_real_lane` (~3.4x fewer DSPs)
    parameter WARP_THREADS  = 64,
    parameter SLOTS         = 32,
    parameter UNIFORM_SLOTS = 16,
    parameter IMEM_DEPTH    = 256,
    parameter OP_BITS       = 20,
    parameter BUNDLE_BITS   = LANES * OP_BITS + 1,
    parameter COMPLEX_BITS  = 2 * `PART_BITS
) (
    input  wire                        clock,
    input  wire                        reset,

    // Control
    input  wire                        start,
    input  wire [7:0]                  start_pc,
    input  wire [7:0]                  active_threads_minus1,
    output wire                        busy,
    output reg                         done,
    output reg  [31:0]                 cycle_count,

    // Instruction memory write port
    input  wire                        imem_we,
    input  wire [7:0]                  imem_addr,
    input  wire [BUNDLE_BITS-1:0]      imem_wdata,

    // Uniform register file write port
    input  wire                        uni_we,
    input  wire [3:0]                  uni_addr,
    input  wire [COMPLEX_BITS-1:0]     uni_wdata,

    // Host register file preload / readback port (active when !busy)
    input  wire                        rf_host_we,
    input  wire [5:0]                  rf_host_thread,
    input  wire [4:0]                  rf_host_slot,
    input  wire [COMPLEX_BITS-1:0]     rf_host_wdata,
    output wire [COMPLEX_BITS-1:0]     rf_host_rdata
);
    `include "eml_lane_parameters.vh"
    `include "eml_lane_schedule.vh"

    localparam [`PART_BITS-1:0] ONE_PART = EXPONENT_BIAS << MANTISSA_BITS;
    localparam [COMPLEX_BITS-1:0] ONE_COMPLEX = {ONE_PART, {`PART_BITS{1'b0}}};

    // Match `eml_real_lane` latency (30 cycles) to `eml_lane` (LANE_LATENCY = 49 cycles).
    localparam REAL_LOG_LATENCY  = 1 + TABLE_LATENCY + NORMALIZE_LATENCY + WIDE_MULTIPLY_LATENCY
                                   + 3 + NORMALIZE_LATENCY + 1;
    localparam REAL_TERMS_READY  = EXP_MAGNITUDE_LATENCY > REAL_LOG_LATENCY
                                   ? EXP_MAGNITUDE_LATENCY : REAL_LOG_LATENCY;
    localparam REAL_LANE_LATENCY = REAL_TERMS_READY + ROUND_SUM_LATENCY;
    localparam REAL_ALIGN_DEPTH  = LANE_LATENCY - REAL_LANE_LATENCY;

    localparam [1:0] STATE_IDLE  = 2'd0;
    localparam [1:0] STATE_RUN   = 2'd1;
    localparam [1:0] STATE_DRAIN = 2'd2;

    reg [1:0]  state;
    reg [7:0]  pc;
    reg [5:0]  thread_idx;
    reg [5:0]  last_thread;
    reg [7:0]  drain_cnt;

    assign busy = (state != STATE_IDLE);

    // Instruction memory and uniform register file
    reg [BUNDLE_BITS-1:0]  imem     [0:IMEM_DEPTH-1];
    reg [COMPLEX_BITS-1:0] uniforms [0:UNIFORM_SLOTS-1];

    // Warp register file: flattened [thread * SLOTS + slot]
    reg [COMPLEX_BITS-1:0] regfile  [0:WARP_THREADS * SLOTS - 1];

    always @(posedge clock) begin
        if (imem_we) imem[imem_addr] <= imem_wdata;
        if (uni_we)  uniforms[uni_addr] <= uni_wdata;
    end

    wire [BUNDLE_BITS-1:0] cur_bundle = imem[pc];
    wire cur_halt = cur_bundle[BUNDLE_BITS-1];
    wire issuing = (state == STATE_RUN) && !cur_halt;

    // Per-lane pipeline metadata shift registers (depth LANE_LATENCY)
    reg        wb_valid_pipe  [0:LANES-1][0:LANE_LATENCY-1];
    reg [5:0]  wb_thread_pipe [0:LANES-1][0:LANE_LATENCY-1];
    reg [4:0]  wb_dst_pipe    [0:LANES-1][0:LANE_LATENCY-1];

    wire        wb_valid  [0:LANES-1];
    wire [5:0]  wb_thread [0:LANES-1];
    wire [4:0]  wb_dst    [0:LANES-1];
    wire [COMPLEX_BITS-1:0] lane_result [0:LANES-1];

    genvar lane_i;
    generate
        for (lane_i = 0; lane_i < LANES; lane_i = lane_i + 1) begin : gen_lane
            wire [OP_BITS-1:0] op = cur_bundle[lane_i * OP_BITS +: OP_BITS];
            wire       op_valid = issuing && op[19];
            wire [4:0] op_dst   = op[18:14];
            wire       a_is_uni = op[13];
            wire [4:0] a_idx    = op[12:8];
            wire       b_is_uni = op[7];
            wire [4:0] b_idx    = op[6:2];

            // Read operands with same-cycle writeback bypass across all lanes
            reg [COMPLEX_BITS-1:0] op_a;
            reg [COMPLEX_BITS-1:0] op_b;
            integer wb_j;
            always @(*) begin
                wb_j = 0;
                if (a_is_uni) begin
                    op_a = uniforms[a_idx[3:0]];
                end else if (a_idx == 5'd0) begin
                    op_a = ONE_COMPLEX;
                end else begin
                    op_a = regfile[{thread_idx, a_idx}];
                    for (wb_j = 0; wb_j < LANES; wb_j = wb_j + 1) begin
                        if (wb_valid[wb_j] && wb_thread[wb_j] == thread_idx && wb_dst[wb_j] == a_idx)
                            op_a = lane_result[wb_j];
                    end
                end

                if (b_is_uni) begin
                    op_b = uniforms[b_idx[3:0]];
                end else if (b_idx == 5'd0) begin
                    op_b = ONE_COMPLEX;
                end else begin
                    op_b = regfile[{thread_idx, b_idx}];
                    for (wb_j = 0; wb_j < LANES; wb_j = wb_j + 1) begin
                        if (wb_valid[wb_j] && wb_thread[wb_j] == thread_idx && wb_dst[wb_j] == b_idx)
                            op_b = lane_result[wb_j];
                    end
                end
            end

            if (lane_i < (LANES - REAL_LANES)) begin : gen_complex_lane
                wire [`PART_BITS-1:0] res_re, res_im;
                eml_lane lane_inst (
                    .clock(clock),
                    .a_real(op_a[COMPLEX_BITS-1:`PART_BITS]),
                    .a_imaginary(op_a[`PART_BITS-1:0]),
                    .b_real(op_b[COMPLEX_BITS-1:`PART_BITS]),
                    .b_imaginary(op_b[`PART_BITS-1:0]),
                    .result_real(res_re),
                    .result_imaginary(res_im)
                );
                assign lane_result[lane_i] = {res_re, res_im};
            end else begin : gen_real_lane
                wire [`PART_BITS-1:0] real_res_raw, real_res_aligned;
                eml_real_lane real_lane_inst (
                    .clock(clock),
                    .a_real(op_a[COMPLEX_BITS-1:`PART_BITS]),
                    .b_real(op_b[COMPLEX_BITS-1:`PART_BITS]),
                    .result_real(real_res_raw),
                    .real_lane_latency()
                );
                delay_line #(.WIDTH(`PART_BITS), .DEPTH(REAL_ALIGN_DEPTH)) align_real_res (
                    clock, real_res_raw, real_res_aligned
                );
                assign lane_result[lane_i] = {real_res_aligned, {`PART_BITS{1'b0}}};
            end

            // Metadata pipeline aligned with `eml_lane`'s LANE_LATENCY
            integer st;
            always @(posedge clock) begin
                if (reset) begin
                    for (st = 0; st < LANE_LATENCY; st = st + 1) begin
                        wb_valid_pipe[lane_i][st]  <= 1'b0;
                        wb_thread_pipe[lane_i][st] <= 6'd0;
                        wb_dst_pipe[lane_i][st]    <= 5'd0;
                    end
                end else begin
                    wb_valid_pipe[lane_i][0]  <= op_valid;
                    wb_thread_pipe[lane_i][0] <= thread_idx;
                    wb_dst_pipe[lane_i][0]    <= op_dst;
                    for (st = 1; st < LANE_LATENCY; st = st + 1) begin
                        wb_valid_pipe[lane_i][st]  <= wb_valid_pipe[lane_i][st-1];
                        wb_thread_pipe[lane_i][st] <= wb_thread_pipe[lane_i][st-1];
                        wb_dst_pipe[lane_i][st]    <= wb_dst_pipe[lane_i][st-1];
                    end
                end
            end

            assign wb_valid[lane_i]  = wb_valid_pipe[lane_i][LANE_LATENCY-1];
            assign wb_thread[lane_i] = wb_thread_pipe[lane_i][LANE_LATENCY-1];
            assign wb_dst[lane_i]    = wb_dst_pipe[lane_i][LANE_LATENCY-1];
        end
    endgenerate

    // Register file writes (host preload when idle, lane writebacks during execution)
    integer w_lane;
    always @(posedge clock) begin
        if (!busy && rf_host_we && rf_host_slot != 5'd0) begin
            regfile[{rf_host_thread, rf_host_slot}] <= rf_host_wdata;
        end else begin
            for (w_lane = 0; w_lane < LANES; w_lane = w_lane + 1) begin
                if (wb_valid[w_lane] && wb_dst[w_lane] != 5'd0) begin
                    regfile[{wb_thread[w_lane], wb_dst[w_lane]}] <= lane_result[w_lane];
                end
            end
        end
    end

    assign rf_host_rdata = (rf_host_slot == 5'd0) ? ONE_COMPLEX : regfile[{rf_host_thread, rf_host_slot}];

    // Sequencer FSM
    always @(posedge clock) begin
        if (reset) begin
            state       <= STATE_IDLE;
            pc          <= 8'd0;
            thread_idx  <= 6'd0;
            last_thread <= 6'd63;
            drain_cnt   <= 8'd0;
            done        <= 1'b0;
            cycle_count <= 32'd0;
        end else begin
            done <= 1'b0;
            case (state)
                STATE_IDLE: begin
                    if (start) begin
                        state       <= STATE_RUN;
                        pc          <= start_pc;
                        thread_idx  <= 6'd0;
                        last_thread <= active_threads_minus1[5:0];
                        cycle_count <= 32'd0;
                    end
                end
                STATE_RUN: begin
                    cycle_count <= cycle_count + 32'd1;
                    if (cur_halt) begin
                        state     <= STATE_DRAIN;
                        drain_cnt <= LANE_LATENCY[7:0];
                    end else if (thread_idx == last_thread) begin
                        thread_idx <= 6'd0;
                        pc         <= pc + 8'd1;
                    end else begin
                        thread_idx <= thread_idx + 6'd1;
                    end
                end
                STATE_DRAIN: begin
                    cycle_count <= cycle_count + 32'd1;
                    if (drain_cnt == 8'd0) begin
                        state <= STATE_IDLE;
                        done  <= 1'b1;
                    end else begin
                        drain_cnt <= drain_cnt - 8'd1;
                    end
                end
                default: state <= STATE_IDLE;
            endcase
        end
    end
endmodule
