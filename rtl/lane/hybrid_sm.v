// Programmable Hybrid EML-4090 Streaming Multiprocessor (`hybrid_sm.v`).
//
// Fuses:
//   1. `hybrid_mac_tile` (16 parallel programmable Ternary/INT4 MACs/cycle, zero FP multipliers)
//   2. `int24_to_e11m23` lossless integer-to-complex e11m23 bridge
//   3. `eml_multiprocessor` (4 parallel complex e11m23 EML lanes, 64-thread warp RF, 49-cyc pipe)
//
// Linear projections run on the MAC tile; hardware transfers the 16 scaled results directly into
// the EML warp register file (`xfer_start`), and `eml_multiprocessor` immediately executes
// `@emlc.kernel` nonlinearities (`FastGELU`, `Sigmoid`, `Softmax`, `RMSNorm`, etc.).
`include "eml_lane_wide.vh"

module hybrid_sm #(
    parameter TILE_ROWS     = 16,
    parameter LANES         = 4,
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

    // Linear MAC tile control
    input  wire                        mac_clear,
    input  wire                        mac_valid,
    input  wire                        mac_mode_int4,
    input  wire signed [7:0]           mac_act_in,
    input  wire [TILE_ROWS*4-1:0]      mac_weights_in,
    output wire [31:0]                 mac_ops_count,

    // Bridge: transfer TILE_ROWS MAC accumulators -> EML RF[xfer_thread_base + 0..15][xfer_slot]
    input  wire                        xfer_start,
    input  wire [5:0]                  xfer_thread_base,
    input  wire [4:0]                  xfer_slot,
    input  wire signed [7:0]           xfer_exp_shift,
    output wire                        xfer_busy,

    // EML-SIMT multiprocessor control & preload/readback
    input  wire                        eml_start,
    input  wire [7:0]                  eml_active_threads_minus1,
    input  wire                        imem_we,
    input  wire [7:0]                  imem_addr,
    input  wire [BUNDLE_BITS-1:0]      imem_wdata,
    input  wire                        uni_we,
    input  wire [3:0]                  uni_addr,
    input  wire [COMPLEX_BITS-1:0]     uni_wdata,
    input  wire                        rf_host_we,
    input  wire [5:0]                  rf_host_thread,
    input  wire [4:0]                  rf_host_slot,
    input  wire [COMPLEX_BITS-1:0]     rf_host_wdata,
    output wire [COMPLEX_BITS-1:0]     rf_host_rdata,
    output wire                        eml_busy,
    output wire                        eml_done,
    output wire [31:0]                 eml_cycle_count
);
    wire [TILE_ROWS*24-1:0] tile_acc;

    hybrid_mac_tile #(.TILE_ROWS(TILE_ROWS)) mac_tile (
        .clock(clock),
        .reset(reset),
        .mac_clear(mac_clear),
        .mac_valid(mac_valid),
        .mode_int4(mac_mode_int4),
        .act_in(mac_act_in),
        .weights_in(mac_weights_in),
        .acc_out(tile_acc),
        .mac_ops_count(mac_ops_count)
    );

    // Hardware transfer FSM: streams tile_acc[0..TILE_ROWS-1] through int24_to_e11m23 into EML RF.
    reg        xfer_active;
    reg [3:0]  xfer_idx;
    reg [5:0]  xfer_tbase_q;
    reg [4:0]  xfer_slot_q;
    reg signed [7:0] xfer_shift_q;

    assign xfer_busy = xfer_active;

    wire signed [23:0] cur_acc = tile_acc[xfer_idx * 24 +: 24];
    wire [`PART_BITS-1:0] cur_re_float;

    int24_to_e11m23 bridge (
        .val_in(cur_acc),
        .exp_shift(xfer_shift_q),
        .float_out(cur_re_float)
    );

    always @(posedge clock) begin
        if (reset) begin
            xfer_active  <= 1'b0;
            xfer_idx     <= 4'd0;
            xfer_tbase_q <= 6'd0;
            xfer_slot_q  <= 5'd0;
            xfer_shift_q <= 8'sd0;
        end else if (xfer_start && !xfer_active && !eml_busy) begin
            xfer_active  <= 1'b1;
            xfer_idx     <= 4'd0;
            xfer_tbase_q <= xfer_thread_base;
            xfer_slot_q  <= xfer_slot;
            xfer_shift_q <= xfer_exp_shift;
        end else if (xfer_active) begin
            if (xfer_idx == TILE_ROWS - 1) begin
                xfer_active <= 1'b0;
            end else begin
                xfer_idx <= xfer_idx + 4'd1;
            end
        end
    end

    wire                    rf_we_mux     = xfer_active ? 1'b1                               : rf_host_we;
    wire [5:0]              rf_thread_mux = xfer_active ? (xfer_tbase_q + {2'd0, xfer_idx})  : rf_host_thread;
    wire [4:0]              rf_slot_mux   = xfer_active ? xfer_slot_q                        : rf_host_slot;
    wire [COMPLEX_BITS-1:0] rf_wdata_mux  = xfer_active ? {cur_re_float, {`PART_BITS{1'b0}}} : rf_host_wdata;

    eml_multiprocessor #(
        .LANES(LANES),
        .WARP_THREADS(WARP_THREADS),
        .SLOTS(SLOTS),
        .UNIFORM_SLOTS(UNIFORM_SLOTS),
        .IMEM_DEPTH(IMEM_DEPTH)
    ) eml_core (
        .clock(clock),
        .reset(reset),
        .start(eml_start),
        .start_pc(8'd0),
        .active_threads_minus1(eml_active_threads_minus1),
        .busy(eml_busy),
        .done(eml_done),
        .cycle_count(eml_cycle_count),
        .imem_we(imem_we),
        .imem_addr(imem_addr),
        .imem_wdata(imem_wdata),
        .uni_we(uni_we),
        .uni_addr(uni_addr),
        .uni_wdata(uni_wdata),
        .rf_host_we(rf_we_mux),
        .rf_host_thread(rf_thread_mux),
        .rf_host_slot(rf_slot_mux),
        .rf_host_wdata(rf_wdata_mux),
        .rf_host_rdata(rf_host_rdata)
    );
endmodule
