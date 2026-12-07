// 4-SM Hybrid EML-4090 Cluster (`hybrid_cluster.v`) with AXI4 Burst DMA & Hardware Tile Loop.
//
// Instantiates SM_COUNT (default 4) parallel `hybrid_sm` cores:
//   - Linear compute: SM_COUNT x 16 = 64 parallel Ternary/INT4 MACs/cycle
//   - EML compute:    SM_COUNT x 4  = 16 parallel complex e11m23 EML lanes (256 warp threads)
//
// An autonomous AXI4-style burst DMA & hardware loop controller fetches packed weight+activation
// beats directly from external memory (`axi_rdata`: 256-bit weights + 8-bit activation), runs
// all 4 SMs' MAC tiles in lockstep, transfers results via `int24_to_e11m23` into each SM's warp
// register file, and launches all 4 EML multiprocessors in parallel.
`include "eml_lane_wide.vh"

module hybrid_cluster #(
    parameter SM_COUNT      = 4,
    parameter TILE_ROWS     = 16,
    parameter LANES_PER_SM  = 4,
    parameter WARP_THREADS  = 64,
    parameter SLOTS         = 32,
    parameter OP_BITS       = 20,
    parameter BUNDLE_BITS   = LANES_PER_SM * OP_BITS + 1,
    parameter COMPLEX_BITS  = 2 * `PART_BITS,
    parameter AXI_DATA_BITS = SM_COUNT * TILE_ROWS * 4 + 8  // 256b weights + 8b act = 264b
) (
    input  wire                       clock,
    input  wire                       reset,

    // Autonomous cluster launch configuration
    input  wire                       cluster_start,
    input  wire [3:0]                 cfg_num_tiles,     // tiles per SM (1..4 -> up to 64 threads/SM)
    input  wire [7:0]                 cfg_cols,          // columns per tile (AXI burst length)
    input  wire                       cfg_mode_int4,
    input  wire signed [7:0]          cfg_exp_shift,
    input  wire [4:0]                 cfg_in_slot,
    input  wire [31:0]                cfg_base_addr,
    output wire                       cluster_busy,
    output reg                        cluster_done,
    output reg  [31:0]                cluster_cycles,
    output wire [31:0]                total_mac_ops,

    // AXI4-style burst read master interface (to DDR3 / GDDR6 / HBM controller)
    output reg                        axi_arvalid,
    input  wire                       axi_arready,
    output reg  [31:0]                axi_araddr,
    output reg  [7:0]                 axi_arlen,
    input  wire                       axi_rvalid,
    output wire                       axi_rready,
    input  wire [AXI_DATA_BITS-1:0]   axi_rdata,
    input  wire                       axi_rlast,

    // Broadcast IMEM / CONST preload port (writes all SMs simultaneously when idle)
    input  wire                       imem_we,
    input  wire [7:0]                 imem_addr,
    input  wire [BUNDLE_BITS-1:0]     imem_wdata,
    input  wire                       rf_const_we,
    input  wire [5:0]                 rf_const_thread,
    input  wire [4:0]                 rf_const_slot,
    input  wire [COMPLEX_BITS-1:0]    rf_const_wdata,

    // Host readback port (select SM + thread + slot)
    input  wire [1:0]                 rd_sm,
    input  wire [5:0]                 rd_thread,
    input  wire [4:0]                 rd_slot,
    output wire [COMPLEX_BITS-1:0]    rd_data
);
    localparam [2:0] ST_IDLE     = 3'd0;
    localparam [2:0] ST_CLR_TILE = 3'd1;
    localparam [2:0] ST_AR_REQ   = 3'd2;
    localparam [2:0] ST_R_STREAM = 3'd3;
    localparam [2:0] ST_XFER     = 3'd4;
    localparam [2:0] ST_EML_RUN  = 3'd5;

    reg [2:0]  state;
    reg [3:0]  tile_idx;
    reg [31:0] cur_addr;
    reg        mac_clear_r;
    reg        xfer_start_r;
    reg        eml_start_r;

    assign cluster_busy = (state != ST_IDLE);
    assign axi_rready   = (state == ST_R_STREAM);

    wire mac_valid_w = (state == ST_R_STREAM) && axi_rvalid;
    wire signed [7:0] act_beat = axi_rdata[AXI_DATA_BITS-1 -: 8];

    wire [SM_COUNT-1:0] sm_xfer_busy;
    wire [SM_COUNT-1:0] sm_eml_busy;
    wire [SM_COUNT-1:0] sm_eml_done;
    wire [31:0]         sm_mac_ops  [0:SM_COUNT-1];
    wire [COMPLEX_BITS-1:0] sm_rdata [0:SM_COUNT-1];

    wire [7:0] active_threads_m1 = (cfg_num_tiles * TILE_ROWS) - 8'd1;

    genvar s;
    generate
        for (s = 0; s < SM_COUNT; s = s + 1) begin : gen_sm
            wire [TILE_ROWS*4-1:0] sm_weights = axi_rdata[s * TILE_ROWS * 4 +: TILE_ROWS * 4];
            hybrid_sm #(
                .TILE_ROWS(TILE_ROWS),
                .LANES(LANES_PER_SM),
                .WARP_THREADS(WARP_THREADS),
                .SLOTS(SLOTS)
            ) sm_inst (
                .clock(clock),
                .reset(reset),
                .mac_clear(mac_clear_r),
                .mac_valid(mac_valid_w),
                .mac_mode_int4(cfg_mode_int4),
                .mac_act_in(act_beat),
                .mac_weights_in(sm_weights),
                .mac_ops_count(sm_mac_ops[s]),
                .xfer_start(xfer_start_r),
                .xfer_thread_base({tile_idx[1:0], 4'd0}),
                .xfer_slot(cfg_in_slot),
                .xfer_exp_shift(cfg_exp_shift),
                .xfer_busy(sm_xfer_busy[s]),
                .eml_start(eml_start_r),
                .eml_active_threads_minus1(active_threads_m1),
                .imem_we(imem_we),
                .imem_addr(imem_addr),
                .imem_wdata(imem_wdata),
                .uni_we(1'b0),
                .uni_addr(4'd0),
                .uni_wdata({COMPLEX_BITS{1'b0}}),
                .rf_host_we(rf_const_we),
                .rf_host_thread(rf_const_we ? rf_const_thread : rd_thread),
                .rf_host_slot(rf_const_we ? rf_const_slot : rd_slot),
                .rf_host_wdata(rf_const_wdata),
                .rf_host_rdata(sm_rdata[s]),
                .eml_busy(sm_eml_busy[s]),
                .eml_done(sm_eml_done[s]),
                .eml_cycle_count()
            );
        end
    endgenerate

    assign rd_data       = sm_rdata[rd_sm];
    assign total_mac_ops = sm_mac_ops[0] + sm_mac_ops[1] + sm_mac_ops[2] + sm_mac_ops[3];

    always @(posedge clock) begin
        if (reset) begin
            state          <= ST_IDLE;
            tile_idx       <= 4'd0;
            cur_addr       <= 32'd0;
            axi_arvalid    <= 1'b0;
            axi_araddr     <= 32'd0;
            axi_arlen      <= 8'd0;
            mac_clear_r    <= 1'b0;
            xfer_start_r   <= 1'b0;
            eml_start_r    <= 1'b0;
            cluster_done   <= 1'b0;
            cluster_cycles <= 32'd0;
        end else begin
            mac_clear_r  <= 1'b0;
            xfer_start_r <= 1'b0;
            eml_start_r  <= 1'b0;
            cluster_done <= 1'b0;

            if (state != ST_IDLE) begin
                cluster_cycles <= cluster_cycles + 32'd1;
            end

            case (state)
                ST_IDLE: begin
                    if (cluster_start) begin
                        tile_idx       <= 4'd0;
                        cur_addr       <= cfg_base_addr;
                        cluster_cycles <= 32'd0;
                        mac_clear_r    <= 1'b1;
                        state          <= ST_CLR_TILE;
                    end
                end
                ST_CLR_TILE: begin
                    axi_arvalid <= 1'b1;
                    axi_araddr  <= cur_addr;
                    axi_arlen   <= cfg_cols - 8'd1;
                    state       <= ST_AR_REQ;
                end
                ST_AR_REQ: begin
                    if (axi_arvalid && axi_arready) begin
                        axi_arvalid <= 1'b0;
                        state       <= ST_R_STREAM;
                    end
                end
                ST_R_STREAM: begin
                    if (axi_rvalid && axi_rlast) begin
                        xfer_start_r <= 1'b1;
                        cur_addr     <= cur_addr + {24'd0, cfg_cols};
                        state        <= ST_XFER;
                    end
                end
                ST_XFER: begin
                    if (!xfer_start_r && (sm_xfer_busy == {SM_COUNT{1'b0}})) begin
                        if (tile_idx + 4'd1 == cfg_num_tiles) begin
                            eml_start_r <= 1'b1;
                            state       <= ST_EML_RUN;
                        end else begin
                            tile_idx    <= tile_idx + 4'd1;
                            mac_clear_r <= 1'b1;
                            state       <= ST_CLR_TILE;
                        end
                    end
                end
                ST_EML_RUN: begin
                    if (!eml_start_r && (&sm_eml_done)) begin
                        state        <= ST_IDLE;
                        cluster_done <= 1'b1;
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
