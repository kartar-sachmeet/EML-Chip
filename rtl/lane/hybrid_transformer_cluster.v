// Autonomous 4-SM Hybrid EML-4090 Transformer Cluster (`hybrid_transformer_cluster.v`).
//
// Upgrades `hybrid_cluster.v` with tapeout-architecture system infrastructure:
//   1. 4x `hybrid_sm_v2`: 256 parallel INT4/Ternary MACs/cycle (4x denser 2D `hybrid_mac_array`
//      with true 2-bit packed ternary unpacking) + 16 mixed EML lanes (8 complex + 8 lean real).
//   2. Double-buffered Ping-Pong On-Chip SRAM (Bank 0 / Bank 1): AXI4 Read DMA prefetches
//      Tile t+1 into Bank B while SMs concurrently execute MAC/XFER/EML on Tile t from Bank A.
//   3. Full AXI4 Read + Write Master (`AR`/`R` + `AW`/`W`/`B`): streams computed EML output
//      vectors directly back to external DRAM / KV-cache.
//   4. On-chip Multi-Layer Command Queue (`CMD_DEPTH = 16`): executes an entire sequence of
//      Transformer layers (linear projections + distinct compiled `@emlc.kernel` ops via
//      `eml_start_pc` + DRAM writebacks) autonomously from a single `cluster_start` pulse.
`include "eml_lane_wide.vh"

module hybrid_transformer_cluster #(
    parameter SM_COUNT      = 4,
    parameter TILE_ROWS     = 16,
    parameter TILE_COLS     = 4,
    parameter LANES_PER_SM  = 4,
    parameter REAL_LANES    = 2,
    parameter WARP_THREADS  = 64,
    parameter SLOTS         = 32,
    parameter SRAM_DEPTH    = 64,
    parameter CMD_DEPTH     = 16,
    parameter OP_BITS       = 20,
    parameter BUNDLE_BITS   = LANES_PER_SM * OP_BITS + 1,
    parameter COMPLEX_BITS  = 2 * `PART_BITS,
    parameter SM_W_BITS     = TILE_ROWS * TILE_COLS * 4,          // 256b weights / SM
    parameter ACT_BITS      = TILE_COLS * 8,                      // 32b (4x INT8 acts)
    parameter AXI_RDATA_BITS = SM_COUNT * SM_W_BITS + 2 * ACT_BITS, // 1024b wts + 64b (2 act quads) = 1088b
    parameter AXI_WDATA_BITS = 128                                // {58'd0, complex_e11m23[69:0]}
) (
    input  wire                          clock,
    input  wire                          reset,

    // Multi-layer autonomous launch control
    input  wire                          cluster_start,
    input  wire [3:0]                    cfg_num_cmds,      // number of descriptors to execute (1..CMD_DEPTH)
    output wire                          cluster_busy,
    output reg                           cluster_done,
    output reg  [31:0]                   cluster_cycles,
    output reg  [31:0]                   overlap_cycles,    // cycles where AXI RD overlaps SM compute
    output wire [31:0]                   total_mac_ops,

    // On-chip Layer Descriptor Command Queue write port (128-bit descriptor)
    input  wire                          cmd_we,
    input  wire [3:0]                    cmd_addr,
    input  wire [127:0]                  cmd_wdata,

    // Full AXI4 Read Master (weight + activation tiles -> ping-pong SRAM)
    output reg                           axi_arvalid,
    input  wire                          axi_arready,
    output reg  [31:0]                   axi_araddr,
    output reg  [7:0]                    axi_arlen,
    input  wire                          axi_rvalid,
    output wire                          axi_rready,
    input  wire [AXI_RDATA_BITS-1:0]     axi_rdata,
    input  wire                          axi_rlast,

    // Full AXI4 Write Master (SM EML outputs -> external DRAM / KV-cache)
    output reg                           axi_awvalid,
    input  wire                          axi_awready,
    output reg  [31:0]                   axi_awaddr,
    output reg  [7:0]                    axi_awlen,
    output wire                          axi_wvalid,
    input  wire                          axi_wready,
    output wire [AXI_WDATA_BITS-1:0]     axi_wdata,
    output wire                          axi_wlast,
    input  wire                          axi_bvalid,
    output wire                          axi_bready,

    // Broadcast IMEM / Uniform / RF constant preload port (when !cluster_busy)
    input  wire                          imem_we,
    input  wire [7:0]                    imem_addr,
    input  wire [BUNDLE_BITS-1:0]        imem_wdata,
    input  wire                          uni_we,
    input  wire [3:0]                    uni_addr,
    input  wire [COMPLEX_BITS-1:0]       uni_wdata,
    input  wire                          rf_const_we,
    input  wire [5:0]                    rf_const_thread,
    input  wire [4:0]                    rf_const_slot,
    input  wire [COMPLEX_BITS-1:0]       rf_const_wdata
);
    // ---------------------------------------------------------------- Command Queue
    reg [127:0] cmd_mem [0:CMD_DEPTH-1];
    always @(posedge clock) begin
        if (cmd_we) cmd_mem[cmd_addr] <= cmd_wdata;
    end

    reg [3:0] cmd_idx;
    reg [3:0] num_cmds_q;
    wire [127:0] cur_cmd = cmd_mem[cmd_idx];

    wire [31:0]       cur_src_addr      = cur_cmd[31:0];
    wire [31:0]       cur_dst_addr      = cur_cmd[63:32];
    wire [3:0]        cur_num_tiles     = cur_cmd[67:64];
    wire [5:0]        cur_beats_tile    = cur_cmd[73:68];
    wire              cur_mode_int4     = cur_cmd[74];
    wire              cur_run_eml       = cur_cmd[75];
    wire signed [7:0] cur_exp_shift     = cur_cmd[83:76];
    wire [4:0]        cur_in_slot       = cur_cmd[88:84];
    wire [4:0]        cur_out_slot      = cur_cmd[93:89];
    wire [7:0]        cur_eml_start_pc  = cur_cmd[101:94];

    // ---------------------------------------------------------------- Double-Buffered Ping-Pong SRAM
    reg [AXI_RDATA_BITS-1:0] sram_bank0 [0:SRAM_DEPTH-1];
    reg [AXI_RDATA_BITS-1:0] sram_bank1 [0:SRAM_DEPTH-1];
    reg [1:0]                bank_full;

    // ---------------------------------------------------------------- Top-Level & Concurrent FSM States
    localparam [2:0] TOP_IDLE    = 3'd0;
    localparam [2:0] TOP_EXEC    = 3'd1;  // concurrent DMA prefetch + SM MAC/XFER across tiles
    localparam [2:0] TOP_EML     = 3'd2;  // EML warp execution across all 4 SMs
    localparam [2:0] TOP_WR_AW   = 3'd3;  // AXI4 AW request for DRAM/KV-cache writeback
    localparam [2:0] TOP_WR_DATA = 3'd4;  // AXI4 W stream from SM RFs to DRAM
    localparam [2:0] TOP_WR_RESP = 3'd5;  // AXI4 B response

    localparam [1:0] DMA_IDLE = 2'd0;
    localparam [1:0] DMA_AR   = 2'd1;
    localparam [1:0] DMA_R    = 2'd2;
    localparam [1:0] DMA_DONE = 2'd3;

    localparam [2:0] CMP_WAIT_BANK = 3'd0;
    localparam [2:0] CMP_CLR_MAC   = 3'd1;
    localparam [2:0] CMP_STREAM    = 3'd2;
    localparam [2:0] CMP_XFER      = 3'd3;
    localparam [2:0] CMP_DONE      = 3'd4;

    reg [2:0]  top_state;
    reg [1:0]  dma_state;
    reg [2:0]  cmp_state;

    // DMA Read tracking
    reg [3:0]  dma_tile;
    reg        dma_bank;
    reg [5:0]  dma_beat;
    reg [31:0] dma_addr;

    // Compute tracking
    reg [3:0]  cmp_tile;
    reg        cmp_bank;
    reg [5:0]  cmp_beat;
    reg        cmp_tern_half;
    reg        mac_clear_r;
    reg        xfer_start_r;
    reg        eml_start_r;

    // AXI Writeback tracking
    reg [1:0]  wr_sm;
    reg [5:0]  wr_thread;
    reg [7:0]  wr_beat_idx;

    wire [7:0] threads_per_sm   = {4'd0, cur_num_tiles} * TILE_ROWS[7:0];
    wire [7:0] active_threads_m1 = threads_per_sm - 8'd1;
    wire [8:0] total_wr_beats   = {1'b0, threads_per_sm} << 2;  // SM_COUNT = 4
    wire [8:0] total_wr_beats_m1 = total_wr_beats - 9'd1;

    assign cluster_busy = (top_state != TOP_IDLE);
    assign axi_rready   = (top_state == TOP_EXEC) && (dma_state == DMA_R);

    // SRAM read for active compute bank
    wire [AXI_RDATA_BITS-1:0] cur_sram_beat = cmp_bank ? sram_bank1[cmp_beat] : sram_bank0[cmp_beat];
    wire [ACT_BITS-1:0]       cur_act_lo    = cur_sram_beat[SM_COUNT*SM_W_BITS +: ACT_BITS];
    wire [ACT_BITS-1:0]       cur_act_hi    = cur_sram_beat[SM_COUNT*SM_W_BITS + ACT_BITS +: ACT_BITS];
    wire [ACT_BITS-1:0]       cur_act_vec   = (!cur_mode_int4 && cmp_tern_half) ? cur_act_hi : cur_act_lo;

    wire mac_valid_w = (top_state == TOP_EXEC) && (cmp_state == CMP_STREAM);

    // ---------------------------------------------------------------- 4x Hybrid SM v2 Array
    wire [SM_COUNT-1:0]     sm_xfer_busy;
    wire [SM_COUNT-1:0]     sm_eml_busy;
    wire [SM_COUNT-1:0]     sm_eml_done;
    wire [31:0]             sm_mac_ops  [0:SM_COUNT-1];
    wire [COMPLEX_BITS-1:0] sm_rdata    [0:SM_COUNT-1];

    wire writing_dram = (top_state == TOP_WR_DATA);
    wire [5:0] rf_thread_sel = writing_dram ? wr_thread   : rf_const_thread;
    wire [4:0] rf_slot_sel   = writing_dram ? cur_out_slot : rf_const_slot;

    genvar s;
    generate
        for (s = 0; s < SM_COUNT; s = s + 1) begin : gen_sm
            wire [SM_W_BITS-1:0] sm_weights = cur_sram_beat[s * SM_W_BITS +: SM_W_BITS];
            hybrid_sm_v2 #(
                .TILE_ROWS(TILE_ROWS),
                .TILE_COLS(TILE_COLS),
                .LANES(LANES_PER_SM),
                .REAL_LANES(REAL_LANES),
                .WARP_THREADS(WARP_THREADS),
                .SLOTS(SLOTS)
            ) sm_inst (
                .clock(clock),
                .reset(reset),
                .mac_clear(mac_clear_r),
                .mac_valid(mac_valid_w),
                .mac_mode_int4(cur_mode_int4),
                .mac_tern_half_sel(cmp_tern_half),
                .mac_act_vec(cur_act_vec),
                .mac_weights_in(sm_weights),
                .mac_ops_count(sm_mac_ops[s]),
                .xfer_start(xfer_start_r),
                .xfer_thread_base({cmp_tile[1:0], 4'd0}),
                .xfer_slot(cur_in_slot),
                .xfer_exp_shift(cur_exp_shift),
                .xfer_busy(sm_xfer_busy[s]),
                .eml_start(eml_start_r),
                .eml_start_pc(cur_eml_start_pc),
                .eml_active_threads_minus1(active_threads_m1),
                .imem_we(imem_we),
                .imem_addr(imem_addr),
                .imem_wdata(imem_wdata),
                .uni_we(uni_we),
                .uni_addr(uni_addr),
                .uni_wdata(uni_wdata),
                .rf_host_we(!cluster_busy && rf_const_we),
                .rf_host_thread(rf_thread_sel),
                .rf_host_slot(rf_slot_sel),
                .rf_host_wdata(rf_const_wdata),
                .rf_host_rdata(sm_rdata[s]),
                .eml_busy(sm_eml_busy[s]),
                .eml_done(sm_eml_done[s]),
                .eml_cycle_count()
            );
        end
    endgenerate

    assign total_mac_ops = sm_mac_ops[0] + sm_mac_ops[1] + sm_mac_ops[2] + sm_mac_ops[3];

    // AXI4 Write channel outputs
    assign axi_wvalid = (top_state == TOP_WR_DATA);
    assign axi_wdata  = {{(AXI_WDATA_BITS - COMPLEX_BITS){1'b0}}, sm_rdata[wr_sm]};
    assign axi_wlast  = (top_state == TOP_WR_DATA) && ({1'b0, wr_beat_idx} == (total_wr_beats - 9'd1));
    assign axi_bready = (top_state == TOP_WR_RESP);

    // Ping-pong bank flag update wires (independent set/clear prevents bank races)
    wire dma_finishing_beat = (top_state == TOP_EXEC) && (dma_state == DMA_R) && axi_rvalid && axi_rready;
    wire dma_tile_done      = dma_finishing_beat && axi_rlast;
    wire cmp_beat_last      = (cmp_beat == (cur_beats_tile - 6'd1));
    wire cmp_phase_last     = cur_mode_int4 ? 1'b1 : cmp_tern_half;
    wire cmp_tile_mac_done  = (top_state == TOP_EXEC) && (cmp_state == CMP_STREAM) && cmp_beat_last && cmp_phase_last;

    wire set_b0 = dma_tile_done && !dma_bank;
    wire set_b1 = dma_tile_done &&  dma_bank;
    wire clr_b0 = cmp_tile_mac_done && !cmp_bank;
    wire clr_b1 = cmp_tile_mac_done &&  cmp_bank;

    // ---------------------------------------------------------------- Main Sequencer & Concurrent DMA/Compute
    always @(posedge clock) begin
        if (reset) begin
            top_state      <= TOP_IDLE;
            dma_state      <= DMA_IDLE;
            cmp_state      <= CMP_WAIT_BANK;
            cmd_idx        <= 4'd0;
            num_cmds_q     <= 4'd0;
            bank_full      <= 2'b00;
            dma_tile       <= 4'd0;
            dma_bank       <= 1'b0;
            dma_beat       <= 6'd0;
            dma_addr       <= 32'd0;
            cmp_tile       <= 4'd0;
            cmp_bank       <= 1'b0;
            cmp_beat       <= 6'd0;
            cmp_tern_half  <= 1'b0;
            mac_clear_r    <= 1'b0;
            xfer_start_r   <= 1'b0;
            eml_start_r    <= 1'b0;
            axi_arvalid    <= 1'b0;
            axi_araddr     <= 32'd0;
            axi_arlen      <= 8'd0;
            axi_awvalid    <= 1'b0;
            axi_awaddr     <= 32'd0;
            axi_awlen      <= 8'd0;
            wr_sm          <= 2'd0;
            wr_thread      <= 6'd0;
            wr_beat_idx    <= 8'd0;
            cluster_done   <= 1'b0;
            cluster_cycles <= 32'd0;
            overlap_cycles <= 32'd0;
        end else begin
            mac_clear_r  <= 1'b0;
            xfer_start_r <= 1'b0;
            eml_start_r  <= 1'b0;
            cluster_done <= 1'b0;

            if (top_state != TOP_IDLE) begin
                cluster_cycles <= cluster_cycles + 32'd1;
            end

            // Track live ping-pong DMA + compute concurrency
            if ((top_state == TOP_EXEC) && (dma_state == DMA_R) &&
                (cmp_state == CMP_STREAM || cmp_state == CMP_XFER)) begin
                overlap_cycles <= overlap_cycles + 32'd1;
            end

            // SRAM writes on AXI Read beats
            if (dma_finishing_beat) begin
                if (!dma_bank) sram_bank0[dma_beat] <= axi_rdata;
                else           sram_bank1[dma_beat] <= axi_rdata;
            end

            // Update ping-pong bank occupancy flags
            if (set_b0)      bank_full[0] <= 1'b1;
            else if (clr_b0) bank_full[0] <= 1'b0;
            if (set_b1)      bank_full[1] <= 1'b1;
            else if (clr_b1) bank_full[1] <= 1'b0;

            case (top_state)
                TOP_IDLE: begin
                    if (cluster_start && cfg_num_cmds != 4'd0) begin
                        cmd_idx        <= 4'd0;
                        num_cmds_q     <= cfg_num_cmds;
                        cluster_cycles <= 32'd0;
                        overlap_cycles <= 32'd0;
                        bank_full      <= 2'b00;
                        dma_state      <= DMA_IDLE;
                        dma_tile       <= 4'd0;
                        dma_bank       <= 1'b0;
                        dma_beat       <= 6'd0;
                        dma_addr       <= cmd_mem[4'd0][31:0];
                        cmp_state      <= CMP_WAIT_BANK;
                        cmp_tile       <= 4'd0;
                        cmp_bank       <= 1'b0;
                        cmp_beat       <= 6'd0;
                        cmp_tern_half  <= 1'b0;
                        top_state      <= TOP_EXEC;
                    end
                end

                TOP_EXEC: begin
                    // --- Concurrent Engine A: AXI4 Read Prefetch into Ping-Pong SRAM ---
                    case (dma_state)
                        DMA_IDLE: begin
                            if (dma_tile < cur_num_tiles) begin
                                if (!bank_full[dma_bank]) begin
                                    axi_arvalid <= 1'b1;
                                    axi_araddr  <= dma_addr;
                                    axi_arlen   <= {2'd0, cur_beats_tile} - 8'd1;
                                    dma_beat    <= 6'd0;
                                    dma_state   <= DMA_AR;
                                end
                            end else begin
                                dma_state <= DMA_DONE;
                            end
                        end
                        DMA_AR: begin
                            if (axi_arvalid && axi_arready) begin
                                axi_arvalid <= 1'b0;
                                dma_state   <= DMA_R;
                            end
                        end
                        DMA_R: begin
                            if (axi_rvalid && axi_rready) begin
                                if (axi_rlast) begin
                                    dma_tile  <= dma_tile + 4'd1;
                                    dma_bank  <= ~dma_bank;
                                    dma_addr  <= dma_addr + {26'd0, cur_beats_tile};
                                    dma_state <= DMA_IDLE;
                                end else begin
                                    dma_beat  <= dma_beat + 6'd1;
                                end
                            end
                        end
                        DMA_DONE: begin
                            // All tiles for this command fetched.
                        end
                    endcase

                    // --- Concurrent Engine B: SM 2D MAC Array + int24->e11m23 Bridge ---
                    case (cmp_state)
                        CMP_WAIT_BANK: begin
                            if (cmp_tile < cur_num_tiles) begin
                                if (bank_full[cmp_bank]) begin
                                    mac_clear_r   <= 1'b1;
                                    cmp_beat      <= 6'd0;
                                    cmp_tern_half <= 1'b0;
                                    cmp_state     <= CMP_CLR_MAC;
                                end
                            end else begin
                                cmp_state <= CMP_DONE;
                            end
                        end
                        CMP_CLR_MAC: begin
                            cmp_state <= CMP_STREAM;
                        end
                        CMP_STREAM: begin
                            if (cmp_beat_last && cmp_phase_last) begin
                                xfer_start_r <= 1'b1;
                                cmp_state    <= CMP_XFER;
                            end else if (!cur_mode_int4 && !cmp_tern_half) begin
                                // Second ternary half of the same SRAM beat (2x weight density)
                                cmp_tern_half <= 1'b1;
                            end else begin
                                cmp_tern_half <= 1'b0;
                                cmp_beat      <= cmp_beat + 6'd1;
                            end
                        end
                        CMP_XFER: begin
                            if (!xfer_start_r && (sm_xfer_busy == {SM_COUNT{1'b0}})) begin
                                cmp_tile <= cmp_tile + 4'd1;
                                cmp_bank <= ~cmp_bank;
                                cmp_state <= CMP_WAIT_BANK;
                            end
                        end
                        CMP_DONE: begin
                            // All tiles computed and transferred to SM warp RFs.
                        end
                        default: cmp_state <= CMP_WAIT_BANK;
                    endcase

                    // Transition to EML (or directly to AXI writeback if linear-only) once both engines finish
                    if ((dma_state == DMA_DONE) && (cmp_state == CMP_DONE)) begin
                        if (cur_run_eml) begin
                            eml_start_r <= 1'b1;
                            top_state   <= TOP_EML;
                        end else begin
                            axi_awvalid <= 1'b1;
                            axi_awaddr  <= cur_dst_addr;
                            axi_awlen   <= total_wr_beats_m1[7:0];
                            wr_sm       <= 2'd0;
                            wr_thread   <= 6'd0;
                            wr_beat_idx <= 8'd0;
                            top_state   <= TOP_WR_AW;
                        end
                    end
                end

                TOP_EML: begin
                    if (!eml_start_r && (&sm_eml_done)) begin
                        axi_awvalid <= 1'b1;
                        axi_awaddr  <= cur_dst_addr;
                        axi_awlen   <= total_wr_beats_m1[7:0];
                        wr_sm       <= 2'd0;
                        wr_thread   <= 6'd0;
                        wr_beat_idx <= 8'd0;
                        top_state   <= TOP_WR_AW;
                    end
                end

                TOP_WR_AW: begin
                    if (axi_awvalid && axi_awready) begin
                        axi_awvalid <= 1'b0;
                        top_state   <= TOP_WR_DATA;
                    end
                end

                TOP_WR_DATA: begin
                    if (axi_wvalid && axi_wready) begin
                        if (axi_wlast) begin
                            top_state <= TOP_WR_RESP;
                        end else begin
                            wr_beat_idx <= wr_beat_idx + 8'd1;
                            if ({2'd0, wr_thread} == active_threads_m1) begin
                                wr_thread <= 6'd0;
                                wr_sm     <= wr_sm + 2'd1;
                            end else begin
                                wr_thread <= wr_thread + 6'd1;
                            end
                        end
                    end
                end

                TOP_WR_RESP: begin
                    if (axi_bvalid && axi_bready) begin
                        if ((cmd_idx + 4'd1) == num_cmds_q) begin
                            top_state    <= TOP_IDLE;
                            cluster_done <= 1'b1;
                        end else begin
                            cmd_idx       <= cmd_idx + 4'd1;
                            bank_full     <= 2'b00;
                            dma_state     <= DMA_IDLE;
                            dma_tile      <= 4'd0;
                            dma_bank      <= 1'b0;
                            dma_beat      <= 6'd0;
                            dma_addr      <= cmd_mem[cmd_idx + 4'd1][31:0];
                            cmp_state     <= CMP_WAIT_BANK;
                            cmp_tile      <= 4'd0;
                            cmp_bank      <= 1'b0;
                            cmp_beat      <= 6'd0;
                            cmp_tern_half <= 1'b0;
                            top_state     <= TOP_EXEC;
                        end
                    end
                end

                default: top_state <= TOP_IDLE;
            endcase
        end
    end
endmodule
