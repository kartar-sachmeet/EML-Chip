// FPGA-ready EML-SIMT SoC wrapper (`eml_fpga_soc.v`).
//
// Wraps the 4-lane `eml_multiprocessor` with:
//   1. Simple host command/control interface (UART / AXI-Lite bridgeable):
//      - Write instruction bundles, uniform registers, or thread registers
//      - Start warp execution, poll `busy`/`done`, read `cycle_count` and thread results
//   2. On-chip INT8 -> complex e11m23 shift-weight LUT dequantizer (`deq_lut[0..255]`):
//      - Host/DMA streams 1-byte INT8 weights (4x-8x less DDR3/GDDR6 bandwidth!)
//      - Hardware expands each byte in 1 cycle into its 70-bit complex `Log(e - Log(w))`
//        shift-weight and writes it directly into the warp register file or uniform file.
`include "eml_lane_wide.vh"

module eml_fpga_soc #(
    parameter LANES         = 4,
    parameter WARP_THREADS  = 64,
    parameter SLOTS         = 32,
    parameter UNIFORM_SLOTS = 16,
    parameter IMEM_DEPTH    = 256,
    parameter OP_BITS       = 20,
    parameter BUNDLE_BITS   = LANES * OP_BITS + 1,
    parameter COMPLEX_BITS  = 2 * `PART_BITS
) (
    input  wire                    clock,
    input  wire                    reset,

    // Host AXI-Lite / MMIO style command interface
    input  wire                    cmd_valid,
    input  wire [2:0]              cmd_op,        // 0:IMEM, 1:UNI, 2:RF_RAW, 3:DEQ_LUT, 4:DMA_INT8, 5:START
    input  wire [7:0]              cmd_addr,      // pc / lut_idx / uni_addr / active_threads_minus1
    input  wire [5:0]              cmd_thread,
    input  wire [4:0]              cmd_slot,
    input  wire [BUNDLE_BITS-1:0]  cmd_wdata,     // 81-bit (uses low 70 bits for complex, low 8 for INT8)

    // Host readback
    input  wire [5:0]              rd_thread,
    input  wire [4:0]              rd_slot,
    output wire [COMPLEX_BITS-1:0] rd_data,

    // Status
    output wire                    busy,
    output wire                    done,
    output wire [31:0]             cycle_count,
    output reg  [31:0]             dma_weights_loaded
);
    localparam [2:0] CMD_IMEM     = 3'd0;
    localparam [2:0] CMD_UNI      = 3'd1;
    localparam [2:0] CMD_RF_RAW   = 3'd2;
    localparam [2:0] CMD_DEQ_LUT  = 3'd3;
    localparam [2:0] CMD_DMA_INT8 = 3'd4;
    localparam [2:0] CMD_START    = 3'd5;

    // 256-entry on-chip INT8 -> 70-bit complex e11m23 shift-weight dequantizer LUT
    reg [COMPLEX_BITS-1:0] deq_lut [0:255];

    always @(posedge clock) begin
        if (reset) begin
            dma_weights_loaded <= 32'd0;
        end else begin
            if (cmd_valid && cmd_op == CMD_DEQ_LUT) begin
                deq_lut[cmd_addr] <= cmd_wdata[COMPLEX_BITS-1:0];
            end
            if (cmd_valid && cmd_op == CMD_DMA_INT8 && !busy) begin
                dma_weights_loaded <= dma_weights_loaded + 32'd1;
            end
        end
    end

    wire [7:0]              int8_code   = cmd_wdata[7:0];
    wire [COMPLEX_BITS-1:0] deq_complex = deq_lut[int8_code];

    wire                    imem_we   = cmd_valid && (cmd_op == CMD_IMEM);
    wire                    uni_we    = cmd_valid && (cmd_op == CMD_UNI);
    wire                    rf_we     = cmd_valid && ((cmd_op == CMD_RF_RAW) || (cmd_op == CMD_DMA_INT8));
    wire [COMPLEX_BITS-1:0] rf_wdata  = (cmd_op == CMD_DMA_INT8) ? deq_complex : cmd_wdata[COMPLEX_BITS-1:0];
    wire                    mp_start  = cmd_valid && (cmd_op == CMD_START);

    // Mux thread/slot between write and readback when idle
    wire [5:0] rf_thread_mux = rf_we ? cmd_thread : rd_thread;
    wire [4:0] rf_slot_mux   = rf_we ? cmd_slot   : rd_slot;

    eml_multiprocessor #(
        .LANES(LANES),
        .WARP_THREADS(WARP_THREADS),
        .SLOTS(SLOTS),
        .UNIFORM_SLOTS(UNIFORM_SLOTS),
        .IMEM_DEPTH(IMEM_DEPTH)
    ) core (
        .clock(clock),
        .reset(reset),
        .start(mp_start),
        .start_pc(8'd0),
        .active_threads_minus1(cmd_addr),
        .busy(busy),
        .done(done),
        .cycle_count(cycle_count),
        .imem_we(imem_we),
        .imem_addr(cmd_addr),
        .imem_wdata(cmd_wdata),
        .uni_we(uni_we),
        .uni_addr(cmd_addr[3:0]),
        .uni_wdata(cmd_wdata[COMPLEX_BITS-1:0]),
        .rf_host_we(rf_we),
        .rf_host_thread(rf_thread_mux),
        .rf_host_slot(rf_slot_mux),
        .rf_host_wdata(rf_wdata),
        .rf_host_rdata(rd_data)
    );
endmodule
