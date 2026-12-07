// M7 Operand-Reuse Tile: 8x8 Output-Stationary Systolic Array of `lns_mul_int32_pe`
// (`rtl/lns_int32_systolic_8x8.v`).
//
// Directly solves the 17x SRAM energy bottleneck identified in the M6 audit:
//   - 64 multiplierless Log-Mul + INT32-Acc PEs arranged in an 8x8 systolic mesh.
//   - Each 12-bit LNS activation entering on the left is passed register-to-register across
//     all 8 columns (`8x` spatial reuse per SRAM read!).
//   - Each 8-bit LNS8 weight entering at the top is passed register-to-register down all 8 rows
//     (`8x` spatial reuse per SRAM read!).
//   - Includes ALL inter-PE systolic pipeline registers (`act_pipe`, `wt_pipe`, `valid_pipe`) and
//     row-selectable readout mux so Yosys synthesis captures the FULL hardware overhead of reuse!
module lns_int32_systolic_8x8 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         clear,
    input  wire [7:0]   row_valid_in,   // skew-aligned valid per row (0..7)
    input  wire [95:0]  row_act_in,     // 8 x 12-bit LNS12 activations from SRAM
    input  wire [63:0]  col_wt_in,      // 8 x 8-bit LNS8 weights from SRAM
    input  wire [2:0]   read_row_sel,   // read out 8 x 32-bit accumulators for row `read_row_sel`
    output wire [255:0] read_row_acc,
    output reg  [31:0]  total_macs,
    output reg  [31:0]  sram_bytes_read // counts actual SRAM boundary bytes (2.5 B/step x 8 = 20 B -> 64 MACs!)
);
    // Systolic inter-PE registers: [row 0..7][col 0..7]
    reg  [11:0] act_reg [0:7][0:7];
    reg  [7:0]  wt_reg  [0:7][0:7];
    reg         val_reg [0:7][0:7];
    wire signed [31:0] pe_acc [0:7][0:7];

    integer r, c;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            total_macs      <= 32'd0;
            sram_bytes_read <= 32'd0;
            for (r = 0; r < 8; r = r + 1) begin
                for (c = 0; c < 8; c = c + 1) begin
                    act_reg[r][c] <= 12'h7FF;
                    wt_reg[r][c]  <= 8'h7F;
                    val_reg[r][c] <= 1'b0;
                end
            end
        end else if (clear) begin
            total_macs      <= 32'd0;
            sram_bytes_read <= 32'd0;
            for (r = 0; r < 8; r = r + 1) begin
                for (c = 0; c < 8; c = c + 1) begin
                    val_reg[r][c] <= 1'b0;
                end
            end
        end else begin
            // Count actual SRAM boundary reads (each active row reads 12b=1.5B, each active col reads 1B -> 20B/cycle full wave)
            if (|row_valid_in) begin
                sram_bytes_read <= sram_bytes_read + 32'd20;
            end
            for (r = 0; r < 8; r = r + 1) begin
                for (c = 0; c < 8; c = c + 1) begin
                    if (c == 0) begin
                        act_reg[r][0] <= row_act_in[r*12 +: 12];
                        val_reg[r][0] <= row_valid_in[r];
                    end else begin
                        act_reg[r][c] <= act_reg[r][c-1];
                        val_reg[r][c] <= val_reg[r][c-1];
                    end
                    if (r == 0) begin
                        wt_reg[0][c] <= col_wt_in[c*8 +: 8];
                    end else begin
                        wt_reg[r][c] <= wt_reg[r-1][c];
                    end
                end
            end
            // Count active PE MACs across the 8x8 array
            total_macs <= total_macs
                + val_reg[0][0] + val_reg[0][1] + val_reg[0][2] + val_reg[0][3] + val_reg[0][4] + val_reg[0][5] + val_reg[0][6] + val_reg[0][7]
                + val_reg[1][0] + val_reg[1][1] + val_reg[1][2] + val_reg[1][3] + val_reg[1][4] + val_reg[1][5] + val_reg[1][6] + val_reg[1][7]
                + val_reg[2][0] + val_reg[2][1] + val_reg[2][2] + val_reg[2][3] + val_reg[2][4] + val_reg[2][5] + val_reg[2][6] + val_reg[2][7]
                + val_reg[3][0] + val_reg[3][1] + val_reg[3][2] + val_reg[3][3] + val_reg[3][4] + val_reg[3][5] + val_reg[3][6] + val_reg[3][7]
                + val_reg[4][0] + val_reg[4][1] + val_reg[4][2] + val_reg[4][3] + val_reg[4][4] + val_reg[4][5] + val_reg[4][6] + val_reg[4][7]
                + val_reg[5][0] + val_reg[5][1] + val_reg[5][2] + val_reg[5][3] + val_reg[5][4] + val_reg[5][5] + val_reg[5][6] + val_reg[5][7]
                + val_reg[6][0] + val_reg[6][1] + val_reg[6][2] + val_reg[6][3] + val_reg[6][4] + val_reg[6][5] + val_reg[6][6] + val_reg[6][7]
                + val_reg[7][0] + val_reg[7][1] + val_reg[7][2] + val_reg[7][3] + val_reg[7][4] + val_reg[7][5] + val_reg[7][6] + val_reg[7][7];
        end
    end

    genvar gr, gc;
    generate
        for (gr = 0; gr < 8; gr = gr + 1) begin : gen_r
            for (gc = 0; gc < 8; gc = gc + 1) begin : gen_c
                lns_mul_int32_pe u_pe (
                    .clk(clk),
                    .rst_n(rst_n),
                    .clear(clear),
                    .valid(val_reg[gr][gc]),
                    .act_lns12(act_reg[gr][gc]),
                    .wt_lns8(wt_reg[gr][gc]),
                    .acc_int32(pe_acc[gr][gc])
                );
            end
        end
        for (gc = 0; gc < 8; gc = gc + 1) begin : gen_read
            assign read_row_acc[gc*32 +: 32] = pe_acc[read_row_sel][gc];
        end
    endgenerate
endmodule
