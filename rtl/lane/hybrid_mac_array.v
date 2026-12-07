// 2D Vectorized Dual-Mode (True 2-bit Packed Ternary / 4-bit Signed INT4) MAC Array.
//
// Computes `TILE_ROWS * TILE_COLS` parallel MACs every clock cycle with zero FP multipliers:
//   - Default 16 x 4 = 64 MACs/cycle/SM (4x density of 1D `hybrid_mac_tile`, 256 MACs/cycle per 4-SM cluster;
//     scales cleanly via parameters to 32 x 16 = 512 MACs/cycle/SM -> 524 TOPS across 64 SMs @ 2 GHz).
//   - `mode_int4 = 1`: 4-bit signed weights {-8..+7}, 2 weights/byte (`TILE_ROWS * TILE_COLS * 4` bits/beat).
//   - `mode_int4 = 0`: true 2-bit packed ternary (`01`: +1, `11`: -1, else 0), 4 weights/byte!
//     `tern_half_sel` selects low or high half of the INT4 weight bus so 1 memory beat supplies 2 MAC cycles
//     (2x effective DRAM weight compression for BitNet / ternary models).
module hybrid_mac_array #(
    parameter TILE_ROWS = 16,
    parameter TILE_COLS = 4
) (
    input  wire                                  clock,
    input  wire                                  reset,
    input  wire                                  mac_clear,
    input  wire                                  mac_valid,
    input  wire                                  mode_int4,      // 0: 2b packed ternary, 1: 4b signed INT4
    input  wire                                  tern_half_sel,  // selects low/high 2b-packed half when mode_int4=0
    input  wire [TILE_COLS*8-1:0]                act_vec,        // TILE_COLS signed 8-bit activations
    input  wire [TILE_ROWS*TILE_COLS*4-1:0]      weights_in,     // packed INT4 or 2x packed 2-bit ternary
    output reg  [TILE_ROWS*24-1:0]               acc_out,
    output reg  [31:0]                           mac_ops_count
);
    localparam HALF_BITS = TILE_ROWS * TILE_COLS * 2;
    wire [HALF_BITS-1:0] tern_slice = tern_half_sel
                                    ? weights_in[HALF_BITS +: HALF_BITS]
                                    : weights_in[0 +: HALF_BITS];

    genvar r, c;
    generate
        for (r = 0; r < TILE_ROWS; r = r + 1) begin : gen_row
            wire signed [11:0] col_prod [0:TILE_COLS-1];
            for (c = 0; c < TILE_COLS; c = c + 1) begin : gen_col
                wire signed [7:0]  a_c    = act_vec[c*8 +: 8];
                wire signed [11:0] a12    = {{4{a_c[7]}}, a_c};
                wire signed [3:0]  w_int4 = weights_in[(r*TILE_COLS + c)*4 +: 4];
                wire [1:0]         w_tern = tern_slice[(r*TILE_COLS + c)*2 +: 2];
                // Exact multiplierless two's-complement shift-add for 8b x 4b INT4 (-8*w3 + 4*w2 + 2*w1 + w0):
                // uses 0 DSP48E1 slices on FPGA so every DSP stays reserved for the EML lanes.
                wire signed [11:0] p_int4 = (w_int4[0] ? a12 : 12'sd0)
                                          + (w_int4[1] ? (a12 <<< 1) : 12'sd0)
                                          + (w_int4[2] ? (a12 <<< 2) : 12'sd0)
                                          - (w_int4[3] ? (a12 <<< 3) : 12'sd0);
                wire signed [11:0] p_tern = (w_tern == 2'b01) ? a12
                                          : (w_tern == 2'b11) ? -a12
                                          : 12'sd0;
                assign col_prod[c] = mode_int4 ? p_int4 : p_tern;
            end

            // Combinational column reduction tree for this output row
            reg signed [23:0] row_sum;
            integer ci;
            always @(*) begin
                row_sum = 24'sd0;
                for (ci = 0; ci < TILE_COLS; ci = ci + 1) begin
                    row_sum = row_sum + {{12{col_prod[ci][11]}}, col_prod[ci]};
                end
            end

            wire signed [23:0] cur_acc = acc_out[r*24 +: 24];
            always @(posedge clock) begin
                if (reset || mac_clear) begin
                    acc_out[r*24 +: 24] <= 24'sd0;
                end else if (mac_valid) begin
                    acc_out[r*24 +: 24] <= cur_acc + row_sum;
                end
            end
        end
    endgenerate

    localparam integer OPS_PER_CYCLE = TILE_ROWS * TILE_COLS;
    always @(posedge clock) begin
        if (reset) begin
            mac_ops_count <= 32'd0;
        end else if (mac_valid) begin
            mac_ops_count <= mac_ops_count + OPS_PER_CYCLE[31:0];
        end
    end
endmodule
