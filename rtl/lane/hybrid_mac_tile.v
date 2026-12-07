// Programmable dual-mode (Ternary 2-bit / INT4 4-bit) streaming linear MAC tile.
// Computes TILE_ROWS parallel dot products at 1 input column per clock with zero FP multipliers.
module hybrid_mac_tile #(
    parameter TILE_ROWS = 16
) (
    input  wire                       clock,
    input  wire                       reset,
    input  wire                       mac_clear,
    input  wire                       mac_valid,
    input  wire                       mode_int4,   // 0: ternary {-1,0,+1}, 1: signed INT4 {-8..+7}
    input  wire signed [7:0]          act_in,
    input  wire [TILE_ROWS*4-1:0]     weights_in,
    output reg  [TILE_ROWS*24-1:0]    acc_out,
    output reg  [31:0]                mac_ops_count
);
    genvar r;
    generate
        for (r = 0; r < TILE_ROWS; r = r + 1) begin : gen_row
            wire signed [3:0]  w_int4 = weights_in[r*4 +: 4];
            wire [1:0]         w_tern = weights_in[r*4 +: 2]; // 01:+1, 11:-1, else 0
            wire signed [11:0] prod_int4 = act_in * w_int4;
            wire signed [11:0] prod_tern = (w_tern == 2'b01) ? {{4{act_in[7]}}, act_in}
                                         : (w_tern == 2'b11) ? -{{4{act_in[7]}}, act_in}
                                         : 12'sd0;
            wire signed [11:0] prod = mode_int4 ? prod_int4 : prod_tern;
            wire signed [23:0] cur_acc = acc_out[r*24 +: 24];

            always @(posedge clock) begin
                if (reset || mac_clear) begin
                    acc_out[r*24 +: 24] <= 24'sd0;
                end else if (mac_valid) begin
                    acc_out[r*24 +: 24] <= cur_acc + {{12{prod[11]}}, prod};
                end
            end
        end
    endgenerate

    always @(posedge clock) begin
        if (reset) begin
            mac_ops_count <= 32'd0;
        end else if (mac_valid) begin
            mac_ops_count <= mac_ops_count + TILE_ROWS[31:0];
        end
    end
endmodule
