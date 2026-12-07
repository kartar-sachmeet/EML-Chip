// Multiplierless Real-Only bfloat16 EML SIMD Array (`eml_bf16_simd.v`).
//
// Instantiates `LANES` (default 16) parallel copies of the GF180-verified, zero-multiplier
// `eml_unit` (4-stage pipeline, 0 DSP48E1 slices) to accelerate workloads where real `exp`/`ln`
// dominates 60-100% of compute:
//   - 3D Gaussian Splatting: `mode = 2'b01` broadcasts `y = 1.0` -> 16x `exp(x_i)` per clock
//   - Audio log-mel / probabilistic log-space: `mode = 2'b10` broadcasts `x = -inf` -> 16x `-ln(y_i)`
//   - EML-native neural layers / general EML: `mode = 2'b00` -> 16x `exp(x_i) - ln(y_i)` per clock
//
// Latency: 4 clock cycles (3 pipeline registers inside `eml_unit` + combinational stage 4).
// Throughput: `LANES` full bfloat16 EML evaluations per clock cycle, zero multipliers.
module eml_bf16_simd #(
    parameter LANES = 16
) (
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   valid_in,
    input  wire [1:0]             mode,       // 00: eml(x, y), 01: exp(x), 10: -ln(y), 11: eml(x, bcast y0)
    input  wire [LANES*16-1:0]    x_vec,
    input  wire [LANES*16-1:0]    y_vec,
    output wire                   valid_out,
    output wire [LANES*16-1:0]    result_vec,
    output wire                   busy
);
    localparam [15:0] BF16_ONE     = 16'h3F80;
    localparam [15:0] BF16_NEG_INF = 16'hFF80;

    wire [LANES-1:0] lane_done;
    wire [LANES-1:0] lane_busy;
    wire [15:0]      y_bcast = y_vec[15:0];

    genvar i;
    generate
        for (i = 0; i < LANES; i = i + 1) begin : gen_lane
            wire [15:0] raw_x = x_vec[i*16 +: 16];
            wire [15:0] raw_y = y_vec[i*16 +: 16];

            wire [15:0] op_x = (mode == 2'b10) ? BF16_NEG_INF : raw_x;
            wire [15:0] op_y = (mode == 2'b01) ? BF16_ONE
                             : (mode == 2'b11) ? y_bcast
                             : raw_y;

            eml_unit u_lane (
                .clk(clk),
                .rst_n(rst_n),
                .start(valid_in),
                .x_word(op_x),
                .y_word(op_y),
                .done(lane_done[i]),
                .result(result_vec[i*16 +: 16]),
                .busy(lane_busy[i])
            );
        end
    endgenerate

    assign valid_out = lane_done[0];
    assign busy      = |lane_busy;
endmodule
