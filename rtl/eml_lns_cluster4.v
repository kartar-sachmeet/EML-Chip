// M2/M6 Tradeoff Architecture: 4-Lane Shared-LUT LNS16 Cluster (`eml_lns_cluster4.v`).
//
// Evaluates GPT + Claude's M2 LUT-sharing question directly in synthesizable RTL:
//   - 4 LNS16 FMAC lanes share ONE single 11.03-kbit bipartite LUT (`2.76 kbit/lane` = 95x smaller
//     than the original 262 kbit ROM!) plus ONE shared `bf16_lns16_conv` converter (5.125 kbit).
//   - Round-robin 4-phase arbiter grants the shared LUT to 1 lane per clock cycle (`grant = phase`),
//     allowing direct Yosys area vs throughput-contention comparison against 4 private `eml_lns_unit`
//     lanes (`4 x 11.03 = 44.1 kbit`, `4.0 FMAC/cyc` vs `11.03 kbit`, `1.0 FMAC/cyc` shared).
module eml_lns_cluster4 #(
    parameter ADD_T0_FILE    = "build/lns/add_t0.hex",
    parameter ADD_T1_FILE    = "build/lns/add_t1.hex",
    parameter SUB_Z0_FILE    = "build/lns/sub_z0.hex",
    parameter SUB_Z1_T0_FILE = "build/lns/sub_z1_t0.hex",
    parameter SUB_Z1_T1_FILE = "build/lns/sub_z1_t1.hex",
    parameter SUB_Z2_T0_FILE = "build/lns/sub_z2_t0.hex",
    parameter SUB_Z2_T1_FILE = "build/lns/sub_z2_t1.hex",
    parameter BF16_TO_LNS_FILE = "build/lns/bf16_to_lns.hex",
    parameter LNS_TO_BF16_FILE = "build/lns/lns_to_bf16.hex"
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [3:0]  lane_req,       // per-lane FMAC request
    input  wire [63:0] lane_a_vec,     // 4 x 16b LNS16 operands a
    input  wire [63:0] lane_b_vec,     // 4 x 16b LNS16 operands b
    input  wire [63:0] lane_c_vec,     // 4 x 16b LNS16 accumulators c
    output wire [3:0]  lane_grant,     // which lane entered the shared LUT this cycle
    output reg  [3:0]  lane_done,      // per-lane completion pulse
    output reg  [63:0] lane_res_vec,   // per-lane 16b output
    // Shared bf16 <-> LNS16 boundary converter port
    input  wire        conv_valid_in,
    input  wire        conv_dir_l2b,
    input  wire [15:0] conv_word_in,
    output wire        conv_valid_out,
    output wire [15:0] conv_word_out
);
    // Rotating 2-bit arbiter (0 -> 1 -> 2 -> 3)
    reg [1:0] rr_ptr;
    wire [1:0] sel = lane_req[rr_ptr]       ? rr_ptr
                   : lane_req[rr_ptr + 2'd1] ? (rr_ptr + 2'd1)
                   : lane_req[rr_ptr + 2'd2] ? (rr_ptr + 2'd2)
                   : (rr_ptr + 2'd3);
    wire any_req = |lane_req;
    assign lane_grant = any_req ? (4'b0001 << sel) : 4'b0000;

    wire [15:0] sel_a = lane_a_vec[sel*16 +: 16];
    wire [15:0] sel_b = lane_b_vec[sel*16 +: 16];
    wire [15:0] sel_c = lane_c_vec[sel*16 +: 16];

    // Tag pipeline matching `eml_lns_unit`'s 3 registered stages
    reg [1:0] tag_s1, tag_s2, tag_s3;
    wire      u_done;
    wire [15:0] u_res;

    eml_lns_unit #(
        .ADD_T0_FILE(ADD_T0_FILE), .ADD_T1_FILE(ADD_T1_FILE),
        .SUB_Z0_FILE(SUB_Z0_FILE), .SUB_Z1_T0_FILE(SUB_Z1_T0_FILE),
        .SUB_Z1_T1_FILE(SUB_Z1_T1_FILE), .SUB_Z2_T0_FILE(SUB_Z2_T0_FILE),
        .SUB_Z2_T1_FILE(SUB_Z2_T1_FILE)
    ) u_shared_lns (
        .clk(clk), .rst_n(rst_n),
        .start(any_req), .op_mode(3'b100), // FMAC
        .a_word(sel_a), .b_word(sel_b), .c_word(sel_c),
        .done(u_done), .result(u_res), .busy()
    );

    bf16_lns16_conv #(
        .BF16_TO_LNS_FILE(BF16_TO_LNS_FILE),
        .LNS_TO_BF16_FILE(LNS_TO_BF16_FILE)
    ) u_shared_conv (
        .clk(clk), .rst_n(rst_n),
        .valid_in(conv_valid_in), .dir_lns_to_bf16(conv_dir_l2b),
        .word_in(conv_word_in), .valid_out(conv_valid_out), .word_out(conv_word_out)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rr_ptr       <= 2'd0;
            tag_s1       <= 2'd0;
            tag_s2       <= 2'd0;
            tag_s3       <= 2'd0;
            lane_done    <= 4'd0;
            lane_res_vec <= 64'd0;
        end else begin
            if (any_req) rr_ptr <= sel + 2'd1;
            tag_s1 <= sel;
            tag_s2 <= tag_s1;
            tag_s3 <= tag_s2;
            lane_done <= u_done ? (4'b0001 << tag_s3) : 4'b0000;
            if (u_done) begin
                lane_res_vec[tag_s3*16 +: 16] <= u_res;
            end
        end
    end
endmodule
