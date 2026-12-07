// Unified Multiplierless 16-bit EML + Bipartite LNS16 Fused-MAC Lane (`eml_lns_unit.v`).
//
// Upgrades v1 by:
//   1. Shrinking per-lane LNS16 lookup storage by 23.7x: from 262.14 kbit down to 11.04 kbit
//      using symmetric bipartite ROMs (`add_t0/t1`, `sub_z0`, `sub_z1_t0/t1`, `sub_z2_t0/t1`).
//   2. Adding Single-Cycle Fused-MAC (`op_mode = 3'b100`: `c + a * b`) so a full LNS16 MAC
//      issues in 1 clock cycle (doubling LNS MAC throughput from 0.5 to 1.0 MAC/cycle/lane).
//
// Supported modes (0 multipliers across ALL 5 modes):
//   3'b000: `bf16` EML(a, b) = exp(a) - ln(b)      (GF180-verified `eml_unit`)
//   3'b001: `LNS16` Multiply (a * b)               (1 XOR + 15-bit integer add)
//   3'b010: `LNS16` Add / logaddexp-logsubexp      (bipartite 11.04 kbit LUT)
//   3'b011: `LNS16` Subtract (a - b)               (LNS16 Add with flipped sign of b)
//   3'b100: `LNS16` Fused-MAC (c + a * b)          (15b add -> bipartite logaddexp/logsubexp)
//
// Pipeline latency: 3 registered pipeline stages + combinational output stage (`done` asserts
// 3 clock edges after `start`, result is valid combinationally while `done` is high — identical
// to `rtl/eml_unit.v`). Bit-exact with `model/eml_model.py` and `model/lns_model.py`.
module eml_lns_unit #(
    parameter ADD_T0_FILE    = "build/lns/add_t0.hex",
    parameter ADD_T1_FILE    = "build/lns/add_t1.hex",
    parameter SUB_Z0_FILE    = "build/lns/sub_z0.hex",
    parameter SUB_Z1_T0_FILE = "build/lns/sub_z1_t0.hex",
    parameter SUB_Z1_T1_FILE = "build/lns/sub_z1_t1.hex",
    parameter SUB_Z2_T0_FILE = "build/lns/sub_z2_t0.hex",
    parameter SUB_Z2_T1_FILE = "build/lns/sub_z2_t1.hex"
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [2:0]  op_mode,   // 000: EML, 001: MUL, 010: ADD, 011: SUB, 100: FMAC (c + a*b)
    input  wire [15:0] a_word,
    input  wire [15:0] b_word,
    input  wire [15:0] c_word,    // accumulator operand for FMAC (mode 3'b100)
    output wire        done,
    output wire [15:0] result,
    output wire        busy
);
    localparam signed [15:0] LNS_ZERO_U = -16'sd16384;
    localparam signed [15:0] LNS_U_MAX  =  16'sd16383;
    localparam [15:0]        LNS_ZERO_W =  16'h4000;
    localparam [15:0]        MAX_DELTA  =  16'd5632;

    // ------------------------------------------------------------------ 1. Proven bf16 EML path
    wire        eml_done;
    wire [15:0] eml_result;
    wire        eml_busy;
    wire        is_eml_in = start && (op_mode == 3'b000);

    eml_unit u_eml (
        .clk(clk),
        .rst_n(rst_n),
        .start(is_eml_in),
        .x_word(a_word),
        .y_word(b_word),
        .done(eml_done),
        .result(eml_result),
        .busy(eml_busy)
    );

    // ------------------------------------------------------------------ 2. Compressed 11.04 kbit Bipartite ROMs
    reg [9:0]         add_t0    [0:255];
    reg signed [4:0]  add_t1    [0:511];
    reg [12:0]        sub_z0    [0:255];
    reg [10:0]        sub_z1_t0 [0:127];
    reg signed [4:0]  sub_z1_t1 [0:127];
    reg [8:0]         sub_z2_t0 [0:255];
    reg signed [4:0]  sub_z2_t1 [0:511];

    initial begin
        $readmemh(ADD_T0_FILE, add_t0);
        $readmemh(ADD_T1_FILE, add_t1);
        $readmemh(SUB_Z0_FILE, sub_z0);
        $readmemh(SUB_Z1_T0_FILE, sub_z1_t0);
        $readmemh(SUB_Z1_T1_FILE, sub_z1_t1);
        $readmemh(SUB_Z2_T0_FILE, sub_z2_t0);
        $readmemh(SUB_Z2_T1_FILE, sub_z2_t1);
    end

    // ------------------------------------------------------------------ Stage 1: LNS16 Multiply + Add Operand Prep
    wire        sa_in = a_word[15];
    wire signed [15:0] ua_in = {a_word[14], a_word[14:0]};
    wire        sb_in = b_word[15];
    wire signed [15:0] ub_in = {b_word[14], b_word[14:0]};
    wire        a_in_zero = (ua_in <= LNS_ZERO_U);
    wire        b_in_zero = (ub_in <= LNS_ZERO_U);

    wire signed [16:0] mul_sum = $signed({ua_in[15], ua_in}) + $signed({ub_in[15], ub_in});
    wire [15:0] mul_packed = (a_in_zero || b_in_zero || mul_sum <= LNS_ZERO_U) ? LNS_ZERO_W
                           : (mul_sum > LNS_U_MAX) ? {sa_in ^ sb_in, LNS_U_MAX[14:0]}
                           : {sa_in ^ sb_in, mul_sum[14:0]};

    // Select inputs to the logaddexp / logsubexp unit:
    //   FMAC (mode 3'b100): op0 = c_word, op1 = mul_packed
    //   ADD/SUB           : op0 = a_word, op1 = b_word (with sign flipped for SUB)
    wire is_fmac = (op_mode == 3'b100);
    wire is_sub  = (op_mode == 3'b011);

    wire [15:0] op0_word = is_fmac ? c_word     : a_word;
    wire [15:0] op1_raw  = is_fmac ? mul_packed : b_word;

    wire        s0 = op0_word[15];
    wire signed [15:0] u0 = {op0_word[14], op0_word[14:0]};
    wire        s1_raw = op1_raw[15];
    wire signed [15:0] u1 = {op1_raw[14], op1_raw[14:0]};
    wire        op0_zero = (u0 <= LNS_ZERO_U);
    wire        op1_zero = (u1 <= LNS_ZERO_U);
    wire        s1 = (is_sub && !op1_zero) ? ~s1_raw : s1_raw;

    wire        u0_ge_u1 = (u0 >= u1);
    wire        s_hi     = u0_ge_u1 ? s0 : s1;
    wire signed [15:0] u_hi = u0_ge_u1 ? u0 : u1;
    wire [15:0] delta_full = u0_ge_u1 ? (u0 - u1) : (u1 - u0);
    wire        in_lut = (delta_full <= MAX_DELTA);
    wire [12:0] d = in_lut ? delta_full[12:0] : 13'd0;

    // Zone decode & bipartite addresses (zero multipliers, pure bit slices!)
    wire        is_z0 = (d < 13'd256);
    wire        is_z1 = (!is_z0) && (d < 13'd1024);
    wire [9:0]  off1  = d[9:0] - 10'd256;
    wire [12:0] off2  = d - 13'd1024;

    wire [7:0]  add_t0_idx = d[12:5];
    wire [8:0]  add_t1_idx = {d[12:8], d[4:1]};
    wire [6:0]  z1_t0_idx  = off1[9:3];
    wire [6:0]  z1_t1_idx  = {off1[9:6], off1[2:0]};
    wire [7:0]  z2_t0_idx  = off2[12:5];
    wire [8:0]  z2_t1_idx  = {off2[12:8], off2[4:1]};

    reg        l1_valid, l1_is_mul, l1_same_sign, l1_in_lut, l1_op0_zero, l1_op1_zero, l1_exact_cancel;
    reg        l1_is_z0, l1_is_z1, l1_s_hi;
    reg signed [15:0] l1_u_hi;
    reg [15:0] l1_op0_word, l1_op1_eff, l1_mul_res;
    reg [9:0]        l1_add_t0;
    reg signed [4:0] l1_add_t1;
    reg [12:0]       l1_sub_z0;
    reg [10:0]       l1_sub_z1_t0;
    reg signed [4:0] l1_sub_z1_t1;
    reg [8:0]        l1_sub_z2_t0;
    reg signed [4:0] l1_sub_z2_t1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l1_valid <= 1'b0;
        end else begin
            l1_valid <= start && (op_mode != 3'b000);
        end
    end

    always @(posedge clk) begin
        l1_is_mul       <= (op_mode == 3'b001);
        l1_same_sign    <= (s0 == s1);
        l1_in_lut       <= in_lut;
        l1_op0_zero     <= op0_zero;
        l1_op1_zero     <= op1_zero;
        l1_exact_cancel <= (s0 != s1) && (delta_full == 16'd0);
        l1_is_z0        <= is_z0;
        l1_is_z1        <= is_z1;
        l1_s_hi         <= s_hi;
        l1_u_hi         <= u_hi;
        l1_op0_word     <= op0_word;
        l1_op1_eff      <= op1_zero ? LNS_ZERO_W : {s1, op1_raw[14:0]};
        l1_mul_res      <= mul_packed;

        l1_add_t0       <= add_t0[add_t0_idx];
        l1_add_t1       <= add_t1[add_t1_idx];
        l1_sub_z0       <= sub_z0[d[7:0]];
        l1_sub_z1_t0    <= sub_z1_t0[z1_t0_idx];
        l1_sub_z1_t1    <= sub_z1_t1[z1_t1_idx];
        l1_sub_z2_t0    <= sub_z2_t0[z2_t0_idx];
        l1_sub_z2_t1    <= sub_z2_t1[z2_t1_idx];
    end

    // ------------------------------------------------------------------ Stage 2: Unbiased RNE Bipartite Recombination + Saturate
    wire signed [12:0] add_v2  = $signed({3'b000, l1_add_t0}) + {{8{l1_add_t1[4]}}, l1_add_t1};
    wire signed [12:0] add_rnd = (add_v2 + {{12{1'b0}}, add_v2[1]}) >>> 1;
    wire [15:0] eff_add_corr   = (!l1_in_lut || add_rnd < 0) ? 16'd0 : {4'd0, add_rnd[11:0]};

    wire signed [13:0] sub_z1_v2  = $signed({3'b000, l1_sub_z1_t0}) + {{9{l1_sub_z1_t1[4]}}, l1_sub_z1_t1};
    wire signed [13:0] sub_z1_rnd = (sub_z1_v2 + {{13{1'b0}}, sub_z1_v2[1]}) >>> 1;
    wire [15:0] sub_z1_corr       = (sub_z1_rnd < 0) ? 16'd0 : {3'd0, sub_z1_rnd[12:0]};

    wire signed [11:0] sub_z2_v2  = $signed({3'b000, l1_sub_z2_t0}) + {{7{l1_sub_z2_t1[4]}}, l1_sub_z2_t1};
    wire signed [11:0] sub_z2_rnd = (sub_z2_v2 + {{11{1'b0}}, sub_z2_v2[1]}) >>> 1;
    wire [15:0] sub_z2_corr       = (sub_z2_rnd < 0) ? 16'd0 : {5'd0, sub_z2_rnd[10:0]};

    wire [15:0] eff_sub_corr = !l1_in_lut ? 16'd0
                             : l1_is_z0   ? {3'd0, l1_sub_z0}
                             : l1_is_z1   ? sub_z1_corr
                             : sub_z2_corr;

    wire signed [16:0] u_same = $signed({l1_u_hi[15], l1_u_hi}) + $signed({1'b0, eff_add_corr});
    wire signed [16:0] u_diff = $signed({l1_u_hi[15], l1_u_hi}) - $signed({1'b0, eff_sub_corr});

    wire [15:0] add_same_packed = (u_same <= LNS_ZERO_U) ? LNS_ZERO_W
                                : (u_same > LNS_U_MAX)   ? {l1_s_hi, LNS_U_MAX[14:0]}
                                : {l1_s_hi, u_same[14:0]};
    wire [15:0] add_diff_packed = (l1_exact_cancel || u_diff <= LNS_ZERO_U) ? LNS_ZERO_W
                                : (u_diff > LNS_U_MAX) ? {l1_s_hi, LNS_U_MAX[14:0]}
                                : {l1_s_hi, u_diff[14:0]};

    wire [15:0] lns_add_res = l1_op0_zero ? l1_op1_eff
                            : l1_op1_zero ? l1_op0_word
                            : l1_same_sign ? add_same_packed
                            : add_diff_packed;

    wire [15:0] l2_next_res = l1_is_mul ? l1_mul_res : lns_add_res;

    // Stage 2 -> Stage 3 alignment registers (matching `eml_unit`'s exact 3-register pipeline)
    reg        l2_valid, l3_valid;
    reg [15:0] l2_res, l3_res;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            l2_valid <= 1'b0;
            l3_valid <= 1'b0;
        end else begin
            l2_valid <= l1_valid;
            l3_valid <= l2_valid;
        end
    end

    always @(posedge clk) begin
        l2_res <= l2_next_res;
        l3_res <= l2_res;
    end

    assign done   = eml_done || l3_valid;
    assign result = l3_valid ? l3_res : eml_result;
    assign busy   = eml_busy || l1_valid || l2_valid || l3_valid;
endmodule
