// Hybrid Log-Multiply + INT32-Accumulate Processing Element (`lns_mul_int32_pe.v`).
//
// Implements the "Multiply in Log, Accumulate in Plain Integer" redesign:
//   - Operands arrive in block-relative LNS12 / LNS8 (`{sign, u_neg[10:0]}` in unsigned Q4.7 offset
//     below block maximum `2^0`: `value = (-1)^sign * 2^(-u_neg / 128)`, with `u_neg == 11'h7FF` = ZERO).
//     Note: `LNS8` weights simply drive `{wt_lns8[7], wt_lns8[6:0], 4'b0000}` (1b sign + Q3.4 log2)!
//   - Step 1 (Log-Domain Multiply, ZERO multipliers):
//       `p_sign = a_sign ^ w_sign`, `p_uneg = a_uneg + w_uneg` (11-bit unsigned integer add!).
//   - Step 2 (Tiny 128 x 8b = 1.0 kbit `exp2` Unpacker + Shift, ZERO multipliers):
//       Let `u_neg = (k << 7) + f` (`k = p_uneg[11:7]`, `f = p_uneg[6:0]`):
//       `2^(-u_neg/128) = 2^(-k) * 2^(-f/128)` -> look up `EXP2_NEG_LUT[f]` (9-bit `[128..256]`)
//       and right-shift `{sig9, 15'd0} >> k` into 24-bit unsigned fixed-point integer!
//   - Step 3 (1-Cycle Signed INT32 Accumulate):
//       `acc_int32 <= acc_int32 +/- mag24`
//
// Benefits over All-LNS16 (`eml_lns_unit`):
//   1. Eliminates the 11.03-kbit ADD/SUB tables from the MAC path (replaced by 1.0 kbit exp2 table).
//   2. Eliminates `(1+eps) - 1` subtraction cancellation error completely.
//   3. Eliminates sequential K=4,096 accumulation drift completely.
//   4. 1-cycle accumulator loop (1.0 MAC/cycle WITHOUT 4-way interleaving).
module lns_mul_int32_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               valid,
    input  wire [11:0]        act_lns12, // {sign[11], uneg_q4_7[10:0]}; 11'h7FF = zero
    input  wire [7:0]         wt_lns8,   // {sign[7],  uneg_q3_4[6:0]};  7'h7F   = zero
    output reg  signed [31:0] acc_int32
);
    wire        sa    = act_lns12[11];
    wire [10:0] ua    = act_lns12[10:0];
    wire        sw    = wt_lns8[7];
    wire [6:0]  uw7   = wt_lns8[6:0];
    wire [10:0] uw    = {uw7, 4'b0000}; // Q3.4 -> Q4.7 exact wire alignment!

    wire        is_zero = (ua == 11'h7FF) || (uw7 == 7'h7F);
    wire        p_sign  = sa ^ sw;
    wire [11:0] p_uneg  = {1'b0, ua} + {1'b0, uw};
    wire [4:0]  k_shift = p_uneg[11:7]; // 0..31
    wire [6:0]  f_idx   = p_uneg[6:0];  // 0..127

    // 128 x 9-bit combinational ROM: round(256 * 2^(-f / 128)) for f = 0..127 (values 256 down to 182)
    reg [8:0] sig9;
    always @(*) begin
        case (f_idx)
            7'd0:   sig9 = 9'd256; 7'd1:   sig9 = 9'd255; 7'd2:   sig9 = 9'd253; 7'd3:   sig9 = 9'd252;
            7'd4:   sig9 = 9'd251; 7'd5:   sig9 = 9'd249; 7'd6:   sig9 = 9'd248; 7'd7:   sig9 = 9'd246;
            7'd8:   sig9 = 9'd245; 7'd9:   sig9 = 9'd244; 7'd10:  sig9 = 9'd243; 7'd11:  sig9 = 9'd241;
            7'd12:  sig9 = 9'd240; 7'd13:  sig9 = 9'd239; 7'd14:  sig9 = 9'd237; 7'd15:  sig9 = 9'd236;
            7'd16:  sig9 = 9'd235; 7'd17:  sig9 = 9'd234; 7'd18:  sig9 = 9'd232; 7'd19:  sig9 = 9'd231;
            7'd20:  sig9 = 9'd230; 7'd21:  sig9 = 9'd229; 7'd22:  sig9 = 9'd227; 7'd23:  sig9 = 9'd226;
            7'd24:  sig9 = 9'd225; 7'd25:  sig9 = 9'd224; 7'd26:  sig9 = 9'd222; 7'd27:  sig9 = 9'd221;
            7'd28:  sig9 = 9'd220; 7'd29:  sig9 = 9'd219; 7'd30:  sig9 = 9'd218; 7'd31:  sig9 = 9'd216;
            7'd32:  sig9 = 9'd215; 7'd33:  sig9 = 9'd214; 7'd34:  sig9 = 9'd213; 7'd35:  sig9 = 9'd212;
            7'd36:  sig9 = 9'd211; 7'd37:  sig9 = 9'd210; 7'd38:  sig9 = 9'd208; 7'd39:  sig9 = 9'd207;
            7'd40:  sig9 = 9'd206; 7'd41:  sig9 = 9'd205; 7'd42:  sig9 = 9'd204; 7'd43:  sig9 = 9'd203;
            7'd44:  sig9 = 9'd202; 7'd45:  sig9 = 9'd201; 7'd46:  sig9 = 9'd200; 7'd47:  sig9 = 9'd199;
            7'd48:  sig9 = 9'd197; 7'd49:  sig9 = 9'd196; 7'd50:  sig9 = 9'd195; 7'd51:  sig9 = 9'd194;
            7'd52:  sig9 = 9'd193; 7'd53:  sig9 = 9'd192; 7'd54:  sig9 = 9'd191; 7'd55:  sig9 = 9'd190;
            7'd56:  sig9 = 9'd189; 7'd57:  sig9 = 9'd188; 7'd58:  sig9 = 9'd187; 7'd59:  sig9 = 9'd186;
            7'd60:  sig9 = 9'd185; 7'd61:  sig9 = 9'd184; 7'd62:  sig9 = 9'd183; 7'd63:  sig9 = 9'd182;
            7'd64:  sig9 = 9'd181; 7'd65:  sig9 = 9'd180; 7'd66:  sig9 = 9'd179; 7'd67:  sig9 = 9'd178;
            7'd68:  sig9 = 9'd177; 7'd69:  sig9 = 9'd176; 7'd70:  sig9 = 9'd175; 7'd71:  sig9 = 9'd174;
            7'd72:  sig9 = 9'd173; 7'd73:  sig9 = 9'd172; 7'd74:  sig9 = 9'd171; 7'd75:  sig9 = 9'd171;
            7'd76:  sig9 = 9'd170; 7'd77:  sig9 = 9'd169; 7'd78:  sig9 = 9'd168; 7'd79:  sig9 = 9'd167;
            7'd80:  sig9 = 9'd166; 7'd81:  sig9 = 9'd165; 7'd82:  sig9 = 9'd164; 7'd83:  sig9 = 9'd163;
            7'd84:  sig9 = 9'd162; 7'd85:  sig9 = 9'd162; 7'd86:  sig9 = 9'd161; 7'd87:  sig9 = 9'd160;
            7'd88:  sig9 = 9'd159; 7'd89:  sig9 = 9'd158; 7'd90:  sig9 = 9'd157; 7'd91:  sig9 = 9'd156;
            7'd92:  sig9 = 9'd156; 7'd93:  sig9 = 9'd155; 7'd94:  sig9 = 9'd154; 7'd95:  sig9 = 9'd153;
            7'd96:  sig9 = 9'd152; 7'd97:  sig9 = 9'd151; 7'd98:  sig9 = 9'd151; 7'd99:  sig9 = 9'd150;
            7'd100: sig9 = 9'd149; 7'd101: sig9 = 9'd148; 7'd102: sig9 = 9'd147; 7'd103: sig9 = 9'd147;
            7'd104: sig9 = 9'd146; 7'd105: sig9 = 9'd145; 7'd106: sig9 = 9'd144; 7'd107: sig9 = 9'd143;
            7'd108: sig9 = 9'd143; 7'd109: sig9 = 9'd142; 7'd110: sig9 = 9'd141; 7'd111: sig9 = 9'd140;
            7'd112: sig9 = 9'd140; 7'd113: sig9 = 9'd139; 7'd114: sig9 = 9'd138; 7'd115: sig9 = 9'd137;
            7'd116: sig9 = 9'd137; 7'd117: sig9 = 9'd136; 7'd118: sig9 = 9'd135; 7'd119: sig9 = 9'd134;
            7'd120: sig9 = 9'd134; 7'd121: sig9 = 9'd133; 7'd122: sig9 = 9'd132; 7'd123: sig9 = 9'd132;
            7'd124: sig9 = 9'd131; 7'd125: sig9 = 9'd130; 7'd126: sig9 = 9'd129; 7'd127: sig9 = 9'd129;
        endcase
    end

    // Place sig9 at Q9.14 fixed-point (`2^0` = `256 << 14 = 2^22`, leaving 9 bits of headroom for K<=512 sums)
    wire [23:0] base24 = {1'b0, sig9, 14'd0};
    wire [23:0] mag24  = (is_zero || k_shift >= 5'd23) ? 24'd0 : (base24 >> k_shift);
    wire signed [31:0] term32 = p_sign ? -$signed({8'd0, mag24}) : $signed({8'd0, mag24});

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)      acc_int32 <= 32'sd0;
        else if (clear)  acc_int32 <= 32'sd0;
        else if (valid)  acc_int32 <= acc_int32 + term32;
    end
endmodule
