`timescale 1ns/1ps
// Bit-exact verification of all four complete 8x8 W8A8 MX tiles in `rtl/same_shape_tiles.v`:
//   1. `mxint8_tile_8x8_complete`      (MXINT8)
//   2. `mxfp8_tile_8x8_complete`       (MXFP8 E4M3)
//   3. `mxlns8_tile_8x8_complete`      (MXLNS8 Q3.4, 16-entry LUT)
//   4. `mxlns8_q4_3_tile_8x8_complete` (MXLNS8 Q4.3,  8-entry LUT, 16-octave range = E4M3)
// Verifies streaming BF16->MX8 boundary conversion, streaming 8-wide E8M0 block-max tracking,
// combined E8M0 output block exponent, and all 64x4 = 256 INT32 systolic accumulators bit-for-bit!
module same_shape_tiles_tb;
    localparam K = 32; // OCP MX block size = 32

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         clear = 1'b0;
    reg         blk_max_clear = 1'b0;
    reg  [7:0]  row_valid_in = 8'd0;
    reg  [127:0] row_bf16_act_in = 128'd0;
    reg  [7:0]  act_blk_e8m0 = 8'd128;
    reg  [7:0]  wt_blk_e8m0  = 8'd127;
    reg  [63:0] col_wt_int8  = 64'd0;
    reg  [63:0] col_wt_fp8   = 64'd0;
    reg  [63:0] col_wt_lns34 = {8{8'h7F}};
    reg  [63:0] col_wt_lns43 = {8{8'h7F}};
    reg  [2:0]  read_row_sel = 3'd0;

    wire [255:0] acc_int8, acc_fp8, acc_lns34, acc_lns43;
    wire [8:0]   comb_int8, comb_fp8, comb_lns34, comb_lns43;
    wire [7:0]   tmax_int8, tmax_fp8, tmax_lns34, tmax_lns43;

    mxint8_tile_8x8_complete u_int8 (
        .clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in),
        .act_blk_e8m0(act_blk_e8m0), .wt_blk_e8m0(wt_blk_e8m0),
        .col_mx8_wt_in(col_wt_int8), .read_row_sel(read_row_sel),
        .read_row_acc(acc_int8), .out_combined_e8m0(comb_int8), .tracked_next_e8m0(tmax_int8)
    );

    mxfp8_tile_8x8_complete u_fp8 (
        .clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in),
        .act_blk_e8m0(act_blk_e8m0), .wt_blk_e8m0(wt_blk_e8m0),
        .col_mx8_wt_in(col_wt_fp8), .read_row_sel(read_row_sel),
        .read_row_acc(acc_fp8), .out_combined_e8m0(comb_fp8), .tracked_next_e8m0(tmax_fp8)
    );

    mxlns8_tile_8x8_complete u_lns34 (
        .clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in),
        .act_blk_e8m0(act_blk_e8m0), .wt_blk_e8m0(wt_blk_e8m0),
        .col_mx8_wt_in(col_wt_lns34), .read_row_sel(read_row_sel),
        .read_row_acc(acc_lns34), .out_combined_e8m0(comb_lns34), .tracked_next_e8m0(tmax_lns34)
    );

    mxlns8_q4_3_tile_8x8_complete u_lns43 (
        .clk(clk), .rst_n(rst_n), .clear(clear), .blk_max_clear(blk_max_clear),
        .row_valid_in(row_valid_in), .row_bf16_act_in(row_bf16_act_in),
        .act_blk_e8m0(act_blk_e8m0), .wt_blk_e8m0(wt_blk_e8m0),
        .col_mx8_wt_in(col_wt_lns43), .read_row_sel(read_row_sel),
        .read_row_acc(acc_lns43), .out_combined_e8m0(comb_lns43), .tracked_next_e8m0(tmax_lns43)
    );

    always #5 clk = ~clk;

    // Reference BF16 -> MX8 converter mirrors (reusing `bf16_to_mx8_lane` logic in TB functions)
    integer lut16 [0:15];
    integer lut8  [0:7];
    integer logf4 [0:15];
    integer logf3 [0:15];

    reg [15:0] A_bf16 [0:7][0:K-1];
    reg [15:0] W_bf16 [0:K-1][0:7];
    reg [7:0]  W_int8 [0:K-1][0:7], W_fp8 [0:K-1][0:7], W_lns34 [0:K-1][0:7], W_lns43 [0:K-1][0:7];
    integer    ref_int8 [0:7][0:7], ref_fp8 [0:7][0:7], ref_lns34 [0:7][0:7], ref_lns43 [0:7][0:7];

    function [7:0] conv_mxint8(input [15:0] bf, input [7:0] be);
        reg s; reg [7:0] e, ed, sig8, sh, mag7; reg [6:0] m;
        begin
            s = bf[15]; e = bf[14:7]; m = bf[6:0];
            ed = (be >= e) ? (be - e) : 8'd0;
            sig8 = {1'b1, m};
            sh = (ed == 8'd0) ? 8'd127 : (ed > 8'd8) ? 8'd0 : (sig8 >> ed);
            mag7 = (sh > 8'd127) ? 8'd127 : sh;
            conv_mxint8 = (e == 8'd0) ? 8'd0 : (s ? -mag7 : mag7);
        end
    endfunction

    function [7:0] conv_mxfp8(input [15:0] bf, input [7:0] be);
        reg s; reg [7:0] e, ed; reg [6:0] m; integer fp8_e; reg [2:0] fp8_m;
        begin
            s = bf[15]; e = bf[14:7]; m = bf[6:0];
            ed = (be >= e) ? (be - e) : 8'd0;
            fp8_e = 15 - ed;
            fp8_m = m[6:4] + (m[3] && (m[4] || (|m[2:0])) && (m[6:4] != 3'b111));
            if (e == 8'd0 || fp8_e <= 0) conv_mxfp8 = 8'd0;
            else if (fp8_e >= 15)        conv_mxfp8 = {s, 4'd15, 3'b110};
            else                         conv_mxfp8 = {s, fp8_e[3:0], fp8_m};
        end
    endfunction

    function [7:0] conv_mxlns34(input [15:0] bf, input [7:0] be);
        reg s; reg [7:0] e, ed; reg [6:0] m; integer esh, lf, uf;
        begin
            s = bf[15]; e = bf[14:7]; m = bf[6:0];
            ed = (be >= e) ? (be - e) : 8'd0;
            esh = ed * 16;
            lf  = logf4[m[6:3]];
            uf  = (esh >= lf) ? (esh - lf) : 0;
            conv_mxlns34 = (e == 8'd0 || uf >= 127) ? 8'h7F : {s, uf[6:0]};
        end
    endfunction

    function [7:0] conv_mxlns43(input [15:0] bf, input [7:0] be);
        reg s; reg [7:0] e, ed; reg [6:0] m; integer esh, lf, uf;
        begin
            s = bf[15]; e = bf[14:7]; m = bf[6:0];
            ed = (be >= e) ? (be - e) : 8'd0;
            esh = ed * 8;
            lf  = logf3[m[6:3]];
            uf  = (esh >= lf) ? (esh - lf) : 0;
            conv_mxlns43 = (e == 8'd0 || uf >= 127) ? 8'h7F : {s, uf[6:0]};
        end
    endfunction

    function integer pe_int8_fn(input [7:0] a, input [7:0] w);
        begin
            pe_int8_fn = $signed(a) * $signed(w);
        end
    endfunction

    function integer pe_fp8_fn(input [7:0] a, input [7:0] w);
        reg sa, sw; integer ea, ma, ew, mw, siga, sigw, effa, effw, mprod, esum, sh;
        begin
            sa = a[7]; ea = a[6:3]; ma = a[2:0];
            sw = w[7]; ew = w[6:3]; mw = w[2:0];
            if ((ea == 0 && ma == 0) || (ew == 0 && mw == 0)) pe_fp8_fn = 0;
            else begin
                siga = (ea == 0) ? ma : (8 + ma);
                sigw = (ew == 0) ? mw : (8 + mw);
                effa = (ea == 0) ? 1 : ea;
                effw = (ew == 0) ? 1 : ew;
                mprod = siga * sigw;
                esum  = effa + effw;
                sh    = ((30 - esum) >= 24) ? 0 : ((mprod << 16) >> (30 - esum));
                pe_fp8_fn = (sa ^ sw) ? -sh : sh;
            end
        end
    endfunction

    function integer pe_lns34_fn(input [7:0] a, input [7:0] w);
        reg ps; integer ua, uw, pu, ks, fi, b24, m24;
        begin
            ua = a[6:0]; uw = w[6:0];
            if (ua == 127 || uw == 127) pe_lns34_fn = 0;
            else begin
                ps = a[7] ^ w[7];
                pu = ua + uw;
                ks = pu >> 4;
                fi = pu & 15;
                b24 = lut16[fi] << 15;
                m24 = (ks >= 24) ? 0 : (b24 >> ks);
                pe_lns34_fn = ps ? -m24 : m24;
            end
        end
    endfunction

    function integer pe_lns43_fn(input [7:0] a, input [7:0] w);
        reg ps; integer ua, uw, pu, ks, fi, b24, m24;
        begin
            ua = a[6:0]; uw = w[6:0];
            if (ua == 127 || uw == 127) pe_lns43_fn = 0;
            else begin
                ps = a[7] ^ w[7];
                pu = ua + uw;
                ks = pu >> 3;
                fi = pu & 7;
                b24 = lut8[fi] << 15;
                m24 = (ks >= 24) ? 0 : (b24 >> ks);
                pe_lns43_fn = ps ? -m24 : m24;
            end
        end
    endfunction

    integer r, c, k, t, mismatches, max_exp_seen, exp_ceil;
    integer seed;
    reg [31:0] rv;
    reg [7:0]  aq8;
    reg [7:0]  re_exp;

    initial begin
        lut16[0]=256; lut16[1]=245; lut16[2]=235; lut16[3]=225;
        lut16[4]=215; lut16[5]=206; lut16[6]=197; lut16[7]=189;
        lut16[8]=181; lut16[9]=173; lut16[10]=166; lut16[11]=159;
        lut16[12]=152; lut16[13]=146; lut16[14]=140; lut16[15]=134;

        lut8[0]=256; lut8[1]=235; lut8[2]=215; lut8[3]=197;
        lut8[4]=181; lut8[5]=166; lut8[6]=152; lut8[7]=140;

        logf4[0]=0; logf4[1]=1; logf4[2]=3; logf4[3]=4;
        logf4[4]=5; logf4[5]=6; logf4[6]=7; logf4[7]=8;
        logf4[8]=9; logf4[9]=10; logf4[10]=11; logf4[11]=12;
        logf4[12]=13; logf4[13]=14; logf4[14]=15; logf4[15]=15;

        logf3[0]=0; logf3[1]=1; logf3[2]=1; logf3[3]=2;
        logf3[4]=3; logf3[5]=3; logf3[6]=4; logf3[7]=4;
        logf3[8]=5; logf3[9]=5; logf3[10]=6; logf3[11]=6;
        logf3[12]=6; logf3[13]=7; logf3[14]=7; logf3[15]=8;

        act_blk_e8m0 = 8'd128; // BF16 exponents up to 127
        wt_blk_e8m0  = 8'd127; // BF16 exponents up to 126
        seed = 202604;
        max_exp_seen = 0;

        for (r = 0; r < 8; r = r + 1) begin
            for (k = 0; k < K; k = k + 1) begin
                rv = $random(seed);
                // Exponents spanning 117..127 (10 octaves, testing both Q3.4 underflow and Q4.3 retention!)
                re_exp = (rv[10:8] == 3'd0) ? 8'd0 : (8'd117 + (rv[15:8] % 8'd11));
                A_bf16[r][k] = {rv[31], re_exp, rv[6:0]};
                if (re_exp > max_exp_seen) max_exp_seen = re_exp;
            end
        end

        for (k = 0; k < K; k = k + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                rv = $random(seed);
                re_exp = (rv[10:8] == 3'd0) ? 8'd0 : (8'd116 + (rv[15:8] % 8'd11));
                W_bf16[k][c]  = {rv[31], re_exp, rv[6:0]};
                W_int8[k][c]  = conv_mxint8(W_bf16[k][c], wt_blk_e8m0);
                W_fp8[k][c]   = conv_mxfp8(W_bf16[k][c], wt_blk_e8m0);
                W_lns34[k][c] = conv_mxlns34(W_bf16[k][c], wt_blk_e8m0);
                W_lns43[k][c] = conv_mxlns43(W_bf16[k][c], wt_blk_e8m0);
            end
        end

        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                ref_int8[r][c]  = 0;
                ref_fp8[r][c]   = 0;
                ref_lns34[r][c] = 0;
                ref_lns43[r][c] = 0;
                for (k = 0; k < K; k = k + 1) begin
                    aq8 = conv_mxint8(A_bf16[r][k], act_blk_e8m0);
                    ref_int8[r][c] = ref_int8[r][c] + pe_int8_fn(aq8, W_int8[k][c]);

                    aq8 = conv_mxfp8(A_bf16[r][k], act_blk_e8m0);
                    ref_fp8[r][c] = ref_fp8[r][c] + pe_fp8_fn(aq8, W_fp8[k][c]);

                    aq8 = conv_mxlns34(A_bf16[r][k], act_blk_e8m0);
                    ref_lns34[r][c] = ref_lns34[r][c] + pe_lns34_fn(aq8, W_lns34[k][c]);

                    aq8 = conv_mxlns43(A_bf16[r][k], act_blk_e8m0);
                    ref_lns43[r][c] = ref_lns43[r][c] + pe_lns43_fn(aq8, W_lns43[k][c]);
                end
            end
        end

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk); clear = 1'b1; blk_max_clear = 1'b1;
        @(negedge clk); clear = 1'b0; blk_max_clear = 1'b0;

        for (t = 0; t < K + 15; t = t + 1) begin
            @(negedge clk);
            for (r = 0; r < 8; r = r + 1) begin
                k = t - r;
                if (k >= 0 && k < K) begin
                    row_valid_in[r]           = 1'b1;
                    row_bf16_act_in[r*16 +: 16] = A_bf16[r][k];
                end else begin
                    row_valid_in[r]           = 1'b0;
                    row_bf16_act_in[r*16 +: 16] = 16'd0;
                end
            end
            for (c = 0; c < 8; c = c + 1) begin
                k = t - c;
                if (k >= 0 && k < K) begin
                    col_wt_int8[c*8 +: 8]  = W_int8[k][c];
                    col_wt_fp8[c*8 +: 8]   = W_fp8[k][c];
                    col_wt_lns34[c*8 +: 8] = W_lns34[k][c];
                    col_wt_lns43[c*8 +: 8] = W_lns43[k][c];
                end else begin
                    col_wt_int8[c*8 +: 8]  = 8'h00;
                    col_wt_fp8[c*8 +: 8]   = 8'h00;
                    col_wt_lns34[c*8 +: 8] = 8'h7F;
                    col_wt_lns43[c*8 +: 8] = 8'h7F;
                end
            end
        end

        @(negedge clk);
        row_valid_in = 8'd0;
        row_bf16_act_in = 128'd0;
        repeat (2) @(posedge clk);

        mismatches = 0;
        exp_ceil = max_exp_seen + 1;
        if (tmax_int8 !== exp_ceil[7:0] || tmax_fp8 !== exp_ceil[7:0] ||
            tmax_lns34 !== exp_ceil[7:0] || tmax_lns43 !== exp_ceil[7:0]) begin
            $display("BMAX MISMATCH: got %0d/%0d/%0d/%0d want %0d",
                     tmax_int8, tmax_fp8, tmax_lns34, tmax_lns43, exp_ceil);
            mismatches = mismatches + 1;
        end
        if (comb_int8 !== 9'd128 || comb_fp8 !== 9'd128 || comb_lns34 !== 9'd128 || comb_lns43 !== 9'd128) begin
            $display("COMB EXP MISMATCH: got %0d", comb_int8);
            mismatches = mismatches + 1;
        end

        for (r = 0; r < 8; r = r + 1) begin
            read_row_sel = r[2:0];
            #1;
            for (c = 0; c < 8; c = c + 1) begin
                if ($signed(acc_int8[c*32 +: 32]) !== ref_int8[r][c]) begin
                    $display("INT8 MISMATCH r=%0d c=%0d got=%0d want=%0d", r, c, $signed(acc_int8[c*32 +: 32]), ref_int8[r][c]);
                    mismatches = mismatches + 1;
                end
                if ($signed(acc_fp8[c*32 +: 32]) !== ref_fp8[r][c]) begin
                    $display("FP8 MISMATCH r=%0d c=%0d got=%0d want=%0d", r, c, $signed(acc_fp8[c*32 +: 32]), ref_fp8[r][c]);
                    mismatches = mismatches + 1;
                end
                if ($signed(acc_lns34[c*32 +: 32]) !== ref_lns34[r][c]) begin
                    $display("LNS34 MISMATCH r=%0d c=%0d got=%0d want=%0d", r, c, $signed(acc_lns34[c*32 +: 32]), ref_lns34[r][c]);
                    mismatches = mismatches + 1;
                end
                if ($signed(acc_lns43[c*32 +: 32]) !== ref_lns43[r][c]) begin
                    $display("LNS43 MISMATCH r=%0d c=%0d got=%0d want=%0d", r, c, $signed(acc_lns43[c*32 +: 32]), ref_lns43[r][c]);
                    mismatches = mismatches + 1;
                end
            end
        end

        if (mismatches == 0)
            $display("PASS: All 4 complete 8x8 W8A8 tiles (MXINT8, MXFP8, MXLNS8 Q3.4, MXLNS8 Q4.3) + BF16->MX8 converters + E8M0 block-max verified (256/256 accumulators exact, 0 mismatches)");
        else
            $display("FAIL: mismatches=%0d", mismatches);
        $finish;
    end
endmodule
