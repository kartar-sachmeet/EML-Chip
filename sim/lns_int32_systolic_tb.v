`timescale 1ns/1ps
// Bit-exact verification of `lns_int32_systolic_8x8.v` multiplying an [8 x 64] LNS12 activation
// tile by a [64 x 8] LNS8 weight tile (4,096 MACs total), measuring sustained MACs/cycle
// (including systolic fill/drain tails!) and exact SRAM bytes/MAC reuse reduction!
module lns_int32_systolic_tb;
    localparam K = 64;

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         clear = 1'b0;
    reg  [7:0]  row_valid_in = 8'd0;
    reg  [95:0] row_act_in = {8{12'h7FF}};
    reg  [63:0] col_wt_in = {8{8'h7F}};
    reg  [2:0]  read_row_sel = 3'd0;
    wire [255:0] read_row_acc;
    wire [31:0] total_macs, sram_bytes_read;

    lns_int32_systolic_8x8 dut (
        .clk(clk), .rst_n(rst_n), .clear(clear),
        .row_valid_in(row_valid_in), .row_act_in(row_act_in), .col_wt_in(col_wt_in),
        .read_row_sel(read_row_sel), .read_row_acc(read_row_acc),
        .total_macs(total_macs), .sram_bytes_read(sram_bytes_read)
    );

    always #5 clk = ~clk;

    // Exact ROM mirror for reference computation
    integer exp2_lut [0:127];
    reg [11:0] A [0:7][0:K-1];
    reg [7:0]  B [0:K-1][0:7];
    integer    ref_C [0:7][0:7];

    function integer pe_term(input [11:0] a, input [7:0] w);
        reg sa, sw, ps;
        integer ua, uw, puneg, ksh, fidx, base24, mag24;
        begin
            sa = a[11]; ua = a[10:0];
            sw = w[7];  uw = w[6:0] * 16;
            if (ua == 11'h7FF || w[6:0] == 7'h7F) begin
                pe_term = 0;
            end else begin
                ps = sa ^ sw;
                puneg = ua + uw;
                ksh = puneg >> 7;
                fidx = puneg & 127;
                base24 = exp2_lut[fidx] << 14;
                mag24 = (ksh >= 23) ? 0 : (base24 >> ksh);
                pe_term = ps ? -mag24 : mag24;
            end
        end
    endfunction

    integer r, c, k, t, cyc_count, mismatches, got_val;
    integer seed;
    reg [31:0] rv;

    initial begin
        // Exact same 128-entry table as `lns_mul_int32_pe.v`
        exp2_lut[0]=256; exp2_lut[1]=255; exp2_lut[2]=253; exp2_lut[3]=252;
        exp2_lut[4]=251; exp2_lut[5]=249; exp2_lut[6]=248; exp2_lut[7]=246;
        exp2_lut[8]=245; exp2_lut[9]=244; exp2_lut[10]=243; exp2_lut[11]=241;
        exp2_lut[12]=240; exp2_lut[13]=239; exp2_lut[14]=237; exp2_lut[15]=236;
        exp2_lut[16]=235; exp2_lut[17]=234; exp2_lut[18]=232; exp2_lut[19]=231;
        exp2_lut[20]=230; exp2_lut[21]=229; exp2_lut[22]=227; exp2_lut[23]=226;
        exp2_lut[24]=225; exp2_lut[25]=224; exp2_lut[26]=222; exp2_lut[27]=221;
        exp2_lut[28]=220; exp2_lut[29]=219; exp2_lut[30]=218; exp2_lut[31]=216;
        exp2_lut[32]=215; exp2_lut[33]=214; exp2_lut[34]=213; exp2_lut[35]=212;
        exp2_lut[36]=211; exp2_lut[37]=210; exp2_lut[38]=208; exp2_lut[39]=207;
        exp2_lut[40]=206; exp2_lut[41]=205; exp2_lut[42]=204; exp2_lut[43]=203;
        exp2_lut[44]=202; exp2_lut[45]=201; exp2_lut[46]=200; exp2_lut[47]=199;
        exp2_lut[48]=197; exp2_lut[49]=196; exp2_lut[50]=195; exp2_lut[51]=194;
        exp2_lut[52]=193; exp2_lut[53]=192; exp2_lut[54]=191; exp2_lut[55]=190;
        exp2_lut[56]=189; exp2_lut[57]=188; exp2_lut[58]=187; exp2_lut[59]=186;
        exp2_lut[60]=185; exp2_lut[61]=184; exp2_lut[62]=183; exp2_lut[63]=182;
        exp2_lut[64]=181; exp2_lut[65]=180; exp2_lut[66]=179; exp2_lut[67]=178;
        exp2_lut[68]=177; exp2_lut[69]=176; exp2_lut[70]=175; exp2_lut[71]=174;
        exp2_lut[72]=173; exp2_lut[73]=172; exp2_lut[74]=171; exp2_lut[75]=171;
        exp2_lut[76]=170; exp2_lut[77]=169; exp2_lut[78]=168; exp2_lut[79]=167;
        exp2_lut[80]=166; exp2_lut[81]=165; exp2_lut[82]=164; exp2_lut[83]=163;
        exp2_lut[84]=162; exp2_lut[85]=162; exp2_lut[86]=161; exp2_lut[87]=160;
        exp2_lut[88]=159; exp2_lut[89]=158; exp2_lut[90]=157; exp2_lut[91]=156;
        exp2_lut[92]=156; exp2_lut[93]=155; exp2_lut[94]=154; exp2_lut[95]=153;
        exp2_lut[96]=152; exp2_lut[97]=151; exp2_lut[98]=151; exp2_lut[99]=150;
        exp2_lut[100]=149; exp2_lut[101]=148; exp2_lut[102]=147; exp2_lut[103]=147;
        exp2_lut[104]=146; exp2_lut[105]=145; exp2_lut[106]=144; exp2_lut[107]=143;
        exp2_lut[108]=143; exp2_lut[109]=142; exp2_lut[110]=141; exp2_lut[111]=140;
        exp2_lut[112]=140; exp2_lut[113]=139; exp2_lut[114]=138; exp2_lut[115]=137;
        exp2_lut[116]=137; exp2_lut[117]=136; exp2_lut[118]=135; exp2_lut[119]=134;
        exp2_lut[120]=134; exp2_lut[121]=133; exp2_lut[122]=132; exp2_lut[123]=132;
        exp2_lut[124]=131; exp2_lut[125]=130; exp2_lut[126]=129; exp2_lut[127]=129;

        seed = 2026;
        for (r = 0; r < 8; r = r + 1)
            for (k = 0; k < K; k = k + 1) begin
                rv = $random(seed);
                A[r][k] = {rv[31], (rv[10:0] % 11'd900)};
            end
        for (k = 0; k < K; k = k + 1)
            for (c = 0; c < 8; c = c + 1) begin
                rv = $random(seed);
                B[k][c] = {rv[31], (rv[6:0] % 7'd80)};
            end

        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                ref_C[r][c] = 0;
                for (k = 0; k < K; k = k + 1)
                    ref_C[r][c] = ref_C[r][c] + pe_term(A[r][k], B[k][c]);
            end
        end

        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(negedge clk); clear = 1'b1;
        @(negedge clk); clear = 1'b0;

        // Stream skewed wavefront across K + 15 cycles (includes full systolic fill + drain tails!)
        cyc_count = 0;
        for (t = 0; t < K + 15; t = t + 1) begin
            @(negedge clk);
            for (r = 0; r < 8; r = r + 1) begin
                k = t - r;
                if (k >= 0 && k < K) begin
                    row_valid_in[r]      = 1'b1;
                    row_act_in[r*12 +: 12] = A[r][k];
                end else begin
                    row_valid_in[r]      = 1'b0;
                    row_act_in[r*12 +: 12] = 12'h7FF;
                end
            end
            for (c = 0; c < 8; c = c + 1) begin
                k = t - c;
                if (k >= 0 && k < K)
                    col_wt_in[c*8 +: 8] = B[k][c];
                else
                    col_wt_in[c*8 +: 8] = 8'h7F;
            end
            cyc_count = cyc_count + 1;
        end

        @(negedge clk);
        row_valid_in = 8'd0;
        repeat (2) @(posedge clk);

        mismatches = 0;
        for (r = 0; r < 8; r = r + 1) begin
            read_row_sel = r[2:0];
            #1;
            for (c = 0; c < 8; c = c + 1) begin
                got_val = $signed(read_row_acc[c*32 +: 32]);
                if (got_val !== ref_C[r][c]) begin
                    $display("MISMATCH r=%0d c=%0d got=%0d want=%0d", r, c, got_val, ref_C[r][c]);
                    mismatches = mismatches + 1;
                end
            end
        end

        $display("SYSTOLIC 8x8 K=%0d: total_macs=%0d in %0d cycles (sustained=%.2f MAC/cyc = %.1f%% util), SRAM=%.2f B/MAC",
                 K, total_macs, cyc_count, (total_macs * 1.0) / cyc_count,
                 (total_macs * 100.0) / (cyc_count * 64.0), (sram_bytes_read * 1.0) / total_macs);
        if (mismatches == 0 && total_macs == 8 * 8 * K)
            $display("PASS: 8x8 LogMul-Int32 systolic reuse tile verified (64/64 accumulators exact, 0 mismatches)");
        else
            $display("FAIL: mismatches=%0d total_macs=%0d", mismatches, total_macs);
        $finish;
    end
endmodule
