// Scheduled 4-Way Interleaved Partial-Sum Dot-Product Engine (`eml_lns_dot_demo.v`).
//
// Because `eml_lns_unit` has 3 registered pipeline stages (result ready on clock 3, fed back on
// clock 4 -> 4-cycle dependent-issue latency), a single lane summing one scalar accumulator gets
// 0.25 MAC/cycle. This controller explicitly schedules 4 interleaved partial sums `acc[0..3]`
// (`acc[k % 4] <- acc[k % 4] + x[k] * w[k]`) to achieve 1.0 FMAC/cycle during the main loop with
// ZERO stalls, followed by a deterministic 4->2->1 final reduction tree.
//
// Reports exact `total_cycles`, `stall_cycles`, and `result_word` so sustained MACs/cycle
// (including pipeline drain and final tree overhead) is directly measured in RTL simulation.
module eml_lns_dot_demo #(
    parameter MAX_K = 256
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [8:0]  vec_len,       // K (must be multiple of 4, >= 4, <= MAX_K)
    // Operand preload ports (when !busy)
    input  wire        load_we,
    input  wire [7:0]  load_addr,
    input  wire [15:0] load_x,
    input  wire [15:0] load_w,
    output wire        busy,
    output reg         done,
    output reg  [15:0] result_word,
    output reg  [15:0] total_cycles,
    output reg  [15:0] stall_cycles
);
    localparam [15:0] LNS_ZERO_W = 16'h4000;

    reg [15:0] x_mem [0:MAX_K-1];
    reg [15:0] w_mem [0:MAX_K-1];
    always @(posedge clk) begin
        if (load_we) begin
            x_mem[load_addr] <= load_x;
            w_mem[load_addr] <= load_w;
        end
    end

    // 4 interleaved partial accumulators
    reg [15:0] acc [0:3];

    localparam [2:0] ST_IDLE   = 3'd0;
    localparam [2:0] ST_MAC    = 3'd1; // issue 1 FMAC/cycle across acc[0..3] (0 stalls!)
    localparam [2:0] ST_DRAIN  = 3'd2; // wait for final 4 FMACs to write back to acc[0..3]
    localparam [2:0] ST_TREE1  = 3'd3; // issue acc[0]+acc[1] and acc[2]+acc[3]
    localparam [2:0] ST_WAIT1  = 3'd4; // wait for both tree-level-1 sums
    localparam [2:0] ST_TREE2  = 3'd5; // issue final sum p01 + p23
    localparam [2:0] ST_WAIT2  = 3'd6; // wait for final result

    reg [2:0]  state;
    reg [8:0]  issue_idx;
    reg [8:0]  len_q;
    reg [2:0]  drain_cnt;
    reg [1:0]  wb_slot;
    reg        tree1_phase;
    reg [15:0] p01, p23;
    reg        got_p01;

    // Signals into `eml_lns_unit`
    wire       u_done;
    wire [15:0] u_result;
    wire       u_busy;

    reg        u_start;
    reg [2:0]  u_mode;
    reg [15:0] u_a, u_b, u_c;

    // Same-cycle forwarding: when `u_done` writes `acc[wb_slot]` on the exact cycle `issue_idx[1:0]`
    // reads it (4 cycles after issue!), forward `u_result` directly with 0 stall cycles!
    wire [1:0] cur_slot = issue_idx[1:0];
    wire       fwd_hit  = u_done && (state == ST_MAC) && (wb_slot == cur_slot);
    wire [15:0] cur_acc = fwd_hit ? u_result : acc[cur_slot];

    always @(*) begin
        u_start = 1'b0;
        u_mode  = 3'b100;
        u_a     = 16'd0;
        u_b     = 16'd0;
        u_c     = LNS_ZERO_W;
        if (state == ST_MAC) begin
            u_start = 1'b1;
            u_mode  = 3'b100; // FMAC: c + a * b
            u_a     = x_mem[issue_idx[7:0]];
            u_b     = w_mem[issue_idx[7:0]];
            u_c     = cur_acc;
        end else if (state == ST_TREE1) begin
            u_start = 1'b1;
            u_mode  = 3'b010; // LNS16 ADD
            u_a     = tree1_phase ? acc[2] : acc[0];
            u_b     = tree1_phase ? acc[3] : acc[1];
            u_c     = LNS_ZERO_W;
        end else if (state == ST_TREE2) begin
            u_start = 1'b1;
            u_mode  = 3'b010; // LNS16 ADD
            u_a     = p01;
            u_b     = p23;
            u_c     = LNS_ZERO_W;
        end
    end

    eml_lns_unit u_lane (
        .clk(clk),
        .rst_n(rst_n),
        .start(u_start),
        .op_mode(u_mode),
        .a_word(u_a),
        .b_word(u_b),
        .c_word(u_c),
        .done(u_done),
        .result(u_result),
        .busy(u_busy)
    );

    assign busy = (state != ST_IDLE);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            done         <= 1'b0;
            result_word  <= LNS_ZERO_W;
            total_cycles <= 16'd0;
            stall_cycles <= 16'd0;
            issue_idx    <= 9'd0;
            len_q        <= 9'd0;
            drain_cnt    <= 3'd0;
            wb_slot      <= 2'd0;
            tree1_phase  <= 1'b0;
            p01          <= LNS_ZERO_W;
            p23          <= LNS_ZERO_W;
            got_p01      <= 1'b0;
            acc[0] <= LNS_ZERO_W; acc[1] <= LNS_ZERO_W; acc[2] <= LNS_ZERO_W; acc[3] <= LNS_ZERO_W;
        end else begin
            done <= 1'b0;
            if (state != ST_IDLE) begin
                total_cycles <= total_cycles + 16'd1;
                if (!u_start) stall_cycles <= stall_cycles + 16'd1;
            end

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        state        <= ST_MAC;
                        len_q        <= vec_len;
                        issue_idx    <= 9'd0;
                        wb_slot      <= 2'd0;
                        drain_cnt    <= 3'd0;
                        total_cycles <= 16'd0;
                        stall_cycles <= 16'd0;
                        acc[0] <= LNS_ZERO_W; acc[1] <= LNS_ZERO_W;
                        acc[2] <= LNS_ZERO_W; acc[3] <= LNS_ZERO_W;
                    end
                end

                ST_MAC: begin
                    if (u_done) begin
                        acc[wb_slot] <= u_result;
                        wb_slot      <= wb_slot + 2'd1;
                    end
                    if (issue_idx + 9'd1 == len_q) begin
                        state     <= ST_DRAIN;
                        drain_cnt <= 3'd0;
                    end else begin
                        issue_idx <= issue_idx + 9'd1;
                    end
                end

                ST_DRAIN: begin
                    if (u_done) begin
                        acc[wb_slot] <= u_result;
                        wb_slot      <= wb_slot + 2'd1;
                        if (drain_cnt == 3'd2) begin
                            state       <= ST_TREE1;
                            tree1_phase <= 1'b0;
                            got_p01     <= 1'b0;
                        end else begin
                            drain_cnt <= drain_cnt + 3'd1;
                        end
                    end
                end

                ST_TREE1: begin
                    if (tree1_phase == 1'b0) begin
                        tree1_phase <= 1'b1;
                    end else begin
                        state <= ST_WAIT1;
                    end
                end

                ST_WAIT1: begin
                    if (u_done) begin
                        if (!got_p01) begin
                            p01     <= u_result;
                            got_p01 <= 1'b1;
                        end else begin
                            p23   <= u_result;
                            state <= ST_TREE2;
                        end
                    end
                end

                ST_TREE2: begin
                    state <= ST_WAIT2;
                end

                ST_WAIT2: begin
                    if (u_done) begin
                        result_word <= u_result;
                        done        <= 1'b1;
                        state       <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
