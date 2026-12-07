// A 16-word bfloat16 memory whose one operation runs in place: mem[d] <- eml(mem[a], mem[b]).
// Word 0 is fixed at 1.0, the constant that eml needs to build every elementary function.
//
// The host talks to it one byte at a time. A byte is taken on each rising edge of
// byte_strobe; the strobe and data pass through the same two-flop synchroniser, so the
// host may run on any clock as long as each strobe level lasts at least two cycles.
//
//   command byte  [7:6] opcode, [3:0] word d
//     00  nop
//     01  write d     followed by two bytes: high byte, then low byte of the new value
//     10  show d      byte_out shows word d from now on (high byte, or low with read_low_byte)
//     11  eml d       followed by one byte {a, b}: mem[d] <- exp(mem[a]) - ln(mem[b])
//
// Bytes are held in a one-byte buffer while an eml is in flight (busy), so every command
// acts on memory in the order sent. Writes to word 0 are ignored.
module eml_compute_memory (
  input  wire       clk,
  input  wire       rst_n,
  input  wire [7:0] byte_in,
  input  wire       byte_strobe,
  input  wire       read_low_byte,
  output wire [7:0] byte_out,
  output wire       busy,
  output wire       awaiting_operand
);
  localparam WORD_COUNT = 16;
  localparam ADDRESS_BITS = 4;
  localparam SYNC_STAGES = 2;
  localparam [15:0] ONE = 16'h3F80;

  localparam [1:0] OPCODE_NOP = 2'b00;
  localparam [1:0] OPCODE_WRITE = 2'b01;
  localparam [1:0] OPCODE_SHOW = 2'b10;
  localparam [1:0] OPCODE_EML = 2'b11;

  localparam [1:0] EXPECT_COMMAND = 2'd0;
  localparam [1:0] EXPECT_HIGH_BYTE = 2'd1;
  localparam [1:0] EXPECT_LOW_BYTE = 2'd2;
  localparam [1:0] EXPECT_OPERANDS = 2'd3;

  // Reset asserts at once but releases on a clock edge, so no flop sees a release mid-cycle.
  reg [SYNC_STAGES-1:0] reset_release;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) reset_release <= {SYNC_STAGES{1'b0}};
    else        reset_release <= {reset_release[SYNC_STAGES-2:0], 1'b1};
  end
  wire core_rst_n = reset_release[SYNC_STAGES-1];

  // Strobe and data are synchronised together (two flops each) so the byte is stable when
  // its edge is seen.
  reg [8:0] first_sync, second_sync;
  reg       previous_strobe;
  always @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) begin
      first_sync <= 9'd0;
      second_sync <= 9'd0;
      previous_strobe <= 1'b0;
    end else begin
      first_sync <= {byte_strobe, byte_in};
      second_sync <= first_sync;
      previous_strobe <= second_sync[8];
    end
  end
  wire       strobe_rose = second_sync[8] && !previous_strobe;
  wire [7:0] arriving_byte = second_sync[7:0];

  reg       byte_pending;
  reg [7:0] pending_byte;
  wire      unit_busy;
  wire      accept_byte = byte_pending && !unit_busy;
  always @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) byte_pending <= 1'b0;
    else if (strobe_rose) byte_pending <= 1'b1;
    else if (accept_byte) byte_pending <= 1'b0;
  end
  always @(posedge clk) begin
    if (strobe_rose) pending_byte <= arriving_byte;
  end

  // Memory. Word 0 is a constant, not a register. Reads index the array directly rather than
  // through a function: Icarus re-evaluates a function only when its arguments change, so a
  // function would keep returning a word's old value after the word is written.
  reg [15:0] words [1:WORD_COUNT-1];

  reg [1:0]              expecting;
  reg [ADDRESS_BITS-1:0] destination;
  reg [ADDRESS_BITS-1:0] shown_word;
  reg [7:0]              high_byte;
  reg [ADDRESS_BITS-1:0] eml_destination;
  wire [1:0]             opcode = pending_byte[7:6];
  wire [ADDRESS_BITS-1:0] command_word = pending_byte[ADDRESS_BITS-1:0];

  wire start_eml = accept_byte && expecting == EXPECT_OPERANDS;
  wire finish_write = accept_byte && expecting == EXPECT_LOW_BYTE;
  wire eml_done;
  wire [15:0] eml_result;

  // Read both operands when receiving the byte. A buffered byte observes any write
  // that completes while it waits, including a write on its arrival edge.
  wire [7:0] read_addresses = strobe_rose ? arriving_byte : pending_byte;
  reg [31:0] operand_words;
  genvar port_number;
  generate
    for (port_number = 0; port_number < 2; port_number = port_number + 1) begin : read_port
      wire [ADDRESS_BITS-1:0] address = read_addresses[port_number*4 +: ADDRESS_BITS];
      always @(posedge clk) begin
        if (address == 0)
          operand_words[port_number*16 +: 16] <= ONE;
        else if (eml_done && address == eml_destination)
          operand_words[port_number*16 +: 16] <= eml_result;
        else if (finish_write && address == destination)
          operand_words[port_number*16 +: 16] <= {high_byte, pending_byte};
        else
          operand_words[port_number*16 +: 16] <= words[address];
      end
    end
  endgenerate
  wire [15:0] x_word = operand_words[31:16];
  wire [15:0] y_word = operand_words[15:0];

  eml_unit unit (
    .clk(clk), .rst_n(core_rst_n), .start(start_eml),
    .x_word(x_word), .y_word(y_word),
    .done(eml_done), .result(eml_result), .busy(unit_busy)
  );

  always @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) begin
      expecting <= EXPECT_COMMAND;
      shown_word <= 0;
    end else if (accept_byte) begin
      case (expecting)
        EXPECT_COMMAND: begin
          destination <= command_word;
          if (opcode == OPCODE_WRITE) expecting <= EXPECT_HIGH_BYTE;
          if (opcode == OPCODE_EML)   expecting <= EXPECT_OPERANDS;
          if (opcode == OPCODE_SHOW)  shown_word <= command_word;
        end
        EXPECT_HIGH_BYTE: begin
          high_byte <= pending_byte;
          expecting <= EXPECT_LOW_BYTE;
        end
        default: expecting <= EXPECT_COMMAND;  // low byte or operands: the command is complete
      endcase
    end
  end

  // The unit is busy for the whole operation, so no write can arrive while one is in flight.
  always @(posedge clk) begin
    if (start_eml) eml_destination <= destination;
    if (finish_write && destination != 0) words[destination] <= {high_byte, pending_byte};
    if (eml_done && eml_destination != 0) words[eml_destination] <= eml_result;
  end

  wire [15:0] shown_value = shown_word == 0 ? ONE : words[shown_word];
  assign byte_out = read_low_byte ? shown_value[7:0] : shown_value[15:8];
  assign busy = unit_busy || byte_pending;
  assign awaiting_operand = expecting != EXPECT_COMMAND;
endmodule
