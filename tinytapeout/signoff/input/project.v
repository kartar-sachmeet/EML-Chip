/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tiny Tapeout wrapper for the EML compute-in-memory chip: 16 bfloat16 words whose one
 * operation, mem[d] <- exp(mem[a]) - ln(mem[b]), runs inside the memory. With word 0 fixed
 * at 1.0 that operation builds every elementary function. See eml_compute_memory.v for the
 * byte protocol.
 *
 *   ui[7:0]  byte_in          command or data byte
 *   uio[0]   byte_strobe      in:  a byte is taken on each rising edge
 *   uio[1]   read_low_byte    in:  0 shows the high byte of the shown word on uo, 1 the low byte
 *   uio[2]   busy             out: an operation or a received byte is still in progress
 *   uio[3]   awaiting_operand out: the last command still expects data bytes
 *   uo[7:0]  byte_out         one byte of the shown word
 */

`default_nettype none

module tt_um_kartar_eml_memory (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);
  localparam BYTE_STROBE_PIN = 0;
  localparam READ_LOW_BYTE_PIN = 1;
  localparam BUSY_PIN = 2;
  localparam AWAITING_OPERAND_PIN = 3;
  localparam [7:0] OUTPUT_PINS = (1 << BUSY_PIN) | (1 << AWAITING_OPERAND_PIN);

  wire busy;
  wire awaiting_operand;

  eml_compute_memory memory (
      .clk             (clk),
      .rst_n           (rst_n),
      .byte_in         (ui_in),
      .byte_strobe     (uio_in[BYTE_STROBE_PIN]),
      .read_low_byte   (uio_in[READ_LOW_BYTE_PIN]),
      .byte_out        (uo_out),
      .busy            (busy),
      .awaiting_operand(awaiting_operand)
  );

  assign uio_out = ({7'b0, busy} << BUSY_PIN) | ({7'b0, awaiting_operand} << AWAITING_OPERAND_PIN);
  assign uio_oe  = OUTPUT_PINS;

  wire _unused = &{ena, uio_in[7:READ_LOW_BYTE_PIN+1], 1'b0};

endmodule
