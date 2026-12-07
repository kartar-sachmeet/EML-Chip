## How it works

The chip is a 16-word memory of bfloat16 numbers whose only operation runs inside the memory:

    mem[d] <- eml(mem[a], mem[b]) = exp(mem[a]) - ln(mem[b])

Word 0 is fixed at 1.0. Together with that constant, eml builds every elementary function:
e = eml(1, 1), exp(x) = eml(x, 1), ln(x) = eml(1, eml(eml(1, x), 1)), x - y = eml(ln x, exp y),
and so on. A program is a list of (d, a, b) steps.

exp and ln come from lookup tables built into the logic as fixed gates, not from stored data
or an iterative algorithm: exp(x) = 2^n * 2^f with 2^f from a 512-entry table, and
ln(y) = (E + log2(1.m)) * ln 2 with log2(1.m) from a 128-entry table. One floating-point
subtraction, rounded to nearest even, joins them. A four-stage pipeline does one eml in four
clock cycles.

Accuracy: exp(x) and ln(y) alone are within 1 ulp of the correctly rounded bfloat16 answer
everywhere (over 99% exact). When exp(a) and ln(b) nearly cancel, the error is up to 0.12% of
the larger term. Subnormals are flushed to zero; ln of a negative number gives NaN.

## How to test

Send bytes on ui[7:0], each taken on a rising edge of uio[0] (hold each strobe level for at
least two clock cycles). Command byte: bits [7:6] opcode, bits [3:0] word d.

| Opcode | Command | Following bytes |
|--------|---------|-----------------|
| 00 | nop | none |
| 01 | write d | high byte, low byte of the bfloat16 value |
| 10 | show d | none: uo[7:0] shows word d (uio[1]=0 high byte, 1 low byte) |
| 11 | eml d | one byte {a, b}: mem[d] <- exp(mem[a]) - ln(mem[b]) |

Example, e: send 0xC3 then 0x00 (mem[3] <- eml(1, 1)), then 0x83 to show word 3. uo reads
0x40 with uio[1]=0 and 0x2E with uio[1]=1: 0x402E = 2.71875.

uio[2] (busy) is high while an operation is in progress; uio[3] is high while a command still
expects data bytes.

## External hardware

None. The RP2040 on the demo board can drive the byte protocol.
