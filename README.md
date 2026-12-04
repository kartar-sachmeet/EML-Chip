# EML compute-in-memory chip

A 16-word bfloat16 memory whose one operation runs in place:

    mem[d] <- eml(mem[a], mem[b]) = exp(mem[a]) - ln(mem[b])

Word 0 is fixed at 1.0. With that constant, eml builds every elementary function, so the chip
evaluates any of them as a short list of (d, a, b) steps:

| Function | Program |
|----------|---------|
| e | eml(1, 1) |
| exp(x) | eml(x, 1) |
| ln(x) | eml(1, eml(eml(1, x), 1)) |
| x - y | eml(ln x, exp y) |

exp and ln are lookup tables built into the logic as fixed gates, the same idea as the
hardwired classifier's weights. There is no multiplier and no iterative algorithm.

## Layout

| Path | Contents |
|------|----------|
| `model/eml_model.py` | Bit-exact integer model; the single source of every table entry and constant |
| `model/generate_rtl_tables.py` | Generates the exponential bitplanes, constant-product lookup tables, and constants header |
| `model/accuracy_report.py` | Error against correctly rounded bfloat16, in ulps |
| `rtl/eml_unit.v` | Four-stage eml pipeline |
| `rtl/eml_compute_memory.v` | The memory, byte protocol, and reset and input synchronisers |
| `sim/eml_unit_tb.v` | Streams model vectors through the unit |
| `tinytapeout/` | Tiny Tapeout GF180 project (protocol in `tinytapeout/docs/info.md`) |

The 20 MHz, 2×2 GF180 layout has a [physical signoff checkpoint and replay instructions](tinytapeout/signoff/README.md).

## Commands

    make simulate-unit      # RTL against the model: specials, all exp and ln inputs, 200k random pairs
    make accuracy           # ulp error report
    make test-tinytapeout   # cocotb tests of the pin-level design, including the programs above

## Accuracy

exp(x) and ln(y) alone are within 1 ulp of the correctly rounded answer for every input, and
exact for over 99%. When exp(a) and ln(b) nearly cancel, the error is at most 0.12% of the
larger term. Programs compound this, because each step rounds to bfloat16's 8 significant
bits. ln(x) built from three steps is off by up to about 0.01 in absolute terms (ln 2 comes out
as 0.6875), which is large relative to ln(x) when x is near 1.
