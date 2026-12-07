# EML-SIMT: a GPU-style processor whose only arithmetic is eml

Every operation of a language model (multiply, add, divide, exp, sqrt, GELU, softmax, layer norm)
is compiled to `eml(a, b) = exp(a) − Log(b)` gates using the gadgets from the EML experiment.
The processor runs those gates the way a GPU runs a kernel: thousands of threads execute one
program, grouped into warps that share an instruction stream, on lanes that hide their own
pipeline latency by interleaving threads.

All figures come from scripts in `model/` run on the experiment's circuits:

| Script | Measures |
|---|---|
| `analyse_experiment_circuits.py` | parallelism, depth and complex-valued gates per circuit |
| `precision_sweep.py` | output error against significand width |
| `run_experiment_circuits.py` | schedules, register slots and error on the bit-exact model |
| `workload_analysis.py` | constant, weight-only and per-token gates |
| `throughput_model.py` | gates per token, weight bytes per token, lanes a memory system can feed |

## 1. What the workload demands

1. **Complex arithmetic.** Except x·y, x+y and sinh, every gadget passes through complex values
   (principal `Log`). The eml unit is complex: two parts per value.
2. **24-bit significands, 11-bit exponent ("e11m23", 35 bits per part).** A transformer block
   amplifies per-gate rounding by up to ~1,000×: with 16-bit significands its output drifts by
   2e-2. The bit-exact model (`complex_eml_model.py`) keeps the compact transformer block within
   4e-5 of exact, and every gate within 1 ulp of the larger term (worst 0.92 ulp over 120,000
   operands, `complex_accuracy_report.py`). The exponent is a double's
   because the experiment's total gadgets pass through values up to 2^1003; with fp32's 8-bit
   exponent 3 of 8 transformer-block inputs overflowed. Exponent bits cost adders, not
   multipliers, and 35 bits fit one 36-bit block-RAM word.
3. **Compact gadgets, not total ones.** The total (zero-safe) gadgets rely on the experiment's
   Arb evaluator, whose exponent is unbounded: the total GELU computes e^10652 for x = -3, so
   in plain double it is wrong for 16 of 32 inputs (softmax 21/32, layer norm 5/32). The chip
   fails exactly where double fails, never elsewhere. Compact gadgets pass all inputs in double
   and on the chip, and need 5.5× fewer gates; the compiler uses them and guards their excluded
   points (such as zero operands) explicitly.
4. **Chains, not width, inside one circuit.** Most circuits have 1.4–3 independent gates per
   level. Parallelism comes from running the same program on many data elements: that is the
   SIMT model.
5. **A multiply-accumulate costs 17 to 94 gates.** Dot products cost 17 gates per term with the
   compact gadgets and 94 with the total (zero-safe) ones. Of the 94, 25 depend only on the
   weight and can be precomputed, leaving 69, at the price of storing two values per weight.
6. **So the machine is compute-bound.** Each weight read feeds 17–94 gates of work. On the
   ULX3S's 16-bit SDRAM (~200 MB/s), memory keeps about 10–14 lanes at 100 MHz busy when decoding
   one sequence (batch 1). Fewer lanes than that are compute-bound; batching sequences raises the
   number of lanes memory can feed linearly.

Consequences for the design:

- Spend area on lanes, not caches. Weights stream from memory once per token batch through a
  small double-buffered staging buffer; there is no cache hierarchy.
- The arithmetic choice matters more than the hardware: compact gadgets need 5.5× fewer gates
  than total ones. The compiler uses compact gadgets wherever their excluded points cannot occur
  and total ones elsewhere.
- Pre-transforming weights (storing frontier values instead of raw weights) wins only while
  compute-bound: it saves 27% of gates and quadruples weight traffic (two complex values instead
  of one real). The compiler decides per layer from the roofline.

## 2. Hierarchy (CUDA terms in brackets)

```
Device ──── global memory (SDRAM/DDR): weights, KV cache, activations
  │           DMA engine: weight tiles → staging buffers, double-buffered
  ├── EML multiprocessor 0 [SM]
  │     instruction memory + sequencer (uniform control: loops, addresses)
  │     uniform registers [constant memory]: broadcast operands (x[j] in a matvec, folded constants)
  │     staging buffer [shared memory]: the weight tile being consumed
  │     lane 0 … lane S−1 [CUDA cores], each:
  │         complex e11m23 eml pipeline, latency L
  │         register file: W threads × R slots [registers]
  │         load/store port to the staging buffer
  └── EML multiprocessor 1 …
```

- **Thread**: one output element (one row of a matvec, one element of an activation) of one
  sequence. Holds R complex slots.
- **Warp**: S lanes × W threads. The sequencer issues one instruction per cycle; each lane runs it
  for its W threads on consecutive cycles. With W ≥ L every result is back before the same thread
  needs it, so chains (dot-product accumulation) run at full rate without forwarding stalls.
- **Multiprocessor**: S lanes share one sequencer, one instruction memory, the uniform registers
  and the staging buffer. Adding multiprocessors adds independent instruction streams (different
  layers, heads or sequences).

## 3. Instruction set

| Instruction | Effect (per thread unless marked) |
|---|---|
| `EML d, a, b` | `r[d] ← exp(a) − Log(b)`; `a`, `b` are a slot, a uniform register or the constant 1 |
| `LDW d, tile[i]` | `r[d] ←` staging-buffer element `i + thread × stride` |
| `LDU u, tile[i]` | uniform: `u[u] ←` staging-buffer element `i` (broadcast to all threads) |
| `ST d, global[addr]` | write `r[d]` out (activations, KV cache) |
| `LOOP n` / `END` | uniform: repeat the block n times; the loop counter feeds addresses |
| `WAIT tile` | uniform: block until the DMA has filled the next staging buffer |

The compiler lowers each model operation through the experiment's gadgets (`mul_tree`,
`add_tree`, …) into `EML` sequences, folds constant subtrees, decides weight pre-transformation,
list-schedules within the latency budget and allocates slots (already working:
`model/eml_compiler.py`).

A matvec `y = W x` maps to one thread per output row: `x[j]` is broadcast through a uniform
register, `W[i][j]` arrives through the staging buffer, and the accumulation chain is hidden by
the W threads of a warp.

## 4. One lane on the first FPGA (AMD Artix-7 XC7A100T, Digilent Arty A7-100T)

The lane is RTL in `rtl/lane/`, bit-exact with the model: `make simulate-lane` streams 161,458
operand sets (the accuracy families, every pairing of special and boundary values, random words)
through it at one per cycle and compares every result word and every intermediate.
`make synthesize-lane` maps it with Yosys `synth_xilinx`:

| Resource per lane | Used | XC7A100T | Lanes it allows |
|---|---|---|---|
| DSP48E1 | 44 | 240 | 5 |
| LUTs | ~10,800 | 63,400 | 5, before the multiprocessor and DDR3 controller |
| Flip-flops | ~7,300 (+1,500 SRLs) | 126,800 | 17 |
| RAMB18 | 17 | 270 | 15 |

So the Arty holds **4 lanes** with room for the sequencer, register files and the DDR3
controller; 5 fit by DSPs but leave too few LUTs. The Nexys Video's XC7A200T (740 DSP,
134,600 LUTs) holds about 10.

Where the 44 slices go: six 30 × 30 wide products (2 each, the low 6-bit chunk in LUTs), six
table evaluations (3 each: c2·f and slope·f), the constants log2 e, 1/2π and ln2/2 (3, 3, 2),
the two squares of |b|^2 (2 each) and smaller × 1/larger (2). `pipelined_multiplier` tiles every
product onto 25 × 18 slices itself; left to Yosys the same lane took 73.

The pipeline (`eml_lane_schedule.vh`) is 49 cycles: exp(a) in 31, Log(b) in 45 (the arg path,
reciprocal → ratio → atan → octant fold, is the longest), then the two roundings. A lane is busy
every cycle when it interleaves at least 49 independent gates, so a warp needs W ≥ 49 threads;
with 64 contexts the circuit runner (`run_experiment_circuits.py`) keeps 4 lanes at 3.99
gates per cycle on attention and on the transformer block.

Clock: every stage is at most one DSP product, one carry chain of up to 82 bits or a two-stage
normalise, which is the budget of a 100 MHz Artix-7 design, but the open flow stops at
synthesis. Vivado's free edition gives the real Fmax.

Projected: a TinyStories-1M-class model (8 layers, width 64) with compact arithmetic needs 11 M
gates per token, 0.11 lane-seconds: about 36 tokens per second on the Arty's 4 lanes at
100 MHz, about 90 on the Nexys Video's 10.

## 5. Build order

1. ~~Complex eml model (quadratic-interpolated tables) with accuracy checks~~: done,
   `complex_eml_model.py`, `complex_accuracy_report.py`.
2. ~~One lane in RTL, bit-exact against the model; Artix-7 synthesis~~: done, `rtl/lane/`,
   `make simulate-lane`, `make synthesize-lane`. Open: Vivado place and route for Fmax.
3. Multiprocessor: sequencer, register file with W×R threads, uniform registers, staging buffer;
   the compiler emits its instruction set; cycle simulation of a matvec and of a transformer block.
4. DMA and DDR3 controller, host link, and a TinyStories-class model end to end on the board.
