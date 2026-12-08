# Cross-Space Handoff from `eml-chip` (`t16` on Mac) to `ExperimentEML` (`zenbox/t3y`, Mathematics / 4)

**Bottom-Line Verdict:** **The standalone digital AI / GPU-replacement chip idea (`eml-chip` vs RTX 4090) is DEAD unless we pivot.**

Across four rounds of external dual-partner hardware/ML audits and decisive equal-bit-width hardware + 32,768-token GPT-2 kill-tests completed today (`v0.4.0-equal-bitwidth-verified`), we proved rigorously that forcing `eml(a, b) = exp(a) - ln(b)` or log-domain arithmetic (LNS) to compete on **dense digital CMOS matrix multiplication (`Y = X W^T`)** only buys a **~2.9% generic-gate difference (`79,720 GE` vs `82,067 GE`)** and ties `OCP MXFP8 E4M3` in perplexity (`32.90` vs `32.98`), while losing to offline-calibrated `SmoothQuant INT8` (`32.08`) and while 80%+ of chip energy is spent in SRAM/DRAM data movement anyway.

Below is **(I) Everything we built, tested, and discovered today in `eml-chip`**, followed by **(II) The complete strategic pivot analysis for `ExperimentEML`: where the mathematics of `eml(a, b)` genuinely wins outside chips, and the 48-hour kill-test protocol to prove it.**

---

## Part I — Complete Findings from Today's 4-Round `eml-chip` Audit & Kill-Tests

### 1. Equal-Footing RTX 4090 Roofline & Why "Beating a 4090" Failed
- Under identical sustained DRAM bandwidth efficiency (`45%`) and KV-cache accounting (`model/throughput_model.py`), an **NVIDIA RTX 4090 (`1,008 GB/s`, `450 W`, `~1,321 TOPS` INT4 / `660.6 TOPS` INT8)** beats our projected `512 GB/s` target chip by **`~2×` on raw single-stream `tok/s`** (`120.7` vs `61.3 tok/s` on Llama-3 8B INT4).
- In a standard Transformer, **92–96% of operations are plain linear `W·x` multiply-adds**; `exp`/`ln` nonlinearities (`softmax`, `GELU`/`SiLU`, `RMSNorm`) are `< 8%` of ops (Amdahl's law caps any SFU speedup).
- Attempting to do linear `W·x` inside an **All-LNS16 FMAC lane** (`rtl/eml_lns_unit.v`, even after compressing the bipartite `ADD`/`SUB` tables `23.7×` from `262 kbit` down to `11.03 kbit` and fixing a `200×` softmax KL bias regression down to `1.73e-5` via unbiased RNE rounding) required **`11,476 GE` per lane** (`9.9×` larger than a `1,159 GE` `INT8` MAC!) and a 4-cycle accumulation feedback loop.
- Switching to **Log-Multiply + INT32-Accumulate** (`rtl/lns_mul_int32_pe.v`, `1,189 GE`, `0` DSPs) + an **`8×8` output-stationary systolic array** (`rtl/lns_int32_systolic_8x8.v`, `81.0%` sustained utilization, cutting SRAM reads `11.4×` from `4.00` to `0.35 B/MAC`) solved the gate bloat and SRAM energy — **but spatial data reuse (`0.35 B/MAC`) is a property of systolic arrays, NOT of LNS; an `INT8` or `FP8` systolic tile of the same shape gets the exact same data-movement savings.**

### 2. Decisive Hardware Isolation: Same-Shape `W8A8` Complete `8×8` Systolic Tiles (`rtl/same_shape_tiles.v`)
We built and simulated bit-for-bit (`256/256` INT32 accumulators exact, `0` mismatches in Icarus Verilog 13.0) four complete `8×8` `W8A8` OCP-MX (`block=32`, shared `E8M0` scale) tiles with **identical** systolic registers, readout muxes, **8× streaming `BF16 → MX8` input converters**, and **streaming 8-wide `E8M0` block-max trackers**, synthesized in the **exact same Yosys 0.71 flow**:

| Complete `8×8` `W8A8` Tile (incl. 8× `BF16→MX8` + `E8M0` Block-Max) | `xc7` DSP48 | `xc7` LUTs | `xc7` FFs | Generic NAND2 GE `[SYNTHESIZED]` | Ratio vs `MXINT8` / `MXFP8` |
|---|---:|---:|---:|---:|---|
| `mxint8_tile_8x8_complete` | 64 | 3,450 | 3,144 | `95,422 GE` | `1.000×` INT8 |
| `mxfp8_tile_8x8_complete` (`E4M3`) | 0 | 10,386 | 3,144 | `82,067 GE` | `0.860×` INT8 / `1.000×` MXFP8 |
| `mxlns8_tile_8x8_complete` (`Q3.4`, 16-entry LUT) | 0 | 9,066 | 3,144 | `79,128 GE` | `0.829×` INT8 / `0.964×` MXFP8 |
| **`mxlns8_q4_3_tile_8x8_complete` (`Q4.3`, 8-entry LUT)** | **0** | **9,034** | **3,144** | **`79,720 GE`** | **`0.835×` INT8 / `0.971×` MXFP8 (`-13.0%` LUTs)** |

### 3. Decisive Software Isolation: 32,768-Token Pretrained GPT-2 (124M) Equal-Bit-Width Kill-Test (`model/format_kill_test.py`)
We evaluated OpenAI GPT-2 (124M) across **32,768 WikiText-2 test tokens (`32 × 1,024`)** with **`100%` of linear & attention MACs quantized — INCLUDING `lm_head` (`wte.weight`, `50,257 × 768`, `31%` of MACs)** and `QK^T` / `Attn @ V`, calibrated on `2,048` disjoint full-context tokens:

| Format (`100%` of MACs quantized incl. `lm_head` & `QK^T`/`AV`) | 32k PPL `[SIMULATED]` | vs `FP16` | Top-1 Acc | Honest Verdict |
|---|---:|---:|---:|---|
| **Reference:** `FP16` (all layers incl. `lm_head`) | `31.3031` | `+0.00%` | `38.20%` | Baseline |
| `W8A8`: `FP8 E4M3` (per-ch W / per-tok A, no block scale) | `64.4259` | `+105.81%` | `32.32%` | Crushed by GPT-2 `ln_f` `col 496 = 289.1` outlier |
| **`W8A8`: `SmoothQuant INT8` (`α=0.5`, 2k-tok calibrated)** | **`32.0844`** | **`+2.50%`** | **`37.80%`** | **Best overall `W8A8` (offline channel migration)** |
| `W8A8`: `OCP MXINT8` (`block=32`, `E8M0` shared scale) | `34.5251` | `+10.29%` | `37.11%` | Loses `5.1` pct pts to `MXLNS8 Q4.3` & `MXFP8` |
| `W8A8`: `OCP MXFP8 E4M3` (`block=32`, `E8M0` shared scale) | `32.9775` | `+5.35%` | `37.82%` | Standard OCP block-float rival |
| `W8A8`: `MXLNS8 Q3.4` (`block=32`, `E8M0`, 16-entry LUT + EML) | `38.4072` | `+22.69%` | `35.75%` | `8`-octave range underflows tails |
| **`W8A8`: `MXLNS8 Q4.3` (`block=32`, `E8M0`, 8-entry LUT, FP32 NL)** | **`32.8987`** | **`+5.10%`** | **`37.97%`** | **Best uncalibrated MX `W8A8` (`-0.25%` vs `MXFP8`)** |
| **`W8A8`: `MXLNS8 Q4.3` (`block=32`, `E8M0`, 8-entry LUT + `BF16` EML)** | **`32.9311`** | **`+5.20%`** | **`37.89%`** | **Matches `MXFP8` w/ `0` DSPs + hw EML softmax/GELU** |
| **`W4A8`: `GPTQ+AWQ INT4` (`block=32`, `FP16` sc) `× MXFP8 A`** | **`34.9234`** | **`+11.57%`** | **`36.87%`** | **Best `W4A8` (Hessian Cholesky error feedback)** |
| `W4A8`: `AWQ OCP MXFP4 E2M1` (`block=32`, `E8M0`) `× MXFP8 A` | `43.4876` | `+38.92%` | `34.41%` | Beats `MXLNS4` at `block=32, E8M0` |
| `W4A8`: `AWQ MXLNS4` (`block=32`, `E8M0`) `× MXLNS8-Q4.3 A` | `95.0372` | `+203.60%` | `26.80%` | Coarse 4-bit log grid fails at `block=32, E8M0` |
| `W4A8` (`b16`): `AWQ NVFP4 E2M1` (`block=16`, `FP8` sc) `× MXFP8 A` | `35.6015` | `+13.73%` | `37.15%` | Fine-grained `block=16` `FP8` group scale |
| `W4A8` (`b16`): `AWQ NVLNS4` (`block=16`, `FP8` sc) `× MXLNS8-Q4.3 A` | `35.6976` | `+14.04%` | `36.85%` | Statistical tie with `NVFP4` (`+0.31` pct pt) |

*(Key diagnostic discovery along the way: `MXLNS8 Q3.4` failed because `8` octaves flushed tails `< amax/235` to zero, whereas **`MXLNS8 Q4.3`** (`1s + 4i + 3f` = `16` octaves matching `E4M3`, needing only an **8-entry `exp2` LUT**) gives uniform `±4.43%` max relative quantization step everywhere vs `E4M3`'s `±6.25%` bin-bottom step. Even so, `32.90` vs `32.98` and `79.7k` vs `82.1k GE` is NOT enough to justify building a custom digital AI ASIC!)*

---

## Part II — Full Strategic Pivot Analysis: Where Does `eml(a, b)` Mathematics Actually Win?

### Why Digital AI Chips Were the Wrong Medium for `eml`
In digital CMOS, binary `+` and a `4×4` mantissa multiply (`MXFP8`) are native to NAND gates (~25–150 gates), whereas `exp` and `ln` are unnatural and require lookup tables. Trying to beat an RTX 4090 on `Y = X W^T` forced `eml`/LNS onto the **one** problem (`+` and `×`) where standard digital logic is already near-optimal.

*(The only two narrow hardware niches that genuinely survive without a $20M ASIC gamble are: **(a)** licensing `mxlns8_q4_3_tile_8x8_complete` as `0-DSP` soft IP for FPGAs whose DSP columns are already 100% full, and **(b)** sub-microwatt weak-inversion analog sensors like `analog/az_softmax4_mc.spice`, where a subthreshold MOSFET's physics **is** $I_D \propto e^{V_G}$ and $V_G \propto \ln I_D$).*

### Where Does $\operatorname{eml}(a, b) = \exp(a) - \ln(b)$ Win *Without* Chips?

Stop looking at places where **FLOPs** are the bottleneck. Look at software and mathematical domains where **having 15 different operators (`+`, `-`, `×`, `÷`, `exp`, `log`, `pow`, `sin`, `cos`, `tanh`, ...)** is the bottleneck, and collapsing all of closed-form mathematics into **one uniform smooth binary gate** changes the problem structure:

#### 1. Differentiable Symbolic Regression / Scientific Formula Discovery *(Strongest Software Candidate — Directly Builds on `ExperimentEML`!)*
- **The bottleneck today:** Symbolic regression tools (PySR, Eureqa, genetic programming) search over a discrete, jagged tree of incompatible unary/binary operators and constantly crash on domain errors (`log(-x)`, `sqrt(-x)`, `x / 0`). Continuous relaxations (EQL, KAN) either need huge heterogeneous basis banks or output un-interpretable splines instead of exact formulas.
- **Why `eml` has structural leverage:** Because `{1, eml}` over $\mathbb{C}$ generates every elementary function (including trig via complex phase), **and `ExperimentEML` already has a working EML-to-SymPy/LaTeX decompiler (`eml/decompiler.py`) + 635-law Lean-4 rewrite/simplification book**:
  1. Every closed-form law of depth $L$ is just **sparse routing weights** on a completely homogeneous DAG of identical complex `eml` nodes.
  2. Over $\mathbb{C}$ (Riemann sheet), **`eml(a, b)` has almost no domain crashes** during gradient descent (`ln(-x) = ln|x| + iπ` is smooth away from `0`), allowing smooth backpropagation to discover exact formulas that real-valued discrete search cannot reach without crossing singularities — and then `eml/decompiler.py` lifts the discovered `eml` DAG straight into clean human textbook equations!
  3. Every node has one tiny, exact Jacobian: $\partial_a \operatorname{eml} = e^a$, $\partial_b \operatorname{eml} = -1/b$.

#### 2. Zero-Knowledge Proofs (ZK-SNARKs) & FHE for Transcendental Math (DeFi / Risk / ZKML)
- **The bottleneck today:** In ZK proof systems using lookup arguments (Halo2, Plonky3, Lasso/Jolt), CPU speed is irrelevant — **prover memory scales with the number of distinct lookup tables and custom gate constraints**. Proving Black-Scholes option pricing, actuarial risk, `softmax`, `logsumexp`, or constant-mean AMM curves ($x^w y^{1-w} = k$) normally requires separate lookup tables or high-degree polynomial approximations for `exp`, `ln`, `div`, `sqrt`, and `pow`.
- **Why `eml` has structural leverage:** It compiles *every* elementary/transcendental workflow into **repeated lookups against a single certified `(exp, ln)` table** — using the exact 16-bit table compression and 256-bit Arb certificates already built in `eml_model.py` and `eml-certify` (plus `ExperimentEML`'s Lean-4 DAG minimizer to shrink gate count before proving!).

#### 3. Formal Verification & Certified Safety-Critical Math (Lean 4 / Avionics / Medical)
- **The bottleneck today:** Certifying floating-point transcendental code in Coq/Lean 4, DO-178C avionics, or SMT solvers (`dReal`, `Gappa`) requires proving dozens of bespoke range-reduction and Taylor-remainder theorems per elementary function.
- **Why `eml` has structural leverage:** On $\mathbb{R} \times \mathbb{R}_{>0}$, $\operatorname{eml}(a, b)$ is **strictly increasing in $a$ and strictly decreasing in $b$**. That means exact interval image computation on $[a_-, a_+] \times [b_-, b_+]$ needs **zero critical-point search**:
  $$\operatorname{eml}([a_-, a_+], [b_-, b_+]) = [\operatorname{eml}(a_-, b_+),\; \operatorname{eml}(a_+, b_-)]$$
  One formally verified `eml` kernel in Lean 4 + Arb automatically certifies every compiled elementary program (subject to testing interval dependency growth against native interval arithmetic).

#### 4. Positivity-Preserving Stiff / Quantum / Non-Commuting Operator Flows
- Wherever the state **must** remain strictly positive or unitary (chemical master equations, Fokker-Planck densities, radiative transfer, Lindblad/Trotter/Grover quantum circuits — where `ExperimentEML` just found compressed 7-gate Grover & fixed-point schedules!), working natively in exponential/BCH/Pauli flows wins — **provided `eml` is used for native exp/log/unitary structure, NEVER to emulate scalar `a * b` in 11–184 gates** (note: compiling a 1D Heat Kernel into 184 pure-EML scalar gates is cool as a universality proof, but on a CPU/GPU native `exp(-x^2/(4t))/sqrt(4*pi*t)` is 5 hardware ops — don't mistake universality demos for speedups!).

---

### The Ruthless 48-Hour Kill-Test Protocol (Do This Before Building More Infrastructure!)

1. **The "No Fake Multiply" Filter:** If a proposed product requires compiling plain `a + b` or `a * b` into multi-step `eml` trees for $>20\%$ of its work (including evaluating 184-gate pure-EML scalar trees on standard CPUs/GPUs), **reject it as a performance play immediately**. `eml` universality only pays off when **operator homogeneity** (symbolic discovery, ZK single-table circuits, Lean-4 proof compression), **non-commuting circuit compression** (quantum gate synthesis where fewer gates = higher hardware fidelity!), or **subthreshold analog physics** is the metric that customers pay for.
2. **Three Immediate 48-Hour Equal-Footing Shootouts for `ExperimentEML`:**
   - **Shootout A (Complex-EML Differentiable Symbolic Regression + Decompiler vs PySR & KAN):** Pit a 200-line complex-`eml` sparse/Gumbel DAG learner + `eml/decompiler.py` head-to-head against **PySR** and **KAN** on 20 **AI Feynman / SRBench** equations (with noise and negative-domain crossovers). Measure exact symbolic recovery rate and time-to-discovery.
   - **Shootout B (Quantum / Non-Commuting Gate Synthesis vs Qiskit / BQSKit):** Pit `ExperimentEML`'s GateNet / Pauli / Grover compiler head-to-head against **Qiskit `transpile(optimization_level=3)`** and **BQSKit** on real NISQ two-qubit (`CZ`/`CX`) gate count & circuit depth — because on real quantum hardware, cutting 22% of gates directly improves physical fidelity!
   - **Shootout C (ZK Single-Table `eml` Transcendentals vs Halo2 / LogUp Multi-Table):** Count total lookup table rows + prover time for Black-Scholes / Softmax / AMM pricing via one 16-bit certified `eml` table + Lean-compressed `eml` DAGs vs standard multi-table or polynomial ZK circuits.

---

## Part III — Digital Niche Killswitches & Analog Archival Closure (2026-12-07 / 2026-12-08)

All remaining hardware candidates in `eml-chip` have been tested and **archived as clean negative results** (a reliable `≥ 5×` hardware advantage was not demonstrated).

### 1. All 6 Digital EML Chip Niches — KILLED
- **Long-Context Attention SFU (`MUFU.EX2`) & Edge 3DGS (`exp(-d²/2)`):** A standalone `128×7b` (`896-bit`) `bf16 exp2(x)` LUT hits `max_ulp = 1` across all `34,300` in-range `bf16` inputs in `~300–500 GE` (1 cycle) — **`13×–20×` smaller** than `eml_unit` (`6,755 GE`, 4 cycles).
- **DO-254 Space/Avionics & Complex Wave/SAR/Ultrasound:** At `FP32`-grade (`e11m23`), `eml_real_lane`/`eml_lane` stop being multiplierless (`13–44 DSP48E1`, `10,824 LUT`) and lose `~10×` to `0-DSP` formally verified `CORDIC`.
- **Log-Domain Probabilistic / Pair-HMM:** Non-negative probabilities delete `eml_unit` + `logsubexp` (`10 kbit`), leaving textbook 1995 `Log-MAP` (`5 kbit` `logaddexp`) against silicon-proven `EinChip` (CICC '26) and Illumina DRAGEN.
- **0-DSP FPGA Soft-IP (`MXLNS8 Q4.3`):** `-13%` LUTs and `0%` PPL edge over standard `OCP MXFP8 E4M3` is too marginal to justify a non-standard format.

---

## Part IV — Round-1 & Round-2 Dual-Partner Audit of the GF180MCU Softmax-Threshold Back-End (Archived Negative Result)

**Scripts & Data:** `analog/audit_softmax16_backend.py`, `analog/measure_gf180_digital_baseline.py`, `analog/softmax16_threshold_backend.spice`, `results/audited_softmax16_backend_summary.json`, `results/gf180_digital_sta_summary.json` *(superseding `analog/killtest_bet1_analog_softmax.py` and `analog/imc_softmax16_macro.py`, which used ideal bias/startup/behavioral sources and an unrepresentative baseline).*

### 1. Exact Circuit Scope & Remaining Idealizations
- **What is transistor-level:** 16-branch switched-cap auto-zeroed subthreshold NMOS softmax core (`C_az = 500 fF`), parallel PMOS calibration mirrors, 1:1 PMOS sense/copy mirrors, ratiometric NMOS threshold sinks (`W_th / W_tail = 7.6 / 32 = 0.2375`), 20 nA current-starved pre-inverters + clocked CMOS buffers (`FLAG[15:0]`), 16-input CMOS `WAKE_CPU` OR-tree, and a self-biased **6T+1C Vittoz PTAT** (`4T` loop + `2T+1C` one-shot `200 fF` POR start-up from a cold `0 → Vdd` ramp) with Pelgrom `Vth`/`W` mismatch on all analog FETs and `±1%` local / `±10%` corner poly-resistor variation.
- **What remains idealized (NOT "zero ideal"):** An **ideal `Vcm = 0.65 V` DC voltage reference**, **ideal clock voltage sources**, **fixed per-vector input resistors `R_in{k}`** (`17` poly resistors totaling `119.37 MΩ` at `p0 = 0.35`, up to `~195 MΩ` on higher-contrast vectors — not a programmable DAC/crossbar), and **no transient thermal/flicker noise simulation** or clocked regenerative latch / Schmitt trigger.
- **Physical Area — UNKNOWN (Withdrawn):** The earlier `0.0252 mm²` estimate is **withdrawn** (`5×–15×` too low: `119–195 MΩ` of GF180MCU poly resistance alone occupies roughly `0.10–0.39 mm²` before MIM caps, DNW spacing, or routing).

### 2. Full 12-Point ROC Sweep (`tt 27°C, 3.3V`, `ptat_res`, `α = 1.268` fitted at `p0 = 0.31`)
Metrics: **`Wake%`** = `max(v(wake_cpu)) > Vdd/2` anywhere in strobe; **`StrictWake%`** = `v(wake_cpu)` stayed continuously `> Vdd/2` (for `p0 ≥ 0.25`) or `< Vdd/2` (for `p0 < 0.25`) across the entire `[51.6, 57.6 µs]` strobe; **`Flags16%`** = exact 16-bit mask match at `56.4 µs` (tie rule for `TIE 0.28/0.28`: requires both `FLAG[0]=1` and `FLAG[1]=1` and `FLAG[2..15]=0`). Two-sided 95% Clopper–Pearson CIs shown in brackets (`SE ≈ 11` pct pts at `n = 20`):

| Target Case | Att / Comp / Abrt | `Wake%` [95% CI] | `StrictWake%` [95% CI] | `Flags16%` [95% CI] | `Top-1%` | `Imarg0` mean / min (nA) | `RMS` | ENOB (`0.25`/`1.0` FS) | `E` mean / med (pJ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p0 = 0.11` (noise) | `20 / 20 / 0` | `0.0%` `[0.0, 16.8]` | `100.0%` `[83.2, 100]` | `100.0%` `[83.2, 100]` | `100.0%` | `-8.85 / -11.41` | `0.0067` | `4.93 / 6.93 b` | `44.4 / 44.2` |
| `p0 = 0.15` (noise) | `20 / 20 / 0` | `0.0%` `[0.0, 16.8]` | `100.0%` `[83.2, 100]` | `100.0%` `[83.2, 100]` | `90.0%` | `-6.81 / -7.78` | `0.0077` | `4.74 / 6.74 b` | `44.6 / 45.0` |
| `p0 = 0.20` (near-) | `20 / 20 / 0` | `0.0%` `[0.0, 16.8]` | `100.0%` `[83.2, 100]` | `100.0%` `[83.2, 100]` | `75.0%` | `-4.40 / -5.78` | `0.0098` | `4.37 / 6.37 b` | `43.8 / 44.3` |
| `p0 = 0.22` (near-) | `20 / 20 / 0` | `0.0%` `[0.0, 16.8]` | `100.0%` `[83.2, 100]` | `100.0%` `[83.2, 100]` | `100.0%` | `-2.82 / -4.00` | `0.0082` | `4.63 / 6.63 b` | `44.4 / 44.7` |
| `p0 = 0.24` (edge-) | `20 / 19 / 1` | `5.3%` `[0.1, 26.0]` | `94.7%` `[74.0, 99.9]` | `94.7%` `[74.0, 99.9]` | `100.0%` | `-2.16 / -3.32` | `0.0099` | `4.37 / 6.37 b` | `52.0 / 43.8` |
| `p0 = 0.25` (thresh) | `20 / 20 / 0` | `0.0%` `[0.0, 16.8]` | `0.0%` `[0.0, 16.8]` | `100.0%` `[83.2, 100]` | `100.0%` | `-1.90 / -3.56` | `0.0106` | `4.27 / 6.27 b` | `46.3 / 45.3` |
| `p0 = 0.26` (edge+) | `20 / 20 / 0` | `15.0%` `[3.2, 37.9]` | `10.0%` `[1.2, 31.7]` | `15.0%` `[3.2, 37.9]` | `100.0%` | `-1.17 / -2.59` | `0.0106` | `4.26 / 6.26 b` | `59.9 / 44.4` |
| `p0 = 0.28` (near+) | `20 / 20 / 0` | `50.0%` `[27.2, 72.8]` | `30.0%` `[11.9, 54.3]` | `50.0%` `[27.2, 72.8]` | `100.0%` | `-0.04 / -2.30` | `0.0110` | `4.21 / 6.21 b` | `88.9 / 52.4` |
| `p0 = 0.30` (near+) | `20 / 20 / 0` | `55.0%` `[31.5, 76.9]` | `35.0%` `[15.4, 59.2]` | `55.0%` `[31.5, 76.9]` | `100.0%` | `+0.62 / -2.16` | `0.0134` | `3.93 / 5.93 b` | `118.4 / 115.7` |
| `p0 = 0.35` (wake) | `20 / 20 / 0` | `95.0%` `[75.1, 99.9]` | `95.0%` `[75.1, 99.9]` | `95.0%` `[75.1, 99.9]` | `100.0%` | `+3.59 / -0.07` | `0.0145` | `3.82 / 5.82 b` | `99.6 / 90.6` |
| `p0 = 0.45` (strong) | `20 / 19 / 1` | `100.0%` `[82.4, 100]` | `100.0%` `[82.4, 100]` | `100.0%` `[82.4, 100]` | `100.0%` | `+8.36 / +4.08` | `0.0217` | `3.23 / 5.23 b` | `68.2 / 55.3` |
| `TIE 0.28/0.28` | `20 / 20 / 0` | `75.0%` `[50.9, 91.3]` | `70.0%` `[45.7, 88.1]` | **`15.0%`** `[3.2, 37.9]` | `45.0%` | `+0.24 / -2.36` | `0.0140` | `3.87 / 5.87 b` | `158.5 / 158.3` |

- **Threshold offset & softness:** Measured 50% wake crossing sits around `p0 ≈ 0.28–0.30` (`+0.03..+0.05` above `0.25`; channel-0 delivers `~0.217 · I_tail` at nominal `p0 = 0.25` — separating incomplete RC settling, static mirror transfer error, and output resistance was not isolated with a DC `.op` control), with `σ_p ≈ 0.035–0.045` (**`~2.5 bits` of threshold resolution**).
- **No latch / mid-rail shoot-through:** Energy rises from `43.8 pJ` (`p0 = 0.20`) to `118.4–158.5 pJ` (`p0 = 0.30` / `TIE`) because there is no clocked regenerative latch or Schmitt trigger, leaving near-threshold CMOS stages partially conducting mid-rail.

### 3. 7-Corner PVT Breakdown (Separating Dead Corners & Reporting Aborts Explicitly)

| Corner | `ptat_res` `wake_p035` (`Att/Comp/Abrt`) | `StrictWake` / `Flags16` | `I_tail` / `I_th` (nA) | `E` mean / med (pJ) | `ptat_res` `noise_p015` (`Att/Comp/Abrt`) | `StrictReject` / `Top-1` | `E` mean / med (pJ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tt_27C_3v3` | `43 / 42 / 1` | **`85.7%`** / `88.1%` | `62.9 / 15.6` | `101.3 / 94.6` | `43 / 43 / 0` | `100.0%` / `83.7%` | `44.9 / 44.4` |
| **`ss_-40C_3v0` (DEAD)** | `43 / 42 / 1` | **`0.0%`** / `0.0%` | **`3.7 / 0.9`** | **`2132.5 / 2120.4`** | `43 / 43 / 0` | *(dead: 0% wake)* / `23.3%` | `2118.6 / 2114.2` |
| `ss_125C_3v0` | `43 / 43 / 0` | `97.7%` / `97.7%` | `76.5 / 18.8` | `67.2 / 60.7` | `43 / 43 / 0` | `100.0%` / `95.3%` | `53.0 / 53.2` |
| `ff_-40C_3v6` | `43 / 41 / 2` | `92.7%` / `97.6%` | `59.5 / 14.9` | `229.8 / 209.1` | `43 / 40 / 3` | `100.0%` / `82.5%` | `44.0 / 43.7` |
| `ff_125C_3v6` | `43 / 43 / 0` | `100.0%` / `100.0%` | `106.8 / 26.4` | `211.0 / 194.2` | `43 / 43 / 0` | `100.0%` / `86.0%` | `108.0 / 108.2` |
| **`fs_27C_3v3` (DEAD)** | `43 / 43 / 0` | **`0.0%`** / `0.0%` | **`13.2 / 3.3`** | `14.3 / 14.3` | `43 / 43 / 0` | *(dead: 0% wake)* / `79.1%` | `14.3 / 14.3` |
| `sf_27C_3v3` | `43 / 43 / 0` | `100.0%` / `100.0%` | `69.6 / 17.3` | `101.4 / 89.5` | `43 / 43 / 0` | `100.0%` / `83.7%` | `61.5 / 61.5` |

- **Start-up failure at 2 of 7 corners (`ss_-40C`, `fs_27C`):** `fixed_v` starts on all 7 corners (`I_tail = 46.8–108.0 nA`, `0` aborts, failing accuracy only via uncompensated temperature drift: `60.0%` wake at `ss_125C`, `20.0%` false wake at `ff_-40C`), implicating the `16× Mp_in` gate load (`~2.5 pF` vs `200 fF` one-shot `C_su`) on slow-PMOS corners (`C_su` and mirror loading were not swept independently).
- **Honest False-Wake Upper Bound (Live Corners Only):** Excluding the 2 dead corners, `noise_p015` completed **`0 / 212` false wakes (`3` aborted on `ff_-40C`)**, giving a 1-sided 95% Clopper–Pearson false-wake upper bound of **`1.40%`** (**`3.57%`** if the `3` aborts are counted as failures) — **not** `≤ 1.00%`. On `wake_p035`, the 5 live corners scored `202 / 212` (`95.3%`, 1-sided 95% error UB `7.87%`, or `9.44%` with `3` aborts=failures), and `tt_27C` alone scored `85.7%`.
- **Repeated Operation (`n = 1` trace at `tt_27C` with `±50 mV` 100 kHz ripple):** Frame 0 (Wake) **FAILED** (`0.000 V`); only 1 of the 3 passing frames was a wake (Frame 2).

### 4. Equal-Footing VCD + OpenSTA Digital Comparison & Duty-Cycling Penalty (`analog/measure_gf180_digital_baseline.py`)
Synthesized two resolution-matched 6-bit (`LSB = 0.125` logit units) designs onto **Foundry GF180MCU (`gf180mcu_fd_sc_mcu7t5v0`)**, simulated gate-level `.vcd` over the **exact 12 ROC vectors** (`12/12` exact threshold & tie decisions), and measured power in **OpenSTA 2.7.0** at both `3.30 V` and `1.80 V`:
- **`lean_wake_6b` (`WAKE_CPU` + `best_class[3:0]`, bufferless 2-pass MUX, `247` cells, `7,162.9 µm²` = `0.0072 mm²`, `34` cyc = `3.4 µs` @ 10 MHz):**
  - `1.80 V` Foundry lib: **`146.5 pJ`** @ `60 µs` frame (`leakage = 6.45 nW`) + 16-ch 5–6b SAR ADC (`10.2–51.2 pJ`) = **`157–198 pJ`** (`221–262 pJ` at a **`10 ms` duty-cycled KWS frame**!).
  - `3.30 V` Foundry lib: **`537.5 pJ`** @ `60 µs` (`leakage = 21.3 nW`) + 5–6b SAR = **`548–589 pJ`** (`760–800 pJ` at `10 ms`).
- **`full_flags16_6b` (Full `FLAG[15:0]` + `WAKE_CPU`, `418` cells, `19,647.0 µm²` = `0.0196 mm²`, `50` cyc = `5.0 µs`):**
  - `1.80 V` Foundry lib + 5–6b SAR: **`583–624 pJ`** @ `60 µs` (`760–801 pJ` at `10 ms`); `3.30 V` + SAR: **`2,081–2,122 pJ`** @ `60 µs`.
- **Analog Back-End Energy Range:** `43.8–158.5 pJ` across `tt_27C` ROC; `118.6 pJ` (`10` `tt_27C` trials at `60 µs`, `90%` strict acc, not fully settled); `67.2–229.8 pJ` (`142.2 pJ` mean) across the 5 live corners at `60 µs` (`408.2 pJ` 7-corner sensitivity mean); `182.8 pJ+` at settled `100 µs`; plus `+26–95 pJ` if external `2 pF` bitlines are charged = **`~90–390 pJ` across working continuous operating points**.
- **True Equal-Footing Energy Ratio:**
  1. **Continuous (`60–100 µs` frame):** **`~0.4×–1.4×`** vs `1.8V` `lean_wake_6b` + SAR (`~0.9×–2.1×` on corner average; `~1.5×–3.9×` vs `1.8V` `full_flags16_6b` or `3.3V` `lean_wake_6b`) — **roughly a tie or loss, well below `5×`**.
  2. **Duty-Cycled Always-On Operation (`10–20 ms` / decision, e.g. 50–100 Hz KWS):** Because start-up takes `>20–60 µs` and fails at `2/7` corners, the `~1.9 µW` analog block cannot be power-gated and burns **`19,000–38,000 pJ` (`19–38 nJ`) per decision**, losing to clock-gated `1.8V` `lean_wake_6b` + SAR (`221–262 pJ`) by **`70×–150×`** while requiring `20×–50×` more silicon area.

### 5. Final Archival Status & Cross-Repo Audit Requirement
- **`eml-chip` Status:** **ARCHIVED (Clean Negative Result Across Both Digital and Analog Tracks).**
- **Note on External `ExperimentEML` Software Candidates (`[UNAUDITED — PENDING RED-TEAM AUDIT]`):** Earlier sections of this report referenced two software candidates in the separate `ExperimentEML` repository (discrete Clifford+T synthesis and Lean-4 `EML.MonotoneIntervals`). **Neither has undergone external dual-partner red-team audit yet** — in particular, the `3.56×` / `63×–85×` T-count ratios against Qiskit Ross–Selinger must be audited for exact Clifford+T target construction, `ε` matching, and Qiskit KAK/QSD decomposition overhead, and `1.000×` interval width represents accuracy parity (TCB compression on strictly-positive intervals), not tighter bounds. Do not treat them as verified headline winners prior to independent red-team audit.
