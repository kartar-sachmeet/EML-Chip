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
