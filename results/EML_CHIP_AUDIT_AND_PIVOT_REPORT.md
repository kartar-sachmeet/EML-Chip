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

## Part III — Final Killswitch Closure & Official 3-Survivor Mandate (2026-12-07)

All remaining hardware and software killswitches have now been executed with real tools (`ngspice-45`, GF180MCU BSIM4 `sm141064.ngspice`, `yosys`, `qiskit==2.6.3`, `bqskit==1.2.1`, `pykan==0.2.8`, `Lean 4.19.0`). **8 of 11 candidate bets are permanently retired; future work is restricted exclusively to the 3 verified winners below.**

### 1. All 6 Digital EML Chip Niches — KILLED
- **Long-Context Attention SFU (`MUFU.EX2`) & Edge 3DGS (`exp(-d²/2)`):** A standalone `128×7b` (`896-bit`) `bf16 exp2(x)` LUT hits `max_ulp = 1` across all `34,300` in-range `bf16` inputs in `~300–500 GE` (1 cycle) — **`13×–20×` smaller** than `eml_unit` (`6,755 GE`, 4 cycles).
- **DO-254 Space/Avionics & Complex Wave/SAR/Ultrasound:** At `FP32`-grade (`e11m23`), `eml_real_lane`/`eml_lane` stop being multiplierless (`13–44 DSP48E1`, `10,824 LUT`) and lose `~10×` to `0-DSP` formally verified `CORDIC`.
- **Log-Domain Probabilistic / Pair-HMM:** Non-negative probabilities delete `eml_unit` + `logsubexp` (`10 kbit`), leaving textbook 1995 `Log-MAP` (`5 kbit` `logaddexp`) against silicon-proven `EinChip` (CICC '26) and Illumina DRAGEN.
- **0-DSP FPGA Soft-IP (`MXLNS8 Q4.3`):** `-13%` LUTs and `0%` PPL edge over standard `OCP MXFP8 E4M3` is too marginal to justify a non-standard format.

### 2. Hardware Survivor #1 (`eml-chip`) — GF180MCU `N=16` Vittoz-PTAT + Parallel-AZ Analog Softmax — **PASS**
Reproducible script: `analog/killtest_bet1_analog_softmax.py` | Archived JSON: `results/bet1_analog_softmax_killswitch.json`
- Fixed non-random Monte Carlo loop in `analog/az_softmax4_mc.spice` (`sgauss(0)` + `alter`): 30-trial GF180MCU `27°C` MC verified **`9.52` bits AZ vs `6.25` bits uncalibrated** @ `0.15 µW`.
- **500 real GF180MCU BSIM4 transient SPICE runs** across **5 PVT corners** (`tt 27°C 3.3V`, `ss -20°C 3.0V`, `ss +85°C 3.0V`, `ff -20°C 3.6V`, `ff +85°C 3.6V`) with real NMOS + PMOS Pelgrom mismatch and a **real 6T Vittoz CMOS PTAT generator** (`0.28–0.43 µW`):
  - **`N=16` PTAT + parallel PMOS cal (`55 µs`):** **`7.20 b` overall ENOB**, **`6.61 b` worst-corner ENOB** (`ff -20°C 3.6V`, passes `≥ 5.5 b`), **`100.0%` Top-1** across all 5 corners, **`50.10 pJ/op`** (`0.91 µW` @ `18.2 kHz`).
  - **vs. Yosys-synthesized GF180 digital 8-bit LUT `softmax(16)` (`3,481 GE`) + 16-ch 180nm 8-bit SAR ADC (`102–205 pJ`):** **`8.7×`** lower energy at ultra-conservative `15 fJ/GE` (`1.8V`), **`21.5×–23.5×`** at standard `35 fJ/GE` (`1.8V`), and **`~65×`** at `3.3V`.
  - *(Note: Slow sequential 1-source calibration took `374.5 pJ` / `2.88×` for only `+0.06 b` worst-corner ENOB and is retired. Scope: strictly ADC-free Analog IMC / Always-On Sensor heads `N ≤ 16`, relying on Vittoz PTAT + Gilbert–Mead translinear physics rather than `eml(a,b)`.)*

### 3. Software Survivors #1 & #2 (`ExperimentEML`) — Audited Results
- **KILLED:** Complex-EML Differentiable Symbolic Regression (`0/12` OOD `≥ 0.95` vs `Real-GP` `8/12`), Single-Table ZK-SNARK LogUp (`0.01×–0.04×` pure / `0.84×–1.01×` hybrid), and NISQ `{CX, U3}` synthesis (`0/12` wins).
- **SURVIVOR #1 (Fault-Tolerant Discrete Clifford+T Quantum Synthesis):** `12` wins / `8` ties / `0` losses (`3.56×` fewer T-gates vs `Qiskit 2.6.3` Ross-Selinger + `OptimizeCliffordT`; `63×–85×` on black-box `QFT_2/Toffoli/Fredkin`; `0 T` vs `9,372–32,853 T` on 4q Shor `U_a mod 15`).
- **SURVIVOR #2 (Lean-4 Single-Lemma Monotone `eml` Interval Certification):** `EML.MonotoneIntervals` builds with zero `sorry`, hitting `10/10` exact `1.000×` native width on strictly-positive FPBench/ML/Physics benchmarks with a `33-line` TCB + 635 Lean-4 rewrite laws.

### 4. Active Roadmap (Only What Works)
1. **`eml-chip` (Analog Silicon):** Add 16-ch comparator / IMC bitline interface to `analog/killtest_bet1_analog_softmax.py` and lay out a compact GF180MCU / Tiny Tapeout analog macro for `N=16` Vittoz-PTAT + Parallel-AZ Softmax.
2. **`ExperimentEML` (FT Quantum):** Scale `GateNet` to 3-qubit Clifford+T (`8×8` unitaries) and benchmark vs PyZX / T-par / Qiskit Ross-Selinger.
3. **`ExperimentEML` (Formal Verification):** Add computable `Float`/rational interval reflection (`eml_bound` tactic) on top of `EML.MonotoneIntervals`.

---

## Part IV — Dual-Partner Analog Audit & Final Hardware Closure (2026-12-08)

An external dual-partner audit (Claude + GPT) identified critical methodological flaws in both `analog/killtest_bet1_analog_softmax.py` (cited in `v0.5.0`) and the initial `analog/imc_softmax16_macro.py` prototype:
- Ideal behavioral `B_imc` input multiplication cancelling temperature by construction; ideal DC `Ibias`/`Ical` sources and ideal `I_pt_kick` startup pulse; 5T (not 6T) PTAT; partial mismatch coverage (omitting PTAT/tail/sense-diode devices); in-sample `α` calibration; wide-margin (`p0 = 0.473`) test vector that could not fail; omitted `2 pF` bitline charging energy (`26–95 pJ`); full-softmax digital baseline instead of threshold-only; and `phi_ev`/`phi_cmp` extending past the `60 µs` energy window.

### Re-Built & Re-Run Without Cheats (`analog/audit_softmax16_backend.py`, `1,052` GF180MCU BSIM4 Runs)
We renamed the block accurately to **16-Channel Auto-Zeroed Subthreshold Softmax-Threshold Back-End** (`analog/softmax16_threshold_backend.spice`), eliminated **all** ideal bias sources, startup pulses, and `B`-sources (using a real self-biased **6T+1C Vittoz PTAT** = 4T loop + 2T+1C zero-static-power POR start-up from cold `0 → Vdd` ramp mirroring `I_tail`/`I_cal`/`I_th`), injected **100% Pelgrom mismatch on every analog FET + resistors**, calibrated `α` out-of-sample on `p0 = 0.31`, enforced strict back-to-back `60 µs` windows with full-window glitch detection, and synthesized a minimal **threshold-only digital baseline** (`digital_softmax_thresh16_8b.v`, `2,944 GE`, no multiplier/reciprocal LUT) in Yosys. Full archived JSON: `results/audited_softmax16_backend_summary.json`.

#### Honest Audited Findings (Reporting Every Failure Loudly)
1. **Decision-Boundary ROC Sweep (`tt 27°C`, `240` runs, 100% FET+R mismatch, real PTAT-resistor input stage):**
   - Clean `0.0%` wake for `p0 ≤ 0.22` (`Imarg0 = -8.85` to `-2.82 nA`, `~44 pJ`), `5.3%` at `0.24`, **`50.0%` at `0.28`** (`+0.03` threshold shift from input-stage Early effect / RC settling), `95.0%` at `0.35` (`Imarg0 = +3.59 / -0.07 nA`, `99.6 pJ`), `100.0%` at `0.45` (`Imarg0 = +8.36 / +4.08 nA`, `68.2 pJ`); adversarial 2-way tie `0.28/0.28`: `75.0%` wake, `15.0%` exact both-flags, `45.0%` Top-1.
   - Honest ENOB vs `0.25` threshold full-scale: **`3.23–4.93 bits`** (`5.23–6.93 bits` vs `1.0` FS).
2. **7-Corner Industrial/Automotive PVT (`tt`, `ss -40/+125°C`, `ff -40/+125°C`, `fs`, `sf`, `812` runs):**
   - **`ptat_res` (`301` trials/scenario):** `noise_p015` = **`298/298` (`100.0%`, 95% err UB `≤ 1.00%`, Top-1 `76.2%`)**, **BUT `wake_p035` = `202/297` (`68.0%`) — FAILS on `ss -40°C` (`0.0%`, `I_tail = 3.7 nA`, `2,132 pJ`) and `fs 27°C` (`0.0%`, `I_tail = 13.2 nA`)** because hanging `16× Mp_in` directly on `pt_g2` starved the `200 fF` POR start-up!
   - **Uncompensated `fixed_v` control (`105` trials/scenario):** Starts cleanly on all 7 corners (`I_tail = 47–108 nA`), **BUT** suffers real temperature drift: `wake_p035` drops to **`60.0%` at `ss +125°C`** (`Imarg0 = -0.31 nA`) and `noise_p015` suffers **`20.0%` false wakes at `ff -40°C`**, proving PTAT compensation is genuinely required over `-40°C..+125°C`.
3. **4-Frame Back-to-Back Alternating (`60 µs`) + `±50 mV` 100 kHz PSRR Ripple:**
   - Frame 0 (Wake): **FAIL** (`0.000 V`, still settling from `pt_g2` startup load); Frames 1 (Noise), 2 (Wake, `3.251–3.350 V`), 3 (Noise, `0.000 V`): **PASS** (zero glitches once settled).
4. **Equal-Footing Energy & Frame-Time Dependence:**
   - `T_frame = 30 µs`: **FAIL (`0.0%` wake — too fast to settle)**.
   - `T_frame = 60 µs`: `90.0%` wake, **`118.6 pJ`** (`1.98 µW`); `T_frame = 100 µs`: `100.0%` wake, **`182.8 pJ`** (`1.83 µW`).
   - vs. Equal-Task Yosys Threshold-Only Digital (`2,944 GE`, `283–660 pJ` @ `1.8V`) + 16-ch 180nm 8-bit SAR ADC (`82–205 pJ`) = **`365–864 pJ`**:
     - Back-end only (shared IMC bitlines): **`2.0×–7.3×`** (`3.1×–7.3×` at `60 µs`, `2.0×–4.7×` at `100 µs`).
     - Counting external `2 pF` bitline charging (`+26–95 pJ`): **`1.3×–6.0×`** (and near `~1×` if digital skips the 322-DFF register bank or moves to an advanced node).

### Final Portfolio Verdict (Post-Audit)
- **Hardware (`eml-chip`):** **Bet 1 FAILS the `≥ 5×` decisive-win hardware gate once all ideal cheats are removed.** It is a valid `~1.8 µW` GF180MCU analog research block (`~2×–5×` at `180nm` with `ss_-40C`/`fs` startup and `+0.03` threshold-shift issues remaining), **not** a decisive silicon moat. **All hardware chip bets in `eml-chip` are now archived as completed research.**
- **Active Future Work — Strictly the 2 Verified `ExperimentEML` Software Survivors:**
  1. **Fault-Tolerant Discrete Clifford+T Quantum Synthesis** (`3.56×` fewer T-gates on 2q unseen, `63×–85×` on black-box unitaries vs `Qiskit 2.6.3` Ross-Selinger) → scale `GateNet` to 3-qubit Clifford+T vs PyZX / T-par.
  2. **Lean-4 Single-Lemma Monotone `eml` Interval Certification** (`EML.MonotoneIntervals`, zero `sorry`, `33-line` TCB, `10/10` exact `1.000×` native width on strictly-positive FPBench/ML/Physics + 635 Lean-4 rewrite laws) → build computable `eml_bound` tactic.
