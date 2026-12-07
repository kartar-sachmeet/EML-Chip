# Complete Catalog of Mathematical, RTL, Numerical & Systems Optimizations (`deep-chip-simulation`)

This document records every concrete optimization, root-cause bug discovery, and reusable mathematical/hardware technique developed during the 4-round `eml-chip` audit and simulation campaign, so every building block remains reusable across `ExperimentEML`, FPGA overlays, ZK lookup circuits, and analog silicon.

---

## 1. `23.7×` Bipartite ROM Compression + Unbiased RNE Fix for `LNS16` (`262 kbit → 11.03 kbit`)
- **Files:** `model/lns_model.py`, `model/generate_lns_tables.py`, `rtl/eml_lns_unit.v`, `model/specialist_benchmark_suite.py`
- **Problem 1 (ROM bloat):** Direct 13-bit index Mitchell/Gaussian `sb(Δ) = log2(1 + 2^-Δ)` and `db(Δ) = log2|1 - 2^-Δ|` lookup tables for `Q6.9` `LNS16` required **`262.1 kbit`** of ROM per lane (`8192 × 16b × 2`).
- **Problem 2 (`200×` Attention Softmax KL regression):** Standard symmetric bipartite table decomposition using naive round-half-up `(v2 + 1) >> 1` on `2×`-scaled `T0 + T1` sums introduced a **`+0.270 LSB` systematic upward bias**, compounding across 11 `logsumexp` reduction levels and blowing up attention softmax Generalized KL divergence by **`200×`** (`1.85e-5 → 3.94e-3`).
- **Optimization:**
  1. Split `Δ` into coarse/fine symmetric bipartite intervals (`T0(x0, x1) + T1(x0, x2)`) stored at `0.5 LSB` (`2×`) internal precision (`11.03 kbit` total across both `ADD` and `SUB` — **`23.7×` smaller**).
  2. Replaced round-up with **hardware Round-to-Nearest-Even (RNE)** `(v2 + v2[1]) >>> 1` in both `rtl/eml_lns_unit.v` and `model/lns_model.py`, and solved for **per-bin bias-optimal `T0` entries** minimizing post-RNE mean signed error across all fine offsets `x2`.
- **Measured Result:** Mean table bias dropped **`45×`** (`+0.270 LSB → -0.006 LSB`), restoring attention softmax Generalized KL divergence to **`1.73e-5`** (matching uncompressed tables) with **`21,766 / 21,766`** bit-exact RTL vectors (`results/rtl_sims/simulate_lns.log`).

---

## 2. Exhaustive `131,072`-Word Multiplierless `BF16 ↔ LNS16` Boundary Converter (`978 GE`)
- **Files:** `rtl/bf16_lns16_conv.v`, `sim/bf16_lns16_conv_tb.v`, `model/eml_torch.py`
- **Problem:** Software models treated `bf16 ↔ LNS16` conversions as exact `float32` `log2`/`exp2`, hiding boundary hardware cost and rounding.
- **Optimization:** Exploited `bfloat16`'s 7-bit mantissa (`128` entries) and `LNS16`'s 9-bit fractional log2 (`512` entries):
  - `BF16 → LNS16`: `((exp_bf16 - 127) << 9) + LOG2_MANT_LUT128[mant7]` (`128 × 9b = 1.15 kbit` ROM, pure adder/subtractor, handles subnormals/zeros/NaNs).
  - `LNS16 → BF16`: `exp_bf16 = (u_q6_9 >>> 9) + 127`, `mant7 = EXP2_FRAC_LUT512[u_q6_9[8:0]]` (`512 × 7b = 3.58 kbit` ROM).
- **Measured Result:** Synthesizes to **`978 GE` (`0` DSPs, `119` `xc7` LUTs)** in Yosys 0.71 and passes **all `131,072` possible 16-bit inputs (`65,536` `BF16` + `65,536` `LNS16`) with `0` mismatches** (`results/rtl_sims/simulate_conv.log`).

---

## 3. `9.65×` Smaller MAC PE: Switching from `All-LNS16` (`11,476 GE`) to `LogMul + INT32` (`1,189 GE`) & `MXLNS8 Q4.3` (`1,012 GE`)
- **Files:** `rtl/lns_mul_int32_pe.v`, `rtl/same_shape_tiles.v`, `sim/same_shape_tiles_tb.v`, `results/synth_lns/energy_area_scorecard.txt`
- **Problem:** Doing *addition* in the log domain (`logaddexp`) costs `11,476 GE`, requires a 4-cycle pipeline feedback loop (needing 4-way interleaving `rtl/eml_lns_dot_demo.v` to reach 1 MAC/cycle), and suffers sequential rounding drift over `K = 4,096`.
- **Optimization:** Do **multiplication in the log domain** (an integer add of log exponents!) and immediately decode the fractional bits via a tiny combinational `exp2` LUT + barrel shift into a **standard 1-cycle 32-bit two's-complement integer accumulator**:
  - `lns_mul_int32_pe` (`LNS12 × LNS8 → INT32`, 128-entry LUT): **`1,189 GE` (`0` DSPs, `163` LUTs)** — **`9.65×` smaller** than `eml_lns_unit` (`11,476 GE`), `0.41×` of a `BF16` MAC (`2,930 GE`), `0.34×` of an `FP16` MAC (`3,492 GE`).
  - **`mxlns8_q4_3_pe` (`W8A8` `MXLNS8 Q4.3 → INT32`, 8-entry × 9-bit = `72-bit` LUT!):** Because both `Q4.3` inputs have only **3 fractional log2 bits**, their exact sum *also* has only 3 fractional bits — so an **8-entry combinational case statement (`[256, 235, 215, 197, 181, 166, 152, 140]`)** reconstructs the product significand with **zero multipliers**, synthesizing to **`1,012 GE` (`0` DSPs, `120` LUTs)**.
- **Complete `8×8` Tile Synthesis Result (including 8× `BF16→MX8` converters + 8-wide `E8M0` block-max tracker):**
  - `mxlns8_q4_3_tile_8x8_complete`: **`79,720 GE` (`0` DSPs, `9,034` `xc7` LUTs)** vs `mxfp8_tile_8x8_complete`: **`82,067 GE` (`0` DSPs, `10,386` `xc7` LUTs, `-13.0%` LUT savings)** vs `mxint8_tile_8x8_complete`: **`95,422 GE` (`64` DSPs)**.

---

## 4. `MXLNS8 Q4.3` vs `Q3.4`: Matching `FP8 E4M3`'s 16-Octave Dynamic Range While Cutting Worst-Case Step Error
- **Files:** `model/format_kill_test.py`, `rtl/same_shape_tiles.v`, `results/format_kill_test_32k.log`
- **Problem:** Initial `MXLNS8 Q3.4` (`1s + 3i + 4f` = `8` octaves of dynamic range below block `E8M0` scale) scored **`38.4072` PPL (`+22.69%`)** on 32k-token GPT-2 because values `< amax / 235` flushed to zero in attention and outlier blocks.
- **Optimization:** Reallocated 1 bit from fraction to integer log2: **`MXLNS8 Q4.3` (`1s + 4i + 3f` = `16` octaves `2^-15.75..1.0`, matching `FP8 E4M3`'s `4e + 3m`)**:
  - Eliminates tail underflow completely (**32k GPT-2 PPL dropped from `38.4072` to `32.8987` (`+5.10%`), or `32.9311` (`+5.20%`) with GF180 `bf16` EML softmax & GELU**, edging out `OCP MXFP8 E4M3`'s `32.9775` and beating `OCP MXINT8`'s `34.5251` by **`5.1` percentage points**!).
  - **Mathematical reason `Q4.3` slightly edges out `E4M3` at identical `(4 range, 3 precision)` bit allocation:** `FP8 E4M3` has piecewise-linear steps of `2^(k-3)` across `[2^k, 2^(k+1))`, so relative step size spikes to **`12.5%` (`±6.25%` max error)** near `2^k`; `MXLNS8 Q4.3` has **uniform log spacing `2^(1/8) - 1 = 9.05%` (`±4.43%` max error)** everywhere while shrinking the hardware `exp2` LUT in half (`16 → 8` entries!).

---

## 5. `8×8` Output-Stationary Systolic Wavefront Reuse (`4.00 → 0.35 B/MAC` SRAM Traffic)
- **Files:** `rtl/lns_int32_systolic_8x8.v`, `sim/lns_int32_systolic_tb.v`, `rtl/same_shape_tiles.v`
- **Problem:** A single-lane MAC unit reading two 16-bit operands from local SRAM per multiply (`4.00 B/MAC` × `1.5 pJ/B` = `6.00 pJ/MAC`) spends **`17×` more energy on SRAM reads than on the arithmetic (`0.35 pJ`)**.
- **Optimization:** Skewed output-stationary `8×8` systolic array keeping 64 `INT32` accumulators stationary in registers while streaming each activation across 8 columns and each weight down 8 rows.
- **Measured RTL Simulation Result (`results/rtl_sims/simulate_systolic.log`):** On `K = 64` (`4,096` MACs), executes in `79` cycles (**`51.85 MAC/cyc = 81.0%` sustained utilization including pipeline fill/drain tails**) and cuts SRAM reads **`11.4×` to `0.35 B/MAC`** (`0.28 B/MAC` for 8-bit `MX` tiles).

---

## 6. `69×` Faster (`2.46 G MACs/s`) C++17 OpenMP Bit-Exact `All-LNS16` & `42.6 G MACs/s` `LogMul-Int32` Emulator
- **Files:** `model/fast_lns_kernel.cpp`, `model/fast_lns.py`
- **Problem:** Running bit-exact sequential/4-way `LNS16` table-lookup matrix multiplications in Python/NumPy ran at `3.4e7 MACs/s`, making full-context `T=1024` GPT-2 (`124M`) evaluation intolerably slow.
- **Optimization:** Wrote a cache-tiled C++17 + OpenMP kernel (`libfast_lns.dylib` / `.so`) mirroring the exact `11.03-kbit` RNE bipartite `ADD`/`SUB` tables, `131,072`-word `bf16 ↔ LNS16` hardware LUTs, and 4-lane accumulator reduction tree (`acc0..acc3` → `(0+1)+(2+3)`).
- **Measured Result:** **`2.46 G MACs/s`** (`69×` speedup, **`0.00e+00` bit-for-bit difference** vs Python RTL reference) for `All-LNS16`, and **`42.6 G MACs/s`** for `LogMul-Int32`.

---

## 7. Three Crucial LLM Quantization & Numerical Diagnostics Discovered on Pretrained GPT-2 (124M)
- **Files:** `model/format_kill_test.py`, `model/m4a_gpt2_pilot.py`
1. **GPT-2 `ln_f` Massive Anisotropic Activation Channel (`col 496 = 289.1` vs `1.51` median) + Tied `lm_head` (`wte[:, 496] ≈ -0.211 ± 0.0008`):**
   - Leaving `lm_head` (`31%` of GPT-2 MACs) in `FP16` hides how formats behave under extreme final-layer anisotropy. When `lm_head` is quantized at 4-bit without activation-aware salience (`AWQ`), row-varying group scales snap `wte[tok, 496]` to slightly different levels across the 50,257 vocabulary rows, which multiplied by `xf[:, 496] = -289.1` injects **`±37` logit noise** (`PPL > 40,000`). Adding a 3-point `AWQ` salience grid (`α ∈ {0, 0.25, 0.5}`) restores `NVFP4` and `NVLNS4` to **`35.60` / `35.70` PPL**.
   - Similarly, calibrating `SmoothQuant` on `512`-token slices misses GPT-2's `wpe[512..1023]` positional activation outliers (`PPL = 45.07`); calibrating on full-context `2 × 1,024` sequences drops `SmoothQuant W8A8` PPL to **`32.0844` (`+2.50%`)**.
2. **Contraction-Axis MX Block Scaling for `Attn @ V`:**
   - In `Attn @ V` (`[B, H, T, T] @ [B, H, T, Dh]`), `V` contracts along sequence axis `-2` (`T = 1024`), not head dimension `-1` (`Dh = 64`). Transposing `V` before block-32 `E8M0` quantization aligns software simulation with physical MX systolic array reduction blocks.
3. **LayerNorm `(x - mean)` Near-Cancellation Probe (`model/m4a_gpt2_pilot.py`):**
   - Across all 12 GPT-2 layers on real WikiText-2 tokens, only **`0.001%–0.003%`** of elements fall inside `LNS16` `Q6.9`'s `< 0.1%` subtraction cancellation zone; worst-layer LayerNorm output cosine similarity is **`0.999995`** even for pure-`LNS16` subtraction.
4. **macOS Apple Accelerate PyTorch `2.8.0.dev` `float32` `torch.cholesky_inverse` Corruption Workaround:**
   - Float32 `torch.cholesky_inverse` on `3072 × 3072` MLP Hessians exhibited non-deterministic heap corruption and segfaults (`exit 139`) on macOS ARM64 Accelerate; switching `gptq_quantize_int4_block32` to `float64` NumPy `inv` + `cholesky` with `actorder=True` (`perm = argsort(-diag(H))`) made `GPTQ+AWQ INT4` 100% deterministic (`34.9234` PPL across 32,768 tokens).
