# EML-Chip Handoff (`v0.3.0-m4a-gpt2-systolic` — M4a GPT-2 124M + M7 8×8 Systolic Verified)

**Date:** 2026-12-07  
**Git Remote:** `https://github.com/kartar-sachmeet/EML-Chip.git` (`origin`)  
**Tags:** `v0.2.0-lns16-verified` (`a378ea5`), `v0.3.0-m4a-gpt2-systolic` (`HEAD`)

---

## 1. Headline Accomplishments This Round

1. **Tagged `a378ea5` (`v0.2.0-lns16-verified`) & Configured Remote `origin`** (`https://github.com/kartar-sachmeet/EML-Chip.git`).
2. **Built `2.46 G MACs/s` C++17 OpenMP Bit-Exact `All-LNS16` Emulator (`model/fast_lns_kernel.cpp`, `model/fast_lns.py`):**
   - `69×` faster than `3.4e7 MACs/s` (`0.00e+00` bit-exact diff vs Python reference), plus `42.6 G MACs/s` for `LogMul-Int32`.
3. **Like-for-Like Yosys 0.71 Synthesis Against Conventional MACs (`rtl/baselines/mac_baselines.v`, `rtl/lns_mul_int32_pe.v`):**
   - `int4_mac_pe`: `629 GE` (1 DSP) | `int8_mac_pe`: `1,159 GE` (1 DSP) | `bf16_mac_pe`: `2,930 GE` (1 DSP) | `fp16_mac_pe`: `3,492 GE` (1 DSP)
   - **`lns_mul_int32_pe` (Log-Mul `LNS12×8` + `INT32` Acc):** **`1,189 GE` (`0` DSP, `163` xc7 LUTs)** — **`1.03×` `INT8` MAC, `0.41×` `BF16` MAC, `0.10×` `eml_lns_unit` (`11,476 GE`)**!
4. **M7 `8×8` Output-Stationary Systolic Reuse Tile (`rtl/lns_int32_systolic_8x8.v`, `sim/lns_int32_systolic_tb.v`):**
   - Verified bit-exact in Icarus Verilog (`K=64`: `4,096` MACs in `79` cycles = **`51.85 MAC/cyc`, `81.0%` utilization incl. fill/drain tails, `0.35 B/MAC` SRAM traffic, `64/64` accumulators exact, `0 mismatches`**).
   - Yosys 0.71 measured full 64-PE array + skew/pipeline registers + mux at **`96,003 GE` (`1,500 GE/PE` = `+26.2%` hardware reuse overhead, `0` DSPs)**.
   - Corrected M6/M7 energy model (`GDDR6 = 60 pJ/B`, vs RTX 4090 INT8 `1.47 TOPS/W`): `8×8` systolic breaks even (`1.45 TOPS/W`), and `16×16` systolic (`LNS8×4`, `0.14 B/MAC`) projects **`3.25 TOPS/W` (`2.21×` RTX 4090 INT8)**.
5. **M4a Pretrained OpenAI GPT-2 Small (`124M`) on WikiText-2 (`ctx=1024`, `8,192` tokens, `model/m4a_gpt2_pilot.py`):**
   - **LayerNorm `(x - mean)` Cancellation Probe:** Across all 12 GPT-2 layers, only `0.001%–0.003%` of values fall in `<0.1%` near-mean zone; worst-layer cosine similarity is **`0.999995`** even for Pure-`LNS16` LayerNorm.
   - **WikiText-2 Perplexity (`FP16` ref = `32.3719`, `INT8` = `32.5582 (+0.58%)`, `INT4 g64` = `37.8660 (+16.97%)`):**
     - `All-LNS16` (`4-Way` HW + Pure-`LNS16` LN): **`32.4233 (+0.16%)` — PASS (`≤ +1%`), beats `INT8`!**
     - `All-LNS16` (`4-Way` HW + `BF16`-Sub LN): **`32.4039 (+0.10%)` — PASS (`≤ +1%`)**
     - `LogMul+Int32` (`LNS12×12 g64`) + `BF16` EML: **`32.3849 (+0.04%)` — PASS (`≤ +1%`)**
     - **`LogMul+Int32` (`LNS12×LNS8 g64`) + `BF16` EML (`8×8` Tile):** **`32.3352 (-0.11%)` — PASS (`≤ +2%`), beats `INT8` & matches `FP16`!**
     - `LogMul+Int32` (`LNS12×LNS4 g64`) + `BF16` EML: **`35.7048 (+10.30%)` — beats RTN `INT4` (`37.8660`) by `6.7` percentage points!**
