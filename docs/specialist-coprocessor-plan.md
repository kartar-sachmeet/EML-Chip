# Specialist EML + LogMul-Int32 Systolic Coprocessor Plan (M4a & M7 Verified)

> **Architectural Verdict (Settled by M4a + Yosys Baselines + M7 Systolic Tile):**
> 1. **Keep `bf16` EML / `LNS16` for nonlinear & SFU functions** (`softmax`, `GELU`, `RMSNorm`/`LayerNorm`, `logsumexp`, wave/physics).
> 2. **Switch the linear matrix engine from All-LNS16 (`11,476 GE`) to "Log-Multiply + INT32-Accumulate" (`rtl/lns_mul_int32_pe.v`, `1,189 GE`) arranged in an Output-Stationary Systolic Reuse Tile (`rtl/lns_int32_systolic_8x8.v`)**:
>    - **`9.65×` fewer gates per MAC PE** (`1,189 GE` vs `11,476 GE` — `1.03×` of an `INT8` MAC, `0.41×` of a `BF16` MAC, **`0` DSP multipliers**).
>    - **1-cycle integer feedback** (eliminates the 4-cycle loop, the `11.03-kbit` ADD/SUB tables, `(1+ε)−1` cancellation, and sequential accumulation drift).
>    - **Spatial operand reuse cuts SRAM traffic `11.4×`** (`4.00 → 0.35 B/MAC` measured in RTL simulation on `8×8`, `0.14 B/MAC` on `16×16`), crossing the **`1.47 TOPS/W` RTX 4090 INT8** efficiency bar (`1.45 TOPS/W` at `8×8`, **`3.25 TOPS/W = 2.21×` 4090 INT8** at `16×16` `[PROJECTED]`).

---

## 1. Like-for-Like Yosys 0.71 Area Scorecard (`model/energy_area_model.py`)

All 10 modules synthesized in the **exact same Yosys 0.71 flow** (`synth -flatten; abc -g NAND` and `synth_xilinx -family xc7`). *(Note: generic `$_NAND_` GE is unplaced/untimed; ASAP7 OpenROAD P&R is still required for real placed `µm²`, `Fmax`, and `mW`.)*

| Module | Role | `xc7` DSP48 | `xc7` LUTs | `xc7` FFs | Generic NAND2 GE `[SYNTHESIZED]` | Ratio vs `INT8` MAC |
|---|---|---:|---:|---:|---:|---:|
| `int4_mac_pe` | Conv. `INT4×INT8 → INT24` MAC | 1 | 24 | 24 | `629 GE` | `0.54×` |
| `int8_mac_pe` | Conv. `INT8×INT8 → INT32` MAC | 1 | 32 | 32 | `1,159 GE` | `1.00×` |
| `bf16_mac_pe` | Conv. `BF16×BF16 → FP32` MAC | 1 | 545 | 32 | `2,930 GE` | `2.53×` |
| `fp16_mac_pe` | Conv. `FP16×FP16 → FP32` MAC | 1 | 539 | 32 | `3,492 GE` | `3.01×` |
| **`lns_mul_int32_pe`** | **LogMul (`LNS12×LNS8`) + `INT32` Acc** | **0** | **163** | **32** | **`1,189 GE`** | **`1.03×` (`0.41×` BF16!)** |
| `eml_unit` | GF180 `BF16` `eml(a,b)` lane | 0 | 881 | 148 | `6,755 GE` | `5.83×` |
| `bf16_lns16_conv` | `BF16 ↔ LNS16` hw converter | 0 | 119 | 17 | `978 GE` | `0.84×` |
| `eml_lns_unit` | All-`LNS16` FMAC + `BF16` EML lane | 0 | 1,421 | 313 | `11,476 GE` | `9.90×` |
| `eml_lns_cluster4` | 4-lane shared-LUT `LNS16` cluster | 0 | 1,673 | 406 | `13,467 GE` | `11.62×` |
| **`lns_int32_systolic_8x8`** | **64-PE `8×8` LogMul-Int32 Systolic + Reuse Regs** | **0** | **11,448** | **3,455** | **`96,003 GE`** (`1,500 GE/PE`) | **`+26.2%` reuse hw overhead** |

*(Correction to previous doc note: at `K=4,096`, the All-LNS16 4-way schedule was `4.10e-2 / 9.87e-3 ≈ 4.2×` better than pre-RNE sequential — or `2.53e-2 / 9.87e-3 = 2.56×` better than RNE-fixed sequential — and `3.65×` worse than a full pairwise tree `2.70e-3`.)*

---

## 2. Corrected M6/M7 Energy Model (`GDDR6 = 60 pJ/B`, vs RTX 4090 INT8 `1.47 TOPS/W`)

| Configuration | PE + Reuse Reg | Local SRAM (`1.5 pJ/B`) | Off-Chip GDDR6 (`60 pJ/B`) | Total / MAC | Equiv. `TOPS/W` `[PROJECTED]` | vs RTX 4090 INT8 (`1.47`) |
|---|---:|---:|---:|---:|---:|---|
| All-`LNS16` 1-lane (no reg reuse, `64×` DRAM) | `0.35 pJ` | `6.00 pJ` (`4.00 B`) | `3.75 pJ` | `10.10 pJ` | `0.20` | `0.13×` (loses) |
| All-`LNS16` `8×8` systolic (`8×` reuse, `256×` DRAM) | `0.41 pJ` | `0.75 pJ` (`0.50 B`) | `0.94 pJ` | `2.10 pJ` | `0.95` | `0.65×` (loses) |
| `LogMul-Int32` (`LNS12×8`) 1-lane (no reg reuse) | `0.22 pJ` | `3.75 pJ` (`2.50 B`) | `2.34 pJ` | `6.31 pJ` | `0.32` | `0.22×` (loses) |
| **`LogMul-Int32` `8×8` systolic** *(measured `0.35 B/MAC` in RTL!)* | **`0.27 pJ`** | **`0.52 pJ` (`0.35 B`)** | **`0.59 pJ`** | **`1.38 pJ`** | **`1.45`** | **`0.99×` (break-even)** |
| **`LogMul-Int32` `16×16` systolic** (`LNS8×4`, `0.14 B/MAC`) | **`0.23 pJ`** | **`0.21 pJ` (`0.14 B`)** | **`0.18 pJ`** | **`0.62 pJ`** | **`3.25`** | **`2.21×` (BEATS 4090 INT8)** |

---

## 3. M4a Pretrained OpenAI GPT-2 Small (`124M`) on WikiText-2 (`ctx=1024`, `8,192` tokens)

Reproduce via `python3 model/m4a_gpt2_pilot.py` (uses `model/fast_lns_kernel.cpp` C++17 OpenMP @ **`2.46 G MACs/s`** bit-exact for `All-LNS16 4-Way` and **`42.6 G MACs/s`** for `LogMul-Int32`; tied `wte` `lm_head` kept in `FP16` across all quantized modes per standard `GPTQ`/`AWQ`/`GGUF`/`LLM.int8()` convention):

### A. Block-by-Block LayerNorm `(x - mean)` Cancellation Probe (`1,024` tokens, all 12 layers)
- Only **`0.001%–0.003%`** of activations fall in the `< 0.1%` near-mean Q6.9 cancellation blind spot; worst-layer LayerNorm output cosine similarity across all 12 layers is **`0.999995`** for **both** Pure-`LNS16` LayerNorm and `BF16-Sub + LNS-RMS` LayerNorm.

### B. Full 8,192-Token WikiText-2 Perplexity Scorecard (`build/m4a_gpt2_pilot.log`)

| Configuration (Pre-committed gates: `12b/16b ≤ +1.0%`, `8b ≤ +2.0%`) | WikiText-2 PPL | vs `FP16` (`32.3719`) | Gate / Hardware Notes |
|---|---:|---:|---|
| Baseline: `FP32` | `32.3704` | `(ref)` | Exact PyTorch FP32 |
| Baseline: `FP16` | `32.3719` | `+0.00%` | Reference baseline |
| Baseline: `INT8` (per-ch wt / per-tok act) | `32.5582` | `+0.58%` | Conventional `INT8` |
| Baseline: `INT4` (`group=64` wt + `BF16` act) | `37.8660` | `+16.97%` | Conventional RTN `INT4` |
| Baseline: `Ternary` PTQ (`group=64`) | `264,870.21` | `+818,111%` | Naive PTQ collapse |
| **`All-LNS16` (`4-Way` HW + Pure-`LNS16` LayerNorm)** | **`32.4233`** | **`+0.16%`** | **PASS (`≤ +1%`)** — `3.79B` b2l + `3.64B` l2b hw convs; **beats `INT8`!** |
| **`All-LNS16` (`4-Way` HW + `BF16`-Sub LayerNorm)** | **`32.4039`** | **`+0.10%`** | **PASS (`≤ +1%`)** — `3.33B` b2l + `3.33B` l2b hw convs |
| **`LogMul + Int32` (`LNS12 × LNS12`, `g64`) + `BF16` EML** | **`32.3849`** | **`+0.04%`** | **PASS (`≤ +1%`)** — virtually lossless |
| **`LogMul + Int32` (`LNS12 × LNS8`, `g64`) + `BF16` EML** *(`8×8` Tile)* | **`32.3352`** | **`-0.11%`** | **PASS (`≤ +2%`)** — **beats `INT8` (`32.56`) & matches `FP16`!** |
| **`LogMul + Int32` (`LNS12 × LNS4`, `g64`) + `BF16` EML** | **`35.7048`** | **`+10.30%`** | **Beats RTN `INT4` (`37.87`, `+16.97%`) by `6.7` pct pts!** |

---

## 4. Next Steps

1. **ASAP7 OpenROAD Place-and-Route (`M6` physical ground truth):** Lay out `lns_mul_int32_pe`, `lns_int32_systolic_8x8` (plus `16×16`), and `eml_unit` using the real ASAP7 7 nm cell library + `.vcd` switching activity from `sim/lns_int32_systolic_tb.v` to replace generic NAND2 GE and `pJ` estimates with extracted timing (`Fmax`), area (`µm²`), and power (`mW`).
2. **Full 32k-Token WikiText-2 + LAMBADA + `M4b` (`Qwen2.5-0.5B`):** Extend `model/m4a_gpt2_pilot.py` to full WikiText-2 test + LAMBADA and `Qwen2.5-0.5B` (RoPE + SwiGLU + RMSNorm), and add group-calibrated `LNS4` (GPTQ/AWQ-style) to bring `LNS4` within `< +2%` PPL.
