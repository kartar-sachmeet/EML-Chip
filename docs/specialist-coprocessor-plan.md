# Specialist EML + LogMul-Int32 Systolic Coprocessor Plan (Equal-Bit-Width Verified)

> **Provenance Legend:** `[MEASURED]` physical GDSII signoff | `[SIMULATED]` bit-exact RTL/Python | `[SYNTHESIZED]` Yosys 0.71 (unplaced/untimed) | `[PROJECTED]` pre-ASAP7 analytical estimate.

> **Sober Architectural Verdict (Settled by Same-Shape `8×8` Tile Synthesis + 32,768-Token Equal-Bit-Width GPT-2 Kill-Test):**
> 1. **Separate Dataflow Reuse from Number-Format Gains:** Moving from a 1-lane MAC (`4.00 B/MAC` SRAM) to an `8×8` output-stationary systolic array (`0.35 B/MAC` measured in RTL) cuts SRAM traffic **`11.4×`**, **but an `INT8` or `FP8` array of the same shape gets the exact same data-reuse savings**. We do **not** credit spatial operand reuse as an LNS-specific efficiency win over an RTX 4090.
> 2. **Same-Shape `W8A8` Complete `8×8` Tile Isolation (`rtl/same_shape_tiles.v`, including 8× streaming `BF16 → MX8` converters + 8-wide `E8M0` block-max tracker, `256/256` accumulators bit-exact in `sim/same_shape_tiles_tb.v`):**
>    - `mxint8_tile_8x8_complete`: **`95,422 GE`** (`64 DSP48`, `3,450 LUT`, `3,144 FF` on `xc7`) `[SYNTHESIZED]`
>    - `mxfp8_tile_8x8_complete` (`E4M3`): **`82,067 GE`** (`0.860× INT8`, `0 DSP48`, `10,386 LUT`, `3,144 FF`) `[SYNTHESIZED]`
>    - **`mxlns8_q4_3_tile_8x8_complete` (`Q4.3`, 8-entry LUT):** **`79,720 GE`** (**`0.835× INT8`**, **`0.971× MXFP8`**, **`0 DSP48`**, **`9,034 LUT` = `-13.0%` fewer FPGA LUTs than `MXFP8`**, `3,144 FF`) `[SYNTHESIZED]`
> 3. **Equal-Bit-Width 32,768-Token Pretrained GPT-2 (124M) Verdict (`100%` of MACs quantized including `lm_head` `[50,257 × 768]` and `QK^T`/`Attn@V`, `model/format_kill_test.py`):**
>    - **Uncalibrated `W8A8` block-32 MX (`E8M0` shared scale):** **`MXLNS8 Q4.3`** (`32.90` PPL / `+5.10%`, or **`32.93` / `+5.20%` with hardware `bf16` EML softmax & GELU**, `37.89%–37.97%` Top-1 Acc) **beats `OCP MXINT8` (`34.53`, `+10.29%`) by `5.1` percentage points** and **matches / slightly edges out `OCP MXFP8 E4M3` (`32.98`, `+5.35%`)**, while `MXLNS8 Q3.4` (`8`-octave range) underflows tails (`38.41`).
>    - **Calibrated `W8A8` & `W4A8` baselines win when offline calibration is available:** `SmoothQuant INT8` (`2,048`-token calibrated channel migration) achieves **`32.08` (`+2.50%`)**, beating all uncalibrated block-32 MX formats on GPT-2's `ln_f` `col 496 = 289.1` outlier channel; in `W4A8`, **`GPTQ+AWQ INT4`** (`34.92`, `+11.57%`) beats `AWQ NVFP4` (`35.60`, `+13.73%`) and `AWQ NVLNS4` (`35.70`, `+14.04%`, statistical tie with `NVFP4`), while `MXLNS4` (`block=32, E8M0`) degrades severely (`95.04`).
> 4. **Honest Product Positioning:** `MXLNS8 Q4.3` + `bf16` EML is a **DSP-free (`0` multiplier) FPGA / specialist ASIC architecture** that matches `OCP MXFP8 E4M3` accuracy with `-13%` fewer FPGA LUTs (`-2.9%` fewer generic NAND2 GEs, `-16.5%` vs `MXINT8`) and handles `exp`/`ln`/softmax/GELU in the same multiplierless arithmetic family — **not** a general GPU replacement or a verified TOPS/W winner over an RTX 4090 prior to ASAP7 physical place-and-route.

---

## 1. Like-for-Like Yosys 0.71 Area Scorecard (`model/energy_area_model.py`)

All modules below are synthesized in the **exact same Yosys 0.71 flow** (`synth -flatten; abc -g NAND` and `synth_xilinx -family xc7`). Generic `$_NAND_` GE counts are unplaced and untimed; ASAP7 OpenROAD P&R is required for physical `µm²`, `Fmax`, and `mW`.

| Module | Role | `xc7` DSP48 | `xc7` LUTs | `xc7` FFs | Generic NAND2 GE `[SYNTHESIZED]` | vs `INT8` Equivalent |
|---|---|---:|---:|---:|---:|---:|
| `int4_mac_pe` | Conv. `INT4×INT8 → INT24` PE | 1 | 24 | 24 | `629 GE` | `0.54×` PE |
| `int8_mac_pe` / `mxint8_pe` | Conv. `INT8×INT8 → INT32` PE | 1 | 32 | 32 | `1,159 GE` | `1.00×` PE |
| `mxfp8_pe` | `W8A8` `MXFP8 (E4M3) → INT32` PE | 0 | 143 | 32 | `1,030 GE` | `0.89×` PE |
| `mxlns8_pe` | `W8A8` `MXLNS8 (Q3.4) → INT32` PE (16-entry LUT) | 0 | 120 | 32 | `968 GE` | `0.84×` PE |
| **`mxlns8_q4_3_pe`** | **`W8A8` `MXLNS8 (Q4.3) → INT32` PE (8-entry LUT)** | **0** | **120** | **32** | **`1,012 GE`** | **`0.87×` PE** |
| `lns_mul_int32_pe` | LogMul (`LNS12×LNS8`) + `INT32` PE (128-entry LUT) | 0 | 163 | 32 | `1,189 GE` | `1.03×` PE (`0.41×` BF16) |
| `bf16_mac_pe` | Conv. `BF16×BF16 → FP32` PE | 1 | 545 | 32 | `2,930 GE` | `2.53×` PE |
| `fp16_mac_pe` | Conv. `FP16×FP16 → FP32` PE | 1 | 539 | 32 | `3,492 GE` | `3.01×` PE |
| `eml_unit` | GF180 `BF16` `eml(a,b)` SFU lane | 0 | 881 | 148 | `6,755 GE` | — |
| `bf16_lns16_conv` | `BF16 ↔ LNS16` hw converter | 0 | 119 | 17 | `978 GE` | — |
| `eml_lns_unit` | All-`LNS16` FMAC + `BF16` EML lane | 0 | 1,421 | 313 | `11,476 GE` | `9.90×` PE |
| `lns_int32_systolic_8x8` | `8×8` `LNS12×8` Systolic (no boundary conv) | 0 | 11,448 | 3,455 | `96,003 GE` | — |
| **`mxint8_tile_8x8_complete`** | **`8×8` `MXINT8` + 8× `BF16→MX8` + Block-Max** | **64** | **3,450** | **3,144** | **`95,422 GE`** | **`1.000×` Tile** |
| **`mxfp8_tile_8x8_complete`** | **`8×8` `MXFP8 (E4M3)` + 8× `BF16→MX8` + Block-Max** | **0** | **10,386** | **3,144** | **`82,067 GE`** | **`0.860×` Tile** |
| **`mxlns8_tile_8x8_complete`** | **`8×8` `MXLNS8 (Q3.4)` + 8× `BF16→MX8` + Block-Max** | **0** | **9,066** | **3,144** | **`79,128 GE`** | **`0.829×` Tile** |
| **`mxlns8_q4_3_tile_8x8_complete`** | **`8×8` `MXLNS8 (Q4.3)` + 8× `BF16→MX8` + Block-Max** | **0** | **9,034** | **3,144** | **`79,720 GE`** | **`0.835×` (`0.971×` MXFP8)** |

---

## 2. Pre-ASAP7 Illustrative Tile Energy Model (`GDDR6 = 60 pJ/B`)

*Caveat: Per-PE `pJ` values below are unverified pre-ASAP7 estimates (`[PROJECTED]`), and board-level GPU numbers (`RTX 4090 INT8 ≈ 1.47 TOPS/W`) include PCIe, clocks, caches, and VRMs that a bare tile model omits. Crucially, the `10.10 → ~1.12 pJ/MAC` drop comes from `8×` systolic operand reuse, which benefits `MXINT8`, `MXFP8`, and `MXLNS8` equally.*

| Configuration (Validated Formats Only) | PE + Conv + Reg | Local SRAM (`1.5 pJ/B`) | Off-Chip GDDR6 (`60 pJ/B`) | Total / MAC `[PROJECTED]` | Tile-Only `TOPS/W` `[PROJECTED]` |
|---|---:|---:|---:|---:|---:|
| 1-lane All-`LNS16` (no reg reuse, `64×` DRAM) | `0.35 pJ` | `6.00 pJ` (`4.00 B`) | `3.75 pJ` | `10.10 pJ` | `~0.20` |
| `8×8` `W8A8` `MXINT8` Complete Tile (`8×` reg reuse) | `0.26 pJ` | `0.42 pJ` (`0.28 B`) | `0.47 pJ` | `1.15 pJ` | `~1.74` |
| `8×8` `W8A8` `MXFP8` Complete Tile (`8×` reg reuse) | `0.25 pJ` | `0.42 pJ` (`0.28 B`) | `0.47 pJ` | `1.14 pJ` | `~1.76` |
| **`8×8` `W8A8` `MXLNS8 Q4.3` Complete Tile (`8×` reg reuse)** | **`0.23 pJ`** | **`0.42 pJ` (`0.28 B`)** | **`0.47 pJ`** | **`1.12 pJ`** | **`~1.79`** |
| `8×8` `LNS12×8` Systolic (measured `0.35 B/MAC` in RTL) | `0.27 pJ` | `0.52 pJ` (`0.35 B`) | `0.59 pJ` | `1.38 pJ` | `~1.45` |

---

## 3. Decisive Equal-Bit-Width Benchmark: OpenAI GPT-2 Small (`124M`), 32,768 WikiText-2 Tokens

Reproduce via `python3 model/format_kill_test.py`. Unlike the earlier 8,192-token pilot (`model/m4a_gpt2_pilot.py`, which left `lm_head` = `31%` of MACs in `FP16`), **this benchmark quantizes `100%` of linear projections INCLUDING `lm_head` (`50,257 × 768`) AND both dynamic attention BMMs (`QK^T` and `Attn @ V`)**, calibrated on `2 × 1,024 = 2,048` full-context tokens strictly disjoint from the `32,768` test tokens:

| Tier & Format (`100%` of MACs quantized incl. `lm_head` & `QK^T`/`AV`) | 32k WikiText-2 PPL `[SIMULATED]` | vs `FP16` (`31.3031`) | 32k Next-Token Top-1 Acc | Verdict |
|---|---:|---:|---:|---|
| **Reference:** `FP16` (all layers incl. `lm_head`) | **`31.3031`** | `+0.00%` | `38.20%` | Baseline |
| **`W8A8`:** `FP8 E4M3` (per-ch W / per-tok A, no block scale) | `64.4259` | `+105.81%` | `32.32%` | Per-tok scale crushed by `ln_f` `289.1` outlier |
| **`W8A8`:** **`SmoothQuant INT8`** (`α=0.5`, 2k-tok calibrated) | **`32.0844`** | **`+2.50%`** | **`37.80%`** | **Best overall `W8A8` (offline channel migration)** |
| **`W8A8`:** `OCP MXINT8` (`block=32`, `E8M0` shared scale) | `34.5251` | `+10.29%` | `37.11%` | Loses `5.1` pct pts to `MXLNS8 Q4.3` & `MXFP8` |
| **`W8A8`:** `OCP MXFP8 E4M3` (`block=32`, `E8M0` shared scale) | `32.9775` | `+5.35%` | `37.82%` | Standard OCP block-float baseline |
| **`W8A8`:** `MXLNS8 Q3.4` (`block=32`, `E8M0`, 16-entry LUT + EML) | `38.4072` | `+22.69%` | `35.75%` | `8`-octave range underflows attention/outlier tails |
| **`W8A8`:** **`MXLNS8 Q4.3` (`block=32`, `E8M0`, 8-entry LUT, FP32 NL)** | **`32.8987`** | **`+5.10%`** | **`37.97%`** | **Best uncalibrated MX `W8A8` (`-0.25%` vs `MXFP8`)** |
| **`W8A8`:** **`MXLNS8 Q4.3` (`block=32`, `E8M0`, 8-entry LUT + `BF16` EML)** | **`32.9311`** | **`+5.20%`** | **`37.89%`** | **Matches `MXFP8` w/ `0` DSPs + hw EML softmax/GELU** |
| **`W4A8`:** **`GPTQ+AWQ INT4`** (`block=32`, `FP16` sc, `actorder`) `× MXFP8 A` | **`34.9234`** | **`+11.57%`** | **`36.87%`** | **Best `W4A8` (Hessian Cholesky compensation)** |
| **`W4A8`:** `AWQ OCP MXFP4 E2M1` (`block=32`, `E8M0`) `× MXFP8 A` | `43.4876` | `+38.92%` | `34.41%` | Beats `MXLNS4` at `block=32` `E8M0` |
| **`W4A8`:** `AWQ MXLNS4` (`block=32`, `E8M0`) `× MXLNS8-Q4.3 A` | `95.0372` | `+203.60%` | `26.80%` | Coarse 4-bit log grid fails at `block=32` `E8M0` |
| **`W4A8` (`b16`):** `AWQ NVFP4 E2M1` (`block=16`, `FP8` sc) `× MXFP8 A` | `35.6015` | `+13.73%` | `37.15%` | Fine-grained `block=16` `FP8` group scale |
| **`W4A8` (`b16`):** `AWQ NVLNS4` (`block=16`, `FP8` sc) `× MXLNS8-Q4.3 A` | `35.6976` | `+14.04%` | `36.85%` | Statistical tie with `NVFP4` (`+0.31` pct pt) |

*(Note on earlier 8,192-token Transformer-block pilot `model/m4a_gpt2_pilot.py`: with `lm_head` kept in `FP16`, `All-LNS16 4-Way` scored `+0.10%` to `+0.16%` and `LogMul-Int32 LNS12×LNS8` scored `-0.11%` vs `FP16` `32.3719` — statistical noise indicating no measurable loss on the 12 Transformer blocks, while LayerNorm `(x - mean)` cancellation probing across all 12 layers measured `0.999995` worst-layer cosine similarity.)*

---

## 4. Next Steps on Linux EDA Host

1. **ASAP7 7 nm OpenROAD Place-and-Route (`M6` physical ground truth):** Run identical OpenROAD floorplan, placement, CTS, routing, and `.vcd`-driven power extraction across `mxint8_tile_8x8_complete`, `mxfp8_tile_8x8_complete`, and `mxlns8_q4_3_tile_8x8_complete` (`rtl/same_shape_tiles.v`) plus `eml_unit` to replace generic NAND2 GE and `pJ` estimates with placed `µm²`, `Fmax`, and `mW`.
2. **Modern LLM Architecture Check (`M4b`, `Qwen2.5-0.5B`):** Repeat `model/format_kill_test.py` (`100%` of MACs including `lm_head`) on a modern RoPE + SwiGLU + RMSNorm checkpoint (`Qwen2.5-0.5B`) and test SmoothQuant-style offline channel migration composed with `MXLNS8 Q4.3` vs `MXFP8 E4M3`.
