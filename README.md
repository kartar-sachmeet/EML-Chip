# EML-Chip: Verified Multiplierless `eml(a, b)` & Log-Domain Hardware Stack

**License:** Apache-2.0 ([LICENSE](LICENSE))

`eml-chip` investigates hardware realizations of the single universal elementary-function operator

$$\operatorname{eml}(a, b) = \exp(a) - \ln(b)$$

together with logarithmic / microscaling linear-algebra tiles (`LNS16`, `LogMul-Int32`, and OCP-style block-32 `MXLNS8 Q4.3`), rigorous 256-bit Arb interval certification, bit-exact Verilog RTL simulations, and equal-footing comparisons against conventional `INT8`, `FP8`, `MXINT8`, `MXFP8`, `GPTQ/AWQ INT4`, and `NVFP4` baselines.

> **Provenance Legend:** Every headline metric in this repository is labeled:
> - **`[MEASURED]`** — post-place-and-route GDSII physical signoff
> - **`[SIMULATED]`** — bit-exact Icarus Verilog / Verilator / cocotb / ngspice / PyTorch hardware-matched simulation
> - **`[SYNTHESIZED]`** — Yosys 0.71 technology-mapped netlist (unplaced/untimed)
> - **`[PROJECTED]`** — analytical roofline or pre-P&R estimate

---

## 1. Executive Summary & Honest Scope

1. **Physical GF180MCU Silicon Macro (`tinytapeout/`):** A multiplierless 16-word `bfloat16` compute-in-memory `eml(a,b)` macro (`711.2 × 325.4 µm = 0.231 mm²`) meets **20 MHz** setup/hold timing across all **9 PVT corners** with **0 Magic DRC / 0 LVS / 0 slew / 0 cap** violations and **331,268 / 331,268** bit-exact vectors `[MEASURED]`. *(Pre-submission note: re-run on hosted Tiny Tapeout PDK `e8daeda7` before tapeout submission.)*
2. **Same-Shape `W8A8` Complete `8×8` Systolic Tile Isolation (`rtl/same_shape_tiles.v`):** Comparing four complete `8×8` output-stationary tiles **with identical skew registers, muxes, 8× streaming `BF16 → MX8` input converters, and 8-wide `E8M0` block-max trackers** (`256/256` accumulators bit-exact in `sim/same_shape_tiles_tb.v` `[SIMULATED]`):
   - `mxint8_tile_8x8_complete`: **`95,422 GE`** (`64 DSP48`, `3,450 LUT`, `3,144 FF` on Xilinx `xc7`) `[SYNTHESIZED]`
   - `mxfp8_tile_8x8_complete` (`E4M3`): **`82,067 GE`** (`0.860× INT8`, `0 DSP48`, `10,386 LUT`, `3,144 FF`) `[SYNTHESIZED]`
   - **`mxlns8_q4_3_tile_8x8_complete` (`Q4.3`, 8-entry LUT):** **`79,720 GE`** (**`0.835× INT8`**, **`0.971× MXFP8`**, **`0 DSP48`**, **`9,034 LUT` = `-13.0%` fewer FPGA LUTs than `MXFP8`**, `3,144 FF`) `[SYNTHESIZED]`
3. **Equal-Bit-Width Pretrained GPT-2 (124M) Format Kill-Test (`model/format_kill_test.py`, 32,768 WikiText-2 tokens, `100%` of MACs quantized including `lm_head` `[50,257 × 768]` and `QK^T`/`Attn@V`):**
   - **Uncalibrated `W8A8` block-32 MX (`E8M0` scale):** **`MXLNS8 Q4.3`** (`32.90` PPL / `+5.10%` vs `FP16` `31.30`, or **`32.93` / `+5.20%` with GF180 `bf16` EML softmax & GELU**) **beats `OCP MXINT8` (`34.53`, `+10.29%`) by `5.1` percentage points** and **matches / slightly edges out `OCP MXFP8 E4M3` (`32.98`, `+5.35%`)** `[SIMULATED]`.
   - **Where calibrated integer baselines win:** Offline-calibrated **`SmoothQuant INT8`** (`32.08`, `+2.50%`) beats all uncalibrated block-32 MX formats on GPT-2's massive `ln_f` outlier channel (`col 496 = 289.1`), and in `W4A8`, **`GPTQ+AWQ INT4`** (`34.92`, `+11.57%`) beats `AWQ NVFP4` (`35.60`, `+13.73%`) and `AWQ NVLNS4` (`35.70`, `+14.04%`, statistical tie with `NVFP4`) `[SIMULATED]`.
4. **Archival Negative-Result Verdict ([results/EML_CHIP_AUDIT_AND_PIVOT_REPORT.md](results/EML_CHIP_AUDIT_AND_PIVOT_REPORT.md)):**
   - Under equal sustained DRAM bandwidth efficiency (`45%`, `model/throughput_model.py`), an **RTX 4090 wins raw single-stream LLM `tok/s` (`~2×`)**, and systolic operand-reuse energy savings (`4.00 → 0.35 B/MAC` SRAM) benefit `INT8` and `FP8` arrays of the same shape equally.
   - Follow-up killswitches also retired the specialist digital and analog silicon pitches as product moats: a standalone `896-bit` `bf16 exp2` LUT (`≤ 1 ULP`, `~400 GE`) is `13×–20×` smaller than `eml_unit` (`6,755 GE`) for attention/3DGS; `0-DSP` `CORDIC` and `Log-MAP` outperform digital `e11m23`/`LNS16` EML on avionics/radar/probabilistic tasks; `-13%` FPGA LUTs with `0%` PPL gain does not justify abandoning standard `OCP MXFP8`; and the GF180MCU 16-channel subthreshold softmax-threshold back-end (`analog/audit_softmax16_backend.py`, `analog/measure_gf180_digital_baseline.py`) fails to start at `2/7` PVT corners under input-mirror loading, exhibits a `+0.03..+0.05` threshold offset (`~2.5 b` threshold resolution), requires `119–195 MΩ` of poly resistance, roughly ties (`~0.4×–1.4×`) a `1.8V` Foundry GF180 VCD+OpenSTA digital baseline (`lean_wake_6b` + SAR ADC) in continuous operation, and loses by `70×–150×` under `10–20 ms` duty cycling. This repository is maintained as a reproducible hardware/numerical audit archive.

---

## 2. Repository Map

| Directory / File | Description |
|---|---|
| [model/eml_model.py](model/eml_model.py), [rtl/eml_unit.v](rtl/eml_unit.v), [tinytapeout/](tinytapeout/) | Multiplierless 4-stage `bf16` `eml(a,b)` unit (`≤ 1 ULP` on `exp`/`ln`, 256-bit Arb certified) + signed-off GF180MCU 20 MHz macro |
| [rtl/eml_bf16_simd.v](rtl/eml_bf16_simd.v), [rtl/eml_lns_unit.v](rtl/eml_lns_unit.v), [rtl/bf16_lns16_conv.v](rtl/bf16_lns16_conv.v) | 16-lane `bf16` EML SIMD (`65,536` vector lanes, 0 mismatches), `11.03-kbit` RNE bipartite `LNS16` FMAC lane, and exhaustive `131,072`-word `bf16 ↔ LNS16` converter |
| [rtl/same_shape_tiles.v](rtl/same_shape_tiles.v), [sim/same_shape_tiles_tb.v](sim/same_shape_tiles_tb.v) | Complete same-shape `8×8` `W8A8` systolic tiles (`MXINT8`, `MXFP8 E4M3`, `MXLNS8 Q3.4`, `MXLNS8 Q4.3`) including 8× `BF16 → MX8` converters & `E8M0` block-max tracker |
| [rtl/lns_int32_systolic_8x8.v](rtl/lns_int32_systolic_8x8.v), [rtl/lns_mul_int32_pe.v](rtl/lns_mul_int32_pe.v) | `8×8` `LogMul(LNS12×8) + INT32` systolic tile (`51.85 MAC/cyc = 81.0%` utilization, `0.35 B/MAC` measured SRAM traffic) |
| [model/format_kill_test.py](model/format_kill_test.py), [model/m4a_gpt2_pilot.py](model/m4a_gpt2_pilot.py), [model/fast_lns_kernel.cpp](model/fast_lns_kernel.cpp) | Full 32,768-token equal-bit-width GPT-2 (124M) benchmark (`100%` of MACs incl. `lm_head`) + `2.46 G MACs/s` C++17 OpenMP bit-exact `All-LNS16` emulator |
| [model/energy_area_model.py](model/energy_area_model.py), [model/throughput_model.py](model/throughput_model.py) | Like-for-like Yosys 0.71 `xc7` & generic NAND2 GE synthesis scorecard, pre-ASAP7 tile energy breakdown, and equal-footing RTX 4090 roofline |
| [rtl/lane/](rtl/lane/), [model/emlc.py](model/emlc.py), [model/eml_compiler.py](model/eml_compiler.py) | Complex `e11m23` / real `e11m23` SIMT lanes, 4-SM hybrid cluster (`Verilator` bit-exact), and `@emlc.kernel` DAG fuser/scheduler |
| [rtl/bilinear/](rtl/bilinear/), [analog/](analog/) | Fast bilinear co-tiles (`Winograd F(2,3)`, `Quat`, `2×2 CMat`, `Cl(3,0)`) and GF180 weak-inversion translinear `Softmax(4)` SPICE decks |
| [docs/specialist-coprocessor-plan.md](docs/specialist-coprocessor-plan.md), [docs/4090-scale-architecture.md](docs/4090-scale-architecture.md), [HANDOFF_LINUX_EDA.md](HANDOFF_LINUX_EDA.md) | Detailed synthesis/accuracy tables, honest RTX 4090 architecture comparison, and Linux EDA signoff handoff |

---

## 3. Quick Reproduction Commands

```sh
# 1. Bit-exact RTL simulations (Icarus Verilog 13+ & Verilator 5+; pass SIMULATION_SHELL= if native)
make SIMULATION_SHELL= tables
make SIMULATION_SHELL= simulate-unit simulate-bf16-simd simulate-lns simulate-conv simulate-dot-demo
make SIMULATION_SHELL= simulate-systolic simulate-same-shape
make SIMULATION_SHELL= lane-sources simulate-lane simulate-real-lane simulate-mp simulate-soc
make SIMULATION_SHELL= simulate-cluster simulate-transformer-cluster simulate-bilinear

# 2. Like-for-like Yosys 0.71 synthesis scorecard (conventional MACs vs LNS/MXLNS8 PEs & 8x8 tiles)
make SIMULATION_SHELL= synthesize-lns

# 3. 256-bit Arb certificates, compiler tests, roofline & 6-workload specialist suite
python3 model/accuracy_report.py --require-arb --json build/bf16_arb_certificates.json
python3 model/throughput_model.py
python3 model/specialist_benchmark_suite.py

# 4. Offline Pretrained GPT-2 (124M) 32,768-token equal-bit-width kill-test (with cached weights in build/m4a_cache/)
python3 model/format_kill_test.py
```
