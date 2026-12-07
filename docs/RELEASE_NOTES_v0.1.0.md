# EML-Chip v0.1.0 — Exp-Minus-Log Silicon, EML-SIMT Multiprocessor, `emlc` Compiler, Hybrid GF180 ASIC & Analog Physics

**Author:** Sachmeet Singh Bhatia  
**Tag:** `v0.1.0` (commit `ecc81ed`)  
**License:** Apache-2.0  

This release archives the RTL, Python bit-exact models, combined-step SIMT compiler (`emlc`), GF180MCU synthesis/signoff artifacts, and subthreshold analog models for Exp-Minus-Log (`eml(a, b) = exp(a) - ln(b)`) computing hardware.

---

## Highlights Included in `v0.1.0` (with Provenance)

### 1. GF180MCU Tiny Tapeout EML Compute-in-Memory Macro (`tt_um_kartar_eml_memory`) `[MEASURED / SIMULATED]`
- 16-word `bfloat16` in-place compute memory (`rtl/eml_compute_memory.v`, `rtl/eml_unit.v`) with lookup tables synthesized as fixed logic gates (**truly multiplierless**, zero iterative algorithms).
- **Verified `[SIMULATED]`:** 331,268 test vectors, 0 mismatches against `model/eml_model.py`.
- **Signed off at 20 MHz `[MEASURED]`** on GF180MCU (`2×2` Tiny Tapeout tiles, 711.20 × 325.36 µm die, Magic DRC & Netgen LVS clean, all 9 timing corners and 12 local prechecks passed; replayable checkpoint in `tinytapeout/signoff/`). *Pre-submission note: local PDK rev `54435919` must be re-checked against hosted TT PDK `e8daeda7`.*

### 2. 4-Lane Complex `e11m23` EML-SIMT Multiprocessor & FPGA SoC `[SYNTHESIZED / SIMULATED]`
- **Complex `e11m23` Lane (`rtl/lane/eml_lane.v`):** 11-bit exponent, 24-bit significand (35 bits/part), 49-cycle pipeline, bit-exact verified on 161,458 vectors (`44 DSP48E1`, `17 RAMB18E1`, ~10.8k LUTs on Xilinx Artix-7 `[SYNTHESIZED]`; **uses 44 DSP multipliers**, not multiplierless; Vivado place-and-route Fmax pending).
- **4-Lane Multiprocessor (`rtl/lane/eml_multiprocessor.v`):** 64-thread × 32-slot warp register file, 16-slot uniform file, 81-bit bundle instruction memory, same-cycle writeback bypass; verified bit-exact in Verilator on a 64-thread `RMSNorm(4) → Softmax(4) → FastGELU(4)` block (**256 complex outputs, 3,891 cycles, 0 mismatches `[SIMULATED]`**).
- **FPGA SoC + Hardware INT8 Dequantizer (`rtl/lane/eml_fpga_soc.v`):** 256-entry on-chip INT8 → 70-bit complex shift-weight LUT dequantizer (`Log(e - Log(w))`); verified bit-exact in Verilator (**64 INT8 weights dequantized and multiplied in 307 cycles, 0 mismatches `[SIMULATED]`**).

### 3. `emlc` — Combined-Step EML Compiler (`model/emlc.py`, `model/eml_compiler.py`) `[SIMULATED]`
- Tracks values across **linear, exponential, geometric (`Log`/`shift1`), and harmonic (`1/x`)** domains to fuse adjacent operations directly into minimal EML gates (`sigmoid` = 5 gates, `x + y` = 7 gates, `sqrt`/`rsqrt` = 8 gates, `softmax(4)` = 37 gates, `layernorm(4)` = 109 gates, 1-word shift-weight MAC = 11 gates).
- Compiles `@emlc.kernel` functions directly into 81-bit hardware bundles and INT8 shift-weight LUTs. *(Research compiler: no PyTorch/ONNX graph import or host device driver yet.)*

### 4. Hybrid Hardwired-Ternary + EML GF180MCU ASIC (`rtl/hybrid/`) `[SYNTHESIZED / SIMULATED]`
- Combines 13,184 hardwired ternary MNIST weights (from sibling `hardwired-classifier` repo) with a pipelined bfloat16 `eml_unit` softmax post-processor (`hybrid_ternary_eml_top.v`) and wafer.space padring wrapper (`hybrid_chip_core.sv`).
- **Verified `[SIMULATED]`:** 500 real MNIST images (500 digits + 5,000 bfloat16 EML softmax ops + direct EML mode), **0 mismatches**.
- **Synthesis & PnR:** **0.280 mm²** pre-PnR stdcell area (`25.6 kGE` `[SYNTHESIZED]`); LibreLane post-PnR core **0.793 mm²** (`0.458 mm²` stdcells + fill, `29.5 MHz` tt / `19.8 MHz` ss, `390 mW` tt estimate, 0 setup/hold, 0 Magic DRC, 0 LVS; *open cleanup: slow-corner max-slew/max-cap/fanout violations and skipped KLayout DRC*).

### 5. Subthreshold GF180MCU Analog Softmax & Roofline Models `[SIMULATED / PROJECTED]`
- `analog/az_softmax4.spice`: 4-transistor matched GF180 `nfet_03v3` ngspice DC sweep (`9.76` intrinsic ENOB @ `66 nW` `[SIMULATED]`).
- `model/analog_eml_model.py`: Python EKV weak-inversion MOSFET model with Pelgrom mismatch and shot/$kT/C$ noise projecting **9-transistor auto-zeroed Softmax(4)** at **6.37 ENOB / 0.297 µW** `[MODELED]`.
- `docs/4090-scale-architecture.md`, `docs/4090-full-verticals.md`, `model/throughput_model.py`: Equal-footing roofline and multi-vertical kernel benchmarks `[PROJECTED]`.
