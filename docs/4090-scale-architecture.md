# EML Architecture Roadmap & Honest Comparison Against RTX 4090

> **Provenance Legend:** Every figure in this document is explicitly labeled:
> - **`[MEASURED]`** — extracted physical signoff or hardware run
> - **`[SIMULATED]`** — bit-exact Verilator / Icarus / ngspice / Python model simulation
> - **`[SYNTHESIZED]`** — Yosys standard-cell or FPGA post-synthesis (not placed/routed)
> - **`[PROJECTED]`** — analytical roofline or unverified process/frequency scaling

---

## 1. Honest Verdict on "Beating an RTX 4090"

An **NVIDIA RTX 4090** (`TSMC 4N`, `608 mm²`, `450 W`, `1,008 GB/s GDDR6X`, `24 GB VRAM`, `330.3 TFLOPS FP16` / `~1,321 TOPS dense INT4` `[PUBLISHED]`) dominates raw single-stream LLM throughput whenever evaluated on equal footing:

- **Why the previous comparison was unfair:** Comparing a 100% memory-bandwidth ceiling on our target chip (`512 GB/s`) against a *measured* 40–50% efficiency on the 4090 is invalid. Under the **exact same formula** (`model/throughput_model.py`, including KV cache and 45% sustained DRAM efficiency, with the 4090 also able to run INT4 or 2-bit ternary):
  - **Llama-3 8B (INT4, ctx 2k, b1, 45% BW eff.):** RTX 4090 = **`120.7 tok/s` (`0.27 tok/J`)** vs. Target GDDR6 512 GB/s = **`61.3 tok/s` (`0.61 tok/J`)** `[PROJECTED]` vs. Target GDDR7 896 GB/s = **`107.3 tok/s` (`0.89 tok/J`)** `[PROJECTED]`.
  - **Peak linear compute:** RTX 4090 dense INT4 (`~1,321 TOPS` `[PUBLISHED]`) exceeds the projected 64-SM hybrid MAC array (`524.3 TOPS` `[PROJECTED]`, which itself assumes an unverified `32×` scale-up from our `64 MAC/cyc` RTL tile to `2,048 MAC/cyc` and an unverified `2.0 GHz` clock).
- **The architectural reality of Hybrid mode:** In a standard Transformer, ~92–96% of ops are linear `W·x` dot products. Offloading those to an INT4/ternary MAC tile means **the MAC tile and memory bandwidth do the heavy lifting, not EML** — EML only accelerates the ~4–8% nonlinear/transcendental tail (`softmax`, `RMSNorm`, `RoPE`, `SiLU/GELU`).

**Therefore, the real positioning is NOT "beats a 4090 on raw tok/s":**
1. **Efficiency (`tok/J` and `tok/$`)** on natively ternary models (e.g., BitNet b1.58) and edge/appliance silicon.
2. **EML-Native & SFU-Bound Compute (Path #2):** Using **multiplierless real-only `bf16` EML SIMD arrays** (`rtl/eml_bf16_simd.v`, 0 DSPs, 4-cycle latency) for workloads where `exp`/`ln` IS 60–100% of the compute (3D Gaussian Splatting, EML-native neural layers, probabilistic inference, audio spectral/log-mel) and **complex `e11m23` lanes** for wave/quantum/optics PDEs where GPUs are SFU-starved.
3. **Subthreshold Analog Physics (Path #3):** Nanowatt translinear `exp`/`ln`/softmax cells in weak-inversion MOSFETs (`analog/az_softmax4_mc.spice`).

---

## 2. Verified Hardware Scorecard (Strictly Separating Measured vs. Projected)

All synthesis/PnR numbers are parsed directly by `model/report_silicon_numbers.py`:

| Block | Provenance | Measured / Synthesized Resources | Important Caveats |
|---|---|---|---|
| `tt_um_kartar_eml_memory` (16-word `bf16` EML) | **`[MEASURED]`** Post-PnR GDSII | GF180MCU `711.2 × 325.4 µm` (`0.231 mm²`), **20 MHz** across all 9 corners (`+3.50 ns` setup, `+0.117 ns` hold), **0 Magic DRC / 0 LVS / 0 cap / 0 slew**, 12/12 local TT prechecks, 331,268/331,268 vectors | Truly **multiplierless** (0 multipliers). Local PDK rev `54435919` must be re-run on hosted TT PDK `e8daeda7` before submission. |
| `eml_bf16_simd` (16-lane real `bf16` EML SIMD) | **`[SIMULATED]`** Icarus Verilog 13.0 | 16 parallel multiplierless `eml_unit` lanes, 3 reg stages + comb out, 0 multipliers; **65,536 vector lanes (0 mismatches)** | Reuses verified `rtl/eml_unit.v`; FPGA/ASIC PnR pending. |
| `eml_lns_unit` (unified `bf16` EML + 11.03-kbit bipartite `LNS16` FMAC) | **`[SIMULATED]`** Icarus Verilog 13.0 | 0 multipliers across all 5 modes (`EML`, `MUL`, `ADD`, `SUB`, single-cycle `FMAC`); **11.03 kbit** bipartite ROMs (23.7× smaller than 262 kbit); **21,766 vectors (0 mismatches)** | ASAP7 single-lane PnR + LUT-sharing area/energy measurement pending. |
| `hybrid_ternary_eml_top` (MNIST + `bf16` EML) | **`[SYNTHESIZED]`** / **`[MEASURED]`** PnR | Pre-PnR stdcells: **`0.280 mm²`** (`25.6 kGE`) `[SYNTHESIZED]`. Post-PnR core: **`0.793 mm²`** (`0.458 mm²` stdcells + `0.336 mm²` fill, `54,544` inst), `29.5 MHz` (`tt`) / `19.8 MHz` (`ss`), **`390 mW`** (OpenROAD `tt 25°C 5V` post-PnR power estimate), 0 setup/hold, 0 Magic DRC, 0 LVS, 500/500 MNIST `[SIMULATED]` | **Open PnR blockers:** `1,459` max-slew violations (`ss` corners), `164` max-cap, `56` max-fanout, KLayout DRC skipped; depends on external `../hardwired-classifier` repo. |
| `eml_lane` (1× complex `e11m23`, 49-cyc pipe) | **`[SYNTHESIZED]`** / **`[SIMULATED]`** | Xilinx `xc7`: **`44 DSP48E1`**, `10,824 LUT`, `7,292 FF`, `17 RAMB18`; 161,458/161,458 vectors | **NOT multiplierless** (uses 44 DSPs for quadratic interpolation & complex products). Unplaced — **Vivado Fmax unknown** (100 MHz is `[PROJECTED]`). |
| `eml_real_lane` (1× lean real `e11m23`, 30-cyc) | **`[SYNTHESIZED]`** / **`[SIMULATED]`** | Xilinx `xc7`: **`13 DSP48E1`** (`-70.5%`), `3,225 LUT`, `2,192 FF`, `6 RAMB18` | Unplaced — Vivado Fmax unknown. |
| `hybrid_mac_array` (`16×4 = 64` INT4/2b-Ternary MACs/cyc) | **`[SYNTHESIZED]`** / **`[SIMULATED]`** | GF180: **`0.423 mm²`** (`20,921` cells, `38.5 kGE`); Xilinx `xc7`: **`0 DSP48E1`**, `5,454 LUT`, `410 FF` | Multiplierless shift-add (`0 DSP`). Scaling `32×` to `2,048 MACs/SM` is `[PROJECTED]` and not yet built/verified in RTL. |
| `hybrid_transformer_cluster` (4 SMs: 256 MACs/cyc + 8 complex + 8 real EML lanes) | **`[SIMULATED]`** Verilator | Verilator bit-exact: 4 autonomous projection + activation micro-layers (`Real Exp`, `Sigmoid`, `FastGELU`, `Complex RoPE`), `49,152` MACs + `1,024` 70b DRAM writebacks in `3,340` cycles (`96` overlap cycles), 0 mismatches | Tested against simulated AXI4 DRAM on synthetic micro-layers (not a full pretrained Transformer model). |
| Bilinear co-tiles (`rtl/bilinear/`) | **`[SYNTHESIZED]`** / **`[SIMULATED]`** | `winograd_f23_4mult`: `24→18` DSP (`-25%`); `quat_8mult`: `16→8` DSP (`-50%`); `cmat2_21mult`: `32→24` DSP (`-25%`); `cl30_21mult`: `256→96` DSP (`-62.5%`); 4,400/4,400 checks | LUTs increase on all 4 tiles; `sym3_matmul_18mult` regressed (`96→108` DSP) and was excluded. |
| Analog Softmax(4) (`analog/`) | **`[SIMULATED]`** ngspice / **`[MODELED]`** Python | `az_softmax4.spice`: 4 matched GF180 `nfet_03v3` DC sweep = `9.76` intrinsic ENOB @ `66 nW` `[SIMULATED]`. `analog_eml_model.py`: 9T auto-zeroed EKV + Pelgrom mismatch = `6.37` ENOB @ `297 nW` `[MODELED]`. `az_softmax4_mc.spice`: full 9T switched-cap auto-zero + Monte Carlo deck ready for ngspice run. | 4T SPICE deck used ideal DC current source without mismatch; run `az_softmax4_mc.spice` on Linux PDK host to validate auto-zeroing + Pelgrom mismatch in SPICE. |

---

## 3. Why Earlier Area, Clock, and Scaling Assumptions Were Speculative

To keep future planning rigorous:
- **Flat `160×` GF180→N5 area scaling is invalid** for full chips: SRAM bitcells, GDDR/PCIe PHYs, clock trees, power delivery, and analog pads do not shrink at logic-gate ratios. Logic-only area estimates (`report_silicon_numbers.py`) cannot be summed into a credible N5 die-size claim without physical SRAM macro + PHY IP floorplanning.
- **`2.0 GHz` is unverified:** Moving from GF180 (`20–30 MHz`) to an advanced node typically buys `10–20×`, not `70–100×`, without deep microarchitectural re-pipelining and physical STA (e.g., open-source ASAP7 OpenROAD P&R).
- **Lane-count consistency:** The verified RTL cluster (`hybrid_transformer_cluster.v`) has **4 SMs × 4 EML lanes/SM = 16 EML lanes** (8 complex + 8 real). The paper 64-SM target (`TARGET_HYBRID_4090`) projects **64 SMs × 16 EML lanes/SM = 1,024 EML lanes** (projected: 256 complex + 768 real), which has not been built or placed.
- **2-card Llama-3 70B memory requirement:** INT4 weights (`~35 GB`) + KV cache require at least `2 × 24 GB = 48 GB` VRAM across two cards (does **not** fit on `2 × 16 GB` GDDR6 cards).

---

## 4. Concrete Next Milestones (Audit-Aligned)

1. **Immediate (Completed in this cleanup):** Equal-footing roofline (`model/throughput_model.py`), provenance labels, RTL simulation CI (`.github/workflows/eml-certify-ci.yml`), EML-native PyTorch quality benchmark (`model/eml_native_experiment.py`), multiplierless real `bf16` SIMD RTL (`rtl/eml_bf16_simd.v`), and 9T auto-zeroed Monte Carlo SPICE deck (`analog/az_softmax4_mc.spice`).
2. **Next on Linux/PDK host:** Put repo under git + vendor `hardwired-classifier`; re-run Tiny Tapeout precheck on PDK `e8daeda7`; clean up `hybrid_pnr` slew/cap/KLayout DRC; run `ngspice` on `analog/az_softmax4_mc.spice`; get real Vivado Fmax on `eml_lane`, `eml_real_lane`, and `eml_bf16_simd`, and run ASAP7 OpenROAD P&R on one SM.
3. **Hardware milestone:** Run a real trained model (BitNet b1.58 2B4T or EML-native model) end-to-end on an FPGA board with real DRAM/HBM and measure actual sustained bandwidth efficiency and perplexity.
