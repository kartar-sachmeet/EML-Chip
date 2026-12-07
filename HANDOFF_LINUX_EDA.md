# EML-Chip Linux EDA & Public-Release Handoff (`v0.4.0-equal-bitwidth-verified`)

**Date:** 2026-12-07  
**Git Remote:** `https://github.com/kartar-sachmeet/EML-Chip.git` (`origin`)  
**Prior Tags:** `v0.2.0-lns16-verified` (`a378ea5`), `v0.3.0-m4a-gpt2-systolic` (`651cf91`)

> **IMPORTANT BEFORE PUSHING TO GITHUB (`git push origin main --tags`):**
> 1. **IP / Patent Check:** Confirm whether `kartar-sachmeet/EML-Chip` is set to **Private** on GitHub if any provisional patent filing is planned around the `bf16` EML table compression, `11.03-kbit` bias-optimal RNE bipartite `LNS16` FMAC, `MXLNS8 Q4.3` 8-entry multiplierless block-log systolic tile, or 9T auto-zeroed subthreshold translinear softmax cell. Public GitHub disclosure starts novelty/grace-period clocks immediately.
> 2. **License & Secrets Verified:** Root `LICENSE` (`Apache-2.0`) and third-party attribution (`model/third_party/eml_certify/README.md`) are in place; full-tree secret scan returned `0` hits; `build/` (including the 523 MB GPT-2 checkpoint cache) is gitignored.

---

## 1. What Was Completed & Verified Locally in Round 4

1. **Same-Shape Complete `8×8` `W8A8` Tile Isolation (`rtl/same_shape_tiles.v`, `sim/same_shape_tiles_tb.v`):**
   - Built four complete `8×8` output-stationary systolic tiles (`MXINT8`, `MXFP8 E4M3`, `MXLNS8 Q3.4`, and **`MXLNS8 Q4.3`**) with **identical** systolic pipeline registers, readout mux, **8× streaming `BF16 → MX8` boundary converters**, and **streaming 8-wide `E8M0` block-max tracker** (`bf16_vec8_block_max`).
   - **Bit-exact RTL verification (`make SIMULATION_SHELL= simulate-same-shape`):** `256 / 256` INT32 accumulators + block-max trackers + combined `E8M0` scales match golden reference with **`0` mismatches**.
   - **Yosys 0.71 like-for-like synthesis (`make SIMULATION_SHELL= synthesize-lns`):**
     - `mxint8_tile_8x8_complete`: **`95,422 GE`** (`64 DSP48`, `3,450 LUT`, `3,144 FF`)
     - `mxfp8_tile_8x8_complete` (`E4M3`): **`82,067 GE`** (`0.860× INT8`, `0 DSP48`, `10,386 LUT`, `3,144 FF`)
     - `mxlns8_tile_8x8_complete` (`Q3.4`, 16-entry LUT): **`79,128 GE`** (`0.829× INT8`, `0.964× MXFP8`, `0 DSP48`, `9,066 LUT`, `3,144 FF`)
     - **`mxlns8_q4_3_tile_8x8_complete` (`Q4.3`, 8-entry LUT):** **`79,720 GE`** (**`0.835× INT8`**, **`0.971× MXFP8`**, **`0 DSP48`**, **`9,034 LUT` = `-13.0%` fewer `xc7` LUTs than `MXFP8`**, `3,144 FF`)

2. **Decisive 32,768-Token Pretrained GPT-2 (124M) Equal-Bit-Width Kill-Test (`model/format_kill_test.py`):**
   - Quantizes **`100%` of model linear & attention MACs** — **including `lm_head` (`wte.weight`, `50,257 × 768`, `31%` of MACs)** and both `QK^T` and `Attn @ V` (with `V` properly block-scaled along its contraction axis `T=1024`).
   - Calibrates `SmoothQuant`, `AWQ` salience, and `GPTQ` Hessian (`actorder=True`, `float64` Cholesky) on `2 × 1,024 = 2,048` full-context tokens strictly disjoint from the `32,768` test tokens, reporting both **32k Perplexity** and **32k Top-1 Next-Token Accuracy**:
     - `FP16` Reference: **`31.3031`** (`+0.00%`), `38.20%` Top-1 Acc
     - `W8A8` `SmoothQuant INT8` (2k-tok offline calib): **`32.0844` (`+2.50%`)**, `37.80%` Top-1 Acc *(best overall `W8A8`)*
     - **`W8A8` `MXLNS8 Q4.3` (block=32, 8-entry LUT, FP32 NL):** **`32.8987` (`+5.10%`)**, **`37.97%` Top-1 Acc** *(best uncalibrated MX `W8A8`)*
     - **`W8A8` `MXLNS8 Q4.3` (block=32, 8-entry LUT + `BF16` EML):** **`32.9311` (`+5.20%`)**, **`37.89%` Top-1 Acc** *(matches `MXFP8` w/ `0` DSPs + hw EML softmax/GELU)*
     - `W8A8` `OCP MXFP8 E4M3` (block=32, `E8M0`): **`32.9775` (`+5.35%`)**, `37.82%` Top-1 Acc
     - `W8A8` `OCP MXINT8` (block=32, `E8M0`): **`34.5251` (`+10.29%`)**, `37.11%` Top-1 Acc
     - `W8A8` `MXLNS8 Q3.4` (block=32, 16-entry LUT + EML): `38.4072` (`+22.69%`), `35.75%` Top-1 Acc *(8-octave range underflows tails)*
     - `W4A8` `GPTQ+AWQ INT4` (block=32, `FP16` sc) `× MXFP8 A`: **`34.9234` (`+11.57%`)**, `36.87%` Top-1 Acc *(best `W4A8`)*
     - `W4A8` `AWQ NVFP4 E2M1` (block=16, `FP8` sc) `× MXFP8 A`: **`35.6015` (`+13.73%`)**, `37.15%` Top-1 Acc
     - `W4A8` `AWQ NVLNS4` (block=16, `FP8` sc) `× MXLNS8-Q4.3 A`: **`35.6976` (`+14.04%`)**, `36.85%` Top-1 Acc *(statistical tie with `NVFP4`)*
     - `W4A8` `AWQ OCP MXFP4 E2M1` (`43.4876`) vs `AWQ MXLNS4` (`95.0372`): `E2M1` wins cleanly at `block=32, E8M0`.

3. **Claim Scrub & CI Hardening:**
   - Removed all `"2.21× RTX 4090"`, `"beats INT8"` (without qualification), and `"-0.11% beats FP16"` phrasing across `docs/specialist-coprocessor-plan.md`, `model/energy_area_model.py`, `model/m4a_gpt2_pilot.py`, `README.md`, and this handoff.
   - Added `simulate-same-shape` to `.github/workflows/eml-certify-ci.yml` and kept multi-minute 523 MB GPT-2 benchmarks offline.

---

## 2. Linux EDA Host Execution Checklist

### Step A — Fast Smoke & Bit-Exact RTL Regression (`< 2 min`)
```sh
make SIMULATION_SHELL= tables
make SIMULATION_SHELL= simulate-unit simulate-bf16-simd simulate-lns simulate-conv simulate-dot-demo
make SIMULATION_SHELL= simulate-systolic simulate-same-shape
make SIMULATION_SHELL= lane-sources simulate-lane simulate-real-lane simulate-mp simulate-soc
make SIMULATION_SHELL= simulate-cluster simulate-transformer-cluster simulate-bilinear
make SIMULATION_SHELL= synthesize-lns
```

### Step B — ASAP7 7 nm OpenROAD Place-and-Route on `rtl/same_shape_tiles.v` (Priority #1)
Run identical OpenROAD-flow-scripts (`PLATFORM=asap7`, target clock period sweep `500 ps` – `1,500 ps`) on the three equal-precision complete `8×8` tiles:
1. `mxint8_tile_8x8_complete`
2. `mxfp8_tile_8x8_complete`
3. `mxlns8_q4_3_tile_8x8_complete`
4. `eml_unit` (standalone `bf16` EML SFU lane)

Dump `.vcd` switching activity from `sim/same_shape_tiles_tb.v` (`$dumpfile` / `$dumpvars`) into OpenSTA `read_vcd` + `report_power` so we obtain **true post-route `µm²`, `Fmax (GHz)`, and `pJ/MAC`** on identical stimulus.

### Step C — Xilinx Vivado Post-Route `Fmax` & Zero-DSP Verification
Synthesize and place-and-route `mxlns8_q4_3_tile_8x8_complete` vs `mxfp8_tile_8x8_complete` vs `mxint8_tile_8x8_complete` on Artix-7 / Kintex-7 / Alveo in Vivado to measure real routed `Fmax` and confirm how many `MXLNS8 Q4.3` tiles fit once all `DSP48E1` columns are exhausted.

### Step D — GF180MCU Signoff & Analog Monte Carlo SPICE
1. **Tiny Tapeout Hosted PDK Replay:** Re-run LibreLane + `tt-support-tools` precheck on `tinytapeout/` against hosted GF180MCU PDK commit `e8daeda7`.
2. **9T Auto-Zeroed Analog Softmax Monte Carlo:** Run `ngspice -b analog/az_softmax4_mc.spice` with GF180MCU `sm141064.ngspice` models to verify Pelgrom mismatch suppression across 100 Monte Carlo trials.

### Step E — Offline GPT-2 Cache Setup on a Fresh Linux Machine (If Re-Running `format_kill_test.py`)
```sh
mkdir -p build/m4a_cache/wikitext-2-raw-v1
curl -fL https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors -o build/m4a_cache/model.safetensors
curl -fL https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/test/0000.parquet \
  -o build/m4a_cache/wikitext-2-raw-v1/test-00000-of-00001.parquet
python3 -u model/format_kill_test.py
```
