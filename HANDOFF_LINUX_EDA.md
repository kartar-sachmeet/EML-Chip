# EML-Chip Handoff (Git Committed + Live RTL & Yosys 0.71 Verified on macOS)

**Date:** 2026-12-07  
**Status:** Repository is under Git with a real initial commit; all hardware simulations (**Icarus Verilog 13.0**) AND gate/FPGA syntheses (**Yosys 0.71**) ran live on this Mac and passed with `0 mismatches`.

---

## 1. Live-Verified RTL Simulations (macOS Icarus Verilog 13.0)

| Target | Live Result | Log |
|---|---|---|
| `rtl/eml_unit.v` | **`331,268 / 331,268` vectors, `0 mismatches` — PASS** | `build/simulate_unit.log` |
| `rtl/eml_bf16_simd.v` (16-lane `bf16` EML) | **`65,536` vector lanes, `0 mismatches` — PASS** | `build/simulate_bf16_simd.log` |
| `rtl/eml_lns_unit.v` (bias-opt 11.03-kbit bipartite + FMAC) | **`21,766` vectors (5 modes + edges), `0 mismatches` — PASS** | `build/lns/simulate_lns.log` |
| `rtl/bf16_lns16_conv.v` (`bf16 <-> LNS16` converter) | **`131,072 / 131,072` exhaustive words, `0 mismatches` — PASS** | `build/lns/simulate_conv.log` |
| `rtl/eml_lns_dot_demo.v` (4-way interleaved FMAC schedule) | **`K=64`: 76 cyc (`0.842 MAC/cyc`), `K=256`: 268 cyc (`0.955 MAC/cyc`), 9 stalls, `0 mismatches` — PASS** | `build/lns/simulate_dot_demo.log` |
| `rtl/bilinear/*.v` | **`4,400` scalar checks, `0 mismatches` — PASS** | `build/bilinear/simulate_bilinear.log` |

---

## 2. Live Yosys 0.71 Synthesis Numbers (M2 Settled!)

| Block | `DSP48E1` | `xc7` LUTs | `xc7` FFs | `RAMB18` | Flattened ASIC GE | Est. 7nm Area |
|---|---:|---:|---:|---:|---:|---:|
| `eml_unit` | 0 | 881 | 148 | 0 | 6,755 GE | 1,689 µm² |
| `bf16_lns16_conv` | 0 | 119 | 17 | 0 | 978 GE | 244 µm² |
| `eml_lns_unit` (private 11.03 kbit + FMAC) | 0 | 1,421 | 313 | 0 | 11,476 GE | 2,869 µm² |
| `eml_lns_cluster4` (4 lanes sharing 1× LUT) | 0 | 1,673 | 406 | 0 | 13,467 GE | 3,367 µm² |

- **M2 Conclusion:** Combinational logic compression in Yosys shrinks the entire 11.03-kbit bipartite LUT + FMAC datapath to **`+4,721 GE` (`0 BRAMs`, `0 DSPs`)**. Private lanes (`11,476 GE / FMAC/cyc`) beat 4-way time-multiplexed LUT sharing (`13,467 GE / FMAC/cyc`).

---

## 3. Live Accuracy & Stress-Test Summary (`model/specialist_benchmark_suite.py`)

- **Softmax regression root-caused & fixed (`228×` KL drop):** Unbiased RNE halving `(v2 + v2[1]) >>> 1` + bias-optimal `T0` cut ADD table bias `43×` (`+0.270 → -0.006 LSB`). With real hardware `bf16 ↔ LNS16` converters: normal `8×2048` `gen_KL = 1.73e-5`, flat `7.53e-6`, peaked `7.16e-6`.
- **`K=4,096` dot product:** TREE `2.70e-3` (`0.999996`), **4-WAY HW `9.87e-3` (`0.999955`)**, SEQ `2.53e-2` (`0.999687`).
- **Full-LNS Toy 2-Layer Char-LM (with REAL hardware converters at every boundary):** FP32 `15.4626` → PTQ ternary `18.3073` (`+2.8447`) → Full LNS+EML **4-WAY HW `15.4715` (`+0.0089`)**.
- **Pure-PyTorch fast `int32` matmul (`torch_lns16_matmul_fast`):** `3.9 ms` for `16×256 @ 256×32` on CPU (`1.91e-6` = 1 FP32 ULP vs NumPy) — ready for `M4a` GPT-2 small!

---

## 4. Next Steps

1. **`M4a`:** Run pretrained **GPT-2 small** on WikiText-2 with `torch_lns16_matmul_fast` + real `bf16↔LNS16` converter + `LNS8`/`LNS4` weight sweep (`≤ 1%` PPL rise gate).
2. **`M6`:** Run **ASAP7 OpenROAD P&R** on 1× `eml_unit`, 1× `eml_lns_unit`, and 1× `bf16_lns16_conv` to measure real post-PnR `µm²`, `Fmax`, and `pJ/op`.
3. **Separate Linux/PDK track:** Vendor `hardwired-classifier`, re-check Tiny Tapeout on PDK `e8daeda7`, clean up `hybrid_pnr` slew/cap/KLayout DRC, and run `ngspice -b analog/az_softmax4_mc.spice`.
