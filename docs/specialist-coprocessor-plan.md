# Specialist EML + LNS16 Coprocessor Plan (Yosys-Measured M2 & M6 Update)

> **Positioning:** The RTX 4090 is the wrong opponent as a full GPU (rasterization, BVH RT cores, optical flow, NVENC/NVDEC, DisplayPort, and CUDA/DirectX12). **The right target is a specialist `EML + LNS16` (`exp` / `ln` / `softmax` / `logaddexp`) coprocessor or licensable IP block** competing against the 4090's SFU (`5.16 T ops/s` @ `450 W`) while supporting multiplierless `LNS16` matrix math.

---

## 1. LIVE Yosys 0.71 Synthesis Scorecard (M2 Settled!)

Synthesizing all four blocks live with **Yosys 0.71** (`make synthesize-lns` / `model/energy_area_model.py`) settled the LUT area and private-vs-shared debate:

| Module | `DSP48E1` `[SYNTHESIZED]` | `xc7` LUTs `[SYNTHESIZED]` | `xc7` FFs `[SYNTHESIZED]` | `RAMB18` `[SYNTHESIZED]` | Flattened ASIC GE `[SYNTHESIZED]` | Est. 7nm Logic Area (`0.25 µm²/GE`) `[PROJECTED]` |
|---|---:|---:|---:|---:|---:|---:|
| `eml_unit` (baseline `bf16` EML) | **0** | `881` | `148` | **0** | `6,755 GE` | `1,689 µm²` |
| `bf16_lns16_conv` (`5.125 kbit` conv) | **0** | `119` | `17` | **0** | `978 GE` | `244 µm²` |
| **`eml_lns_unit`** (private `11.03 kbit` bipartite + FMAC) | **0** | **`1,421`** | **`313`** | **0** | **`11,476 GE`** | **`2,869 µm²`** |
| `eml_lns_cluster4` (4 lanes sharing 1× LUT + 1× conv) | **0** | `1,673` | `406` | **0** | `13,467 GE` | `3,367 µm²` |

**Key M2 Silicon Discovery:**
- Yosys logic-optimized all 7 bipartite ROMs (`11.03 kbit`) into **only `+4,721 GE` (`+540 xc7 LUTs`, `0 BRAMs`, `0 DSPs`)** above `eml_unit`!
- **Private lanes beat time-multiplexed LUT sharing:** `4×` private `eml_lns_unit` = `45,904 GE` for `4.0 FMAC/cyc` (**`11,476 GE` per FMAC/cyc**, zero contention) vs `eml_lns_cluster4` = `13,467 GE` for `1.0 FMAC/cyc` (**`13,467 GE` per FMAC/cyc** — worse efficiency per throughput unit!).
- `bf16_lns16_conv` is only **`978 GE` (`119 LUTs`, `0 DSPs`)** and was exhaustively verified on all **`131,072`** 16-bit inputs (`0 mismatches`).

---

## 2. Softmax Regression Root Cause & Fix + Hardware 4-Way FMAC Schedule

1. **Softmax Regression Fixed (`228×` KL reduction):**
   - Root cause: `(v2 + 1) >> 1` on 2×-scaled bipartite sums created a `+0.270 LSB` systematic upward bias that compounded across 11-level softmax trees.
   - Fix: Unbiased round-to-nearest-even `(v2 + v2[1]) >>> 1` (0 extra gates) + per-bin bias-optimal `T0` cut mean ADD bias `43×` to `-0.006 LSB`.
   - Verified with **real hardware `bf16 ↔ LNS16` converters** (`49,152` b2l + `49,152` l2b calls) and strict non-negative Generalized KL gates across flat (`7.53e-6`), normal (`1.73e-5`, **228× better** than `3.94e-3`), and peaked (`7.16e-6`) attention.
2. **4-Way Interleaved Scheduled FMAC Hardware Demo (`rtl/eml_lns_dot_demo.v`):**
   - Because `eml_lns_unit` has **3 registered stages + 1 combinational output stage** (4-cycle dependent-issue latency), a single accumulator gets `0.25 MAC/cyc`.
   - Interleaving 4 partial sums (`acc[k % 4]`) with same-cycle forwarding + a deterministic 4→2→1 final tree was verified live in Icarus Verilog (`0 mismatches`):
     - `K = 64`: `76` cycles, `9` drain/tree stalls → **`0.842 MAC/cyc` sustained**
     - `K = 256`: `268` cycles, `9` drain/tree stalls → **`0.955 MAC/cyc` sustained**
   - At `K = 4,096` dot products, this exact **4-way hardware schedule** cuts error **`2.6×`** vs sequential (`rel_RMS = 9.87e-3`, `cos = 0.999955`).

---

## 3. M6 Three-Level Energy Model (`model/energy_area_model.py` `[PROJECTED]`)

Even if lane logic is tiny (`~0.35 pJ/FMAC` @ 7 nm), **data movement dominates** — directly confirming Claude's `LNS8`/`LNS4` weight insight and GPT's SRAM warning:

| Weight Format & Memory Regime | Lane Logic | Local SRAM (64 KB) | Off-Chip DRAM | Total Energy / MAC | Equiv. TOPS/W `[PROJECTED]` |
|---|---:|---:|---:|---:|---:|
| `LNS16` uncached (DRAM every op) | `0.35 pJ` | `6.00 pJ` | `60.00 pJ` | `66.35 pJ` | `0.03 TOPS/W` |
| `LNS16` SRAM-tiled (`64×` reuse) | `0.35 pJ` | `6.00 pJ` | `0.94 pJ` | `7.29 pJ` | `0.27 TOPS/W` |
| `LNS8` weights SRAM-tiled (`64×` reuse) | `0.35 pJ` | `4.50 pJ` | `0.70 pJ` | `5.55 pJ` | `0.36 TOPS/W` |
| `LNS4` weights SRAM-tiled (`64×` reuse) | `0.35 pJ` | `3.75 pJ` | `0.59 pJ` | `4.69 pJ` | `0.43 TOPS/W` |

*(Illustrative pre-ASAP7 numbers; ASAP7 OpenROAD P&R + real SRAM macro CACTI/OpenRAM numbers will replace these estimates.)*

---

## 4. Next Milestones (Unblocked)

1. **`M4a` — Real Pretrained GPT-2 Small (`124M`) on WikiText-2** (using our fast pure-PyTorch `int32` path `torch_lns16_matmul_fast`, `3.9 ms` for `16×256@256×32` on CPU!) comparing FP16, `LNS16` (with real `bf16↔LNS16` converter), `LNS8`, and `LNS4` weights against a strict **`≤ 1%` perplexity rise** gate.
2. **`M6` — ASAP7 OpenROAD P&R** on 1× `eml_unit`, 1× `eml_lns_unit`, and 1× `bf16_lns16_conv` to measure real post-PnR `µm²`, `Fmax`, and `pJ/op`.
