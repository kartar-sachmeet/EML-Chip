# Achieving RTX 4090-Equivalent AI Performance Without 4090 Specs

An **RTX 4090** (TSMC 4N, 608 mm², 76.3B transistors, 450 W, 1,008 GB/s GDDR6X) delivers ~100–140 tok/s on Llama-3 8B (Q4/INT4) and ~330 TFLOPS FP16 dense because it pays massive silicon and power budgets for general graphics, FP32, hardware warp schedulers, and coherent L1/L2 caches.

This document outlines how our **Hybrid Ternary/INT4 + EML-SIMT + Static `emlc` Compiler** architecture can match **4090-equivalent LLM & ML inference performance** with **different, far leaner specs** (~120–200 mm² die, ~60–120 W, commodity GDDR6/LPDDR5X).

---

## 1. Core Architectural Principle: Split Math by Physics, Not Brute Force

| Workload Share | Operation Type | RTX 4090 Approach | Our Hybrid EML-SIMT Approach | Why It Wins |
|---|---|---|---|---|
| **~92–96% of ops** | Dense linear projections (`W·x`) | FP16/FP8 Tensor Cores + massive RF/L1/L2 | **Ternary (`{-1,0,+1}`) / INT4 LUT-MAC streaming tiles** (generalizing `hardwired-classifier/` into programmable SRAM-backed tiles) | **Zero FP16 multipliers**; 10–20× higher ops/mm² and ops/W; 0.5–1 B/wt cuts DRAM traffic 4–8× |
| **~4–8% of ops** | `softmax`, `RMSNorm`, `RoPE`, `SiLU/GELU`, attention scaling, symbolic/physics | FP32 SFUs + warp-divergent scalar ALU code | **Complex `e11m23` EML-SIMT lanes** (`rtl/lane/eml_lane.v`) driven by our combined-step compiler (`eml_compiler.py`) | Uniform 1-op transcendental fabric (`sigmoid` = 5 gates, `softmax(4)` = 37 gates, `rsqrt` = 8 gates) with 24-bit accuracy |
| **Control & Scheduling** | Dependency & memory orchestration | Power-hungry dynamic warp scoreboards + HW caches | **Static ahead-of-time scheduling in `emlc` (`model/emlc.py`)** with deterministic `W >= L` warp interleaving & double-buffered DMA | Eliminates hardware scoreboards, branch-divergence logic, and cache-coherency area (Groq/TPU-style determinism) |
| **Optional Edge Assist** | Always-on sensor / shallow softmax | Digital ADC + GPU wake-up | **Auto-zeroed subthreshold analog translinear cells** (`model/analog_eml_model.py`, 6.37 ENOB @ 0.30 µW) | Sub-microwatt continuous-time gating before waking digital SMs |

---

## 2. Target Non-4090 Specs That Match 4090 LLM Throughput

Using measured figures from `model/throughput_model.py` and `model/eml_multiprocessor.py`:

| Parameter | RTX 4090 (Reference) | **EML-Hybrid-4090 (Target ASIC)** |
|---|---|---|
| Process / Clock | TSMC 4N (5 nm), 2.52 GHz | TSMC N5 / N6, **2.0 GHz** |
| Die Area / TDP | 608 mm², **450 W** | **~150–200 mm²**, **~80–120 W** |
| Memory | 384-bit GDDR6X (1,008 GB/s, 24 GB) | **256-bit GDDR6 / GDDR7 (512–896 GB/s, 16–32 GB)** |
| Compute Array | 128 SMs (FP32 + FP16 Tensor) | **64 Hybrid SMs**: each = 256-wide INT4/Ternary MAC tile + **16 `e11m23` EML lanes** (1,024 EML lanes total) |
| On-Chip Dequantizer | Software/Tensor unpack | **Hardware INT4/INT8 → shift-weight LUT** (`rtl/lane/eml_fpga_soc.v`) |
| **Llama-3 8B (INT4, batch 1)** | ~110–140 tok/s | **~147 tok/s** (at 512 GB/s GDDR6) to **~250 tok/s** (at 896 GB/s GDDR7) |
| **Llama-3 8B (INT8, batch 1)** | ~65–80 tok/s | **~73 tok/s** (512 GB/s) to **~128 tok/s** (896 GB/s) |
| **Llama-3.2 1B (INT4, batch 1)** | ~450+ tok/s | **~1,052 tok/s** (512 GB/s, memory-ceiling) |

### Why 1,024 EML Lanes + 64 Ternary/INT4 Tiles Suffice
- In **pure EML** (no ternary/INT4 linear tiles), saturating 512 GB/s on INT4 Llama-3 8B (146.7 tok/s) requires **12,130 EML lanes @ 1 GHz** (or ~6,065 lanes @ 2 GHz).
- In **Hybrid mode**, the INT4/Ternary MAC tiles absorb the 6.98B weight MACs/token (~93% of ops), leaving only the ~5–8% nonlinear/attention/normalization ops for the EML lanes — so **1,024 EML lanes @ 2 GHz** easily keep up with **512–896 GB/s** with huge headroom for scientific/neuro-symbolic workloads.

---

## 3. Our Own CUDA Equivalent: `emlc` (`model/emlc.py`)

Instead of porting NVIDIA's legacy PTX/CUDA stack (which assumes dynamic warp schedulers, 32-thread SIMT lockstep divergence, and FP32 register-pressure heuristics), `emlc` is purpose-built for deterministic EML-SIMT:

1. **Frontend (`@emlc.kernel`):** Triton/CUDA-like Python DSL for writing fused kernels (`rmsnorm`, `softmax`, `fast_gelu`, `silu`, `dot`, custom EML/physics graphs).
2. **Domain-Fusing Middle-End (`eml_compiler.py`):**
   - Tracks values across **linear, exponential, geometric (`Log`/`shift1`), and harmonic (`1/x`)** domains simultaneously.
   - Eliminates `exp`/`Log` round-trips, collapses constant subtrees, and deduplicates constant slots.
3. **Static Back-End & Quantizer (`emlc.py`):**
   - Statically schedules bundles across `LANES` with exact `W >= L` warp interleaving (**0 hardware hazard stalls**).
   - Generates 256-entry **INT8 → complex shift-weight LUTs** (`Log(e - Log(w))`) for the hardware dequantizer in `rtl/lane/eml_fpga_soc.v`.
   - Emits packed 81-bit binary instruction bundles directly runnable on `eml_multiprocessor.v` / `eml_fpga_soc.v`.

---

## 4. Roadmap from Today's Verified RTL to Tapeout

1. **Verified Today:**
   - `rtl/lane/eml_multiprocessor.v` + `rtl/lane/eml_fpga_soc.v`: 4-lane `e11m23` EML-SIMT + hardware INT8 shift-weight LUT dequantizer, verified bit-exact in Verilator.
   - `rtl/hybrid/hybrid_ternary_eml_top.v` + `hybrid_chip_core.sv`: 13k ternary weights + bfloat16 EML softmax, verified bit-exact on 500 MNIST images and synthesized to **0.280 mm²** on GF180MCU (33% of a wafer.space quarter slot).
2. **Next Milestone (FPGA Prototype):** Synthesize `eml_fpga_soc.v` + Vivado MIG DDR3 controller + UART bridge on an **Arty A7-100T** or **Nexys Video**, running TinyStories-1M compiled via `emlc.py`.
3. **Next Silicon Milestone (GF180MCU / 28 nm MPW):** Tape out `hybrid_chip_core.sv` on a wafer.space GF180MCU quarter/full slot (optionally with a 9-transistor auto-zeroed analog softmax test cell on `NUM_ANALOG_PADS`), then port the programmable Hybrid SM (INT4/Ternary tile + EML lanes) to 28 nm / 12 nm / 5 nm.
