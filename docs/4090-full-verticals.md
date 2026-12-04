# Full RTX 4090-Class Multi-Vertical Benchmarks & Analysis

All kernel gate counts, bundle schedules, and bit-exact errors below are measured directly by compiling `@emlc.kernel` functions through `model/emlc.py` + `model/eml_compiler.py` and executing them on the bit-exact `e11m23` simulator (`model/full_4090_benchmarks.py`).

## Target Chip vs. RTX 4090

| Metric | NVIDIA RTX 4090 | **Hybrid EML-4090 (64 SMs @ 2 GHz)** |
|---|---|---|
| Process / Die / Power | TSMC 4N, 608 mm², 450 W | TSMC N5/N6, ~150–200 mm², ~80–120 W |
| Memory | 384-bit GDDR6X (1,008 GB/s) | 256-bit GDDR6 (512 GB/s) or GDDR7 (896 GB/s) |
| Linear Compute | 330 TFLOPS FP16 / 660 TOPS INT8 | **524.3 TOPS** (64 SMs × 2,048 INT4/Ternary MAC tiles) |
| Transcendental / Complex | FP32 SFUs | **2.05 T EML gates/s** (1,024 complex `e11m23` lanes) |
| Compiler / Runtime | CUDA / PTX | **`emlc`** (static warp scheduling, zero HW scoreboards) |

---

## Verified Benchmarks Across All 5 Verticals

| Vertical | Benchmark Kernel | Compiled Cost (`emlc`) | Bit-Exact Max Rel. Err | Hybrid EML-4090 Projected | RTX 4090 Reference |
|---|---|---|---:|---|---|
| **1. Graphics / Ray Tracing** | Ray-Sphere Intersection | 96 EML gates, 36 bundles | `2.55e-06` | **21.3 G rays/s** (EML-only) | ~191 RT-TFLOPS (dedicated BVH RT Cores) |
| **1. Graphics / Shading** | PBR GGX NDF + Schlick Fresnel | 66 EML gates, 30 bundles | `1.39e-06` | **31.0 G shades/s** (~1,871 FPS @ 4K 2spp) | ~82.6 TFLOPS FP32 shading |
| **2. Scientific / Physics** | Gaussian / Heat Kernel | 45 EML gates, 25 bundles | `2.65e-07` | **45.5 G evals/s** | SFU-bottlenecked (~10–20 G evals/s) |
| **2. Complex Wave / RF / Quantum** | Helmholtz Green's Function `exp(ikr)/r` | **13 EML gates**, 13 bundles | `9.97e-07` | **157.5 G complex evals/s** | Needs multi-op FP32 `sin`/`cos`/`div` |
| **3. LLM Inference** | Llama-3 8B (INT4, batch 1) | 11 g/MAC (EML) / 1 op (MAC tile) | `9.27e-07` | **146.7 tok/s** (GDDR6) / **256.8 tok/s** (GDDR7) | ~110–140 tok/s |
| **3. Large LLM Inference** | Llama-3 70B (INT4, 2-card, b1) | Hybrid MAC + EML | — | **14.6 tok/s** (GDDR6) / **25.6 tok/s** (GDDR7) | ~12–16 tok/s (2× 4090) |
| **4. Generative Vision** | SDXL 1024×1024 (20-step, INT4/8) | Hybrid MAC + EML (`SiLU`/`GroupNorm`) | — | **~2.12 img/s** (~0.47 s/img @ 55% MFU) | ~0.5–0.8 img/s (FP16) |
| **5. Edge / Rad-Hard ASIC** | GF180MCU Hybrid Ternary + EML (0.280 mm²) | 13,184 ternary wts + 1 bf16 EML | `4.75e-04` (500/500 MNIST) | **3.09–25.56 GMAC/s**, 0 external RAM, SEU-immune weights | Not applicable (450 W desktop GPU) |

---

## Honest Tradeoffs for Graphics Rendering
- **Where EML-SIMT excels in graphics:** Transcendental shading (`GGX`, `pow`, `exp` fog/volumetrics, `Fresnel`, procedural noise, complex wave/diffraction optics, neural rendering / NeRF / Gaussian Splatting where `exp(-x^2)` dominates!).
- **What full gaming/path-tracing still requires alongside EML:** Dedicated **BVH traversal + triangle intersection units** (like RTX RT Cores) and **texture filtering / raster ROPs** — otherwise ray-tracing BVH branching and bilinear texture fetches burn unnecessary EML cycles.

## Reproduce
```sh
python3 eml-chip/model/full_4090_benchmarks.py
```
