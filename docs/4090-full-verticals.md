# Multi-Vertical Kernel Verification & Equal-Footing Roofline

Every kernel gate count and numerical error below is **`[SIMULATED]`** bit-exact by compiling `@emlc.kernel` functions through `model/emlc.py` + `model/eml_compiler.py` on `complex_eml_model.py`. All full-chip throughput figures are **`[PROJECTED]`** from `model/throughput_model.py` using identical sustained bandwidth efficiency (`45%`) and KV-cache accounting for both our target and the RTX 4090.

---

## 1. Equal-Footing LLM Decode Roofline (Weights + KV Cache, 45% Sustained BW Eff.)

Run `python3 model/throughput_model.py` to reproduce every cell directly:

| Model & Precision (batch = 1) | Traffic (Weights + KV) | RTX 4090 (`1,008 GB/s`, `450 W`, `24 GB`) | EML-Hybrid GDDR6 (`512 GB/s`, `100 W`, `16 GB`) `[PROJECTED]` | EML-Hybrid GDDR7 (`896 GB/s`, `120 W`, `24 GB`) `[PROJECTED]` |
|---|---:|---:|---:|---:|
| **Llama-3 8B INT4** (ctx 2k) | `3.49 + 0.27 = 3.76 GB` | **120.7 tok/s** (`0.27 tok/J`) | 61.3 tok/s (`0.61 tok/J`) | 107.3 tok/s (`0.89 tok/J`) |
| **Llama-3 8B 2b Ternary** (ctx 2k) | `1.74 + 0.27 = 2.01 GB` | **225.3 tok/s** (`0.50 tok/J`) | 114.4 tok/s (`1.14 tok/J`) | 200.3 tok/s (`1.67 tok/J`) |
| **Llama-3 8B 2b Ternary** (ctx 32k) | `1.74 + 4.29 = 6.04 GB` | **75.1 tok/s** (`0.17 tok/J`) | 38.1 tok/s (`0.38 tok/J`) | 66.8 tok/s (`0.56 tok/J`) |
| **BitNet b1.58 2B4T-class** (ctx 2k) | `0.52 + 0.16 = 0.68 GB` | **668.7 tok/s** (`1.49 tok/J`) | 339.7 tok/s (`3.40 tok/J`) | 594.4 tok/s (`4.95 tok/J`) |
| **Llama-3 70B INT4** (ctx 2k, 2-card) | `34.23 + 0.67 = 34.90 GB` | **26.0 tok/s** (`2×24 GB` fits) | *Does not fit `2×16 GB`* | 23.1 tok/s (`2×24 GB` fits) |

**Key takeaway:** On equal bandwidth-efficiency terms, the RTX 4090 wins raw single-stream `tok/s` because it has higher memory bandwidth (`1,008 GB/s`) and higher dense INT4 peak (`~1,321 TOPS` vs `524 TOPS` `[PROJECTED]`). Any advantage on standard LLMs comes from **energy efficiency (`tok/J`)** and **die/system cost** on natively ternary models — **not** raw speed. Furthermore, model perplexity under INT4/ternary quantization must be measured on real checkpoints (e.g., BitNet b1.58 2B4T) rather than assumed.

---

## 2. Compiled & Bit-Exact Verified Kernels (`model/full_4090_benchmarks.py`)

| Vertical | Kernel | Compiled Cost `[SIMULATED]` | Max Rel. Err `[SIMULATED]` | Peak Eval Rate @ 1,024 Lanes, 2 GHz `[PROJECTED]` | Caveats |
|---|---|---|---:|---:|---|
| **Graphics (Shader-only)** | Ray-Sphere Hit | 96 gates, 36 bundles | `2.55e-06` | `21.3 G evals/s` | Math kernel only — **no BVH traversal, triangle RT cores, ROPs, or texture units** |
| **Graphics (Shader-only)** | PBR GGX + Schlick Fresnel | 66 gates, 30 bundles | `1.39e-06` | `31.0 G evals/s` | Shading math only — full rendering requires fixed-function raster/texture/display stack |
| **Scientific / PDE** | Gaussian / Heat Kernel | 45 gates, 25 bundles | `2.65e-07` | `45.5 G evals/s` | Unplaced; 2 GHz clock unverified |
| **Complex Wave / Optics** | Helmholtz Green `exp(ikr)/r` | **13 gates**, 13 bundles | `9.97e-07` | `157.5 G evals/s` | Native complex `e11m23` strength (GPUs lack native complex trig) |
| **Quantum Trotter** | `EML-5S` Complex Phase Step | 43 gates, 21 bundles | `5.18e-07` | `47.6 G stages/s` | Accuracy advantage (`8.84×` vs Suzuki-4) is from upstream `eml-integrators` |
| **Symplectic MD / MLIP** | `EML-RKN-4S` Radial Cutoff | 64 gates, 43 bundles | `2.04e-07` | `32.0 G stages/s` | Memory-bound on large particle systems; see `throughput_model.py` |
| **Stiff HMC** | `EML-5S` Accept `exp(-ΔH)` | 36 gates, 17 bundles | `5.23e-07` | `56.9 G evals/s` | Kernel-only compute bound |

> **SDXL / Diffusion Note:** Previously reported SDXL INT4 throughput (`~2.12 img/s`) was removed from head-to-head claims because it compared a projected INT4 compute ceiling against a measured FP16 RTX 4090 result without measuring INT4 image quality (FID/CLIP).

---

## 3. Where EML Actually Does 60–100% of the Compute (Path #2)

Instead of competing on GEMM-heavy models where MAC tiles do 93% of the work, a **multiplierless real-only `bf16` EML SIMD array** (`rtl/eml_bf16_simd.v`, 0 DSPs, 4-cycle latency) targets workloads where `exp`/`ln` dominates and GPUs bottleneck on SFUs:
- **3D Gaussian Splatting (3DGS):** `exp(-0.5 * d²)` = **1 multiplierless `bf16` EML gate** (`0.68 ULP` certified `[MEASURED]`).
- **EML-Native Neural Networks:** Trained directly with differentiable `eml(a, b)` / log-exp / radial-basis layers (`model/eml_native_experiment.py`) so EML executes 100% of layer arithmetic.
- **Audio / Speech / Probabilistic Models:** Log-mel filterbanks, spectral masking, HMM/CTC `logsumexp`, and softmax attention at long context.

## Reproduce
```sh
python3 model/throughput_model.py
python3 model/full_4090_benchmarks.py
python3 model/eml_native_experiment.py
```
