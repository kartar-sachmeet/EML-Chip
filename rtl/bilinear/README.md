# Verified Depth-1 Bilinear RTL Tiles (`eml-fast-bilinear` v1.1.0)

Imported verbatim from `ExperimentEML/EML-based Products/eml-fast-bilinear/rtl/`:

| Module | Operation | Source Mults (naive -> fast) | Divisor | Hybrid SM Use Case |
|---|---|---:|---:|---|
| `winograd_f23_4mult.v` | 1D Winograd F(2,3) convolution | 6 -> 4 | 2 (`>>> 1`) | SDXL / edge vision 3-tap conv tiles |
| `quat_8mult.v` | Hamilton quaternion product | 16 -> 8 | 2 (`>>> 1`) | 3D graphics / robotics attitude updates |
| `cmat2_21mult.v` | Complex 2×2 matrix multiply | 32 -> 21 | 1 | Quantum 1-qubit gates / RF MIMO alongside complex EML lanes |
| `cl30_21mult.v` | 3D Clifford Cl(3,0) geometric product | 64 -> 21 | 2 (`>>> 1`) | Graphics / geometric algebra (proven `256 -> 96` DSP48E1 in Yosys `xc7`) |

## Live Yosys Xilinx 7-Series Post-Synthesis Results (`make synthesize-bilinear`)

Never adopt a low-rank bilinear kernel on source-level multiplication count alone:
pre-additions or Verilog context-determined widths can widen multiplier operands across
FPGA DSP48E1 slice boundaries (25×18) and regress both DSPs and LUTs.

In fact, gating these 4 tiles through `make synthesize-bilinear` immediately caught
Verilog context-width inflation in the original `quat_8mult.v` (`16 -> 17` DSP48E1
regression) and `cmat2_21mult.v` (`32 -> 34` DSP48E1 regression) where direct
assignment to `[2*W+4:0]` widened 16-bit pre-sums into 37×37 multiplies. Tightening
pre-adder wires to exact overflow-free widths (`W`, `W+2`, `W+3`) turned both into
verified post-synthesis DSP wins:

| Kernel | Yosys `xc7` DSP48E1 (ref -> fast) | LUTs (ref -> fast) | Total cells (ref -> fast) | Verdict |
|---|---:|---:|---:|---|
| `winograd_f23_4mult` (32b) | `24 -> 18` (-25.0%) | `536 -> 728` | `1,146 -> 1,440` | **DSP WIN** (low LUT overhead) |
| `quat_8mult` (`W=16`, tightened) | `16 -> 8` (-50.0%) | `199 -> 1,469` | `527 -> 1,943` | **DSP WIN** (was `16 -> 17` before width fix) |
| `cmat2_21mult` (`W=16`, tightened) | `32 -> 24` (-25.0%) | `272 -> 2,801` | `928 -> 3,673` | **DSP WIN** (was `32 -> 34` before width fix) |
| `cl30_21mult` (32b) | `256 -> 96` (-62.5%) | `8,033 -> 11,964` | `10,723 -> 14,567` | **Big DSP WIN** |
| `sym3_matmul_18mult` (32b, upstream) | `96 -> 108` (+12.5%) | `2,271 -> 10,228` | `4,337 -> 13,111` | **Regression — excluded** |

Always gate new bilinear tiles through `make simulate-bilinear` and `make synthesize-bilinear`.
