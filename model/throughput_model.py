"""Apples-to-apples roofline model comparing EML-Hybrid, EML-Native, and NVIDIA RTX 4090.

Addresses audit findings:
  - Uses ONE shared roofline formula for both our target ASIC and the RTX 4090.
  - Accounts for both weight traffic AND KV-cache traffic during LLM decode.
  - Applies identical sustained memory-bandwidth efficiency (default 45% realistic + 100% ceiling)
    to both chips instead of comparing 100% ceiling on our chip to 40-50% measured on the 4090.
  - Includes the RTX 4090 running both INT4 and 2-bit/ternary (BitNet-style) weights.
  - Separates GEMM-bound workloads (where MAC tiles/Tensor Cores dominate) from SFU/transcendental
    workloads (3D Gaussian Splatting, softmax/long-context, wave PDEs, EML-native layers) where
    EML hardware actually executes the majority of operations.
  - Labels every figure as [MEASURED], [SIMULATED], [SYNTHESIZED], or [PROJECTED].

    python3 model/throughput_model.py
"""

from dataclasses import dataclass

LANE_CLOCK_HZ = 100e6   # [PROJECTED] FPGA lane clock (unplaced; Vivado Fmax pending)
ASIC_CLOCK_HZ = 1000e6  # [PROJECTED] 1 GHz conservative ASIC reference
HYBRID_4090_LANES = 1024
HYBRID_4090_CLOCK_HZ = 2.0e9  # [PROJECTED] unverified target clock on N5/N6

# Default sustained DRAM bandwidth efficiency applied equally to every chip on decode.
DEFAULT_BW_EFF = 0.45


@dataclass(frozen=True)
class ChipSpec:
    name: str
    provenance: str
    mem_bw_gb_s: float
    vram_gb: float
    tdp_w: float
    dense_fp16_tflops: float
    dense_int4_tops: float
    sfu_gops_s: float        # Transcendental/SFU throughput (exp/ln/rsqrt or EML gates/s)
    die_mm2_note: str


# Published NVIDIA Ada Lovelace RTX 4090 dense specs (no sparsity):
#   FP16 Tensor dense: 330.3 TFLOPS | INT8 Tensor dense: 660.6 TOPS | INT4 dense (equiv): ~1,321 TOPS
#   128 SMs * 16 SFU ops/clk * 2.52 GHz = 5,161 G SFU ops/s (~5.16 T exp/rsqrt/s peak)
RTX_4090 = ChipSpec(
    name="NVIDIA RTX 4090 (reference)",
    provenance="[MEASURED/PUBLISHED]",
    mem_bw_gb_s=1008.0,
    vram_gb=24.0,
    tdp_w=450.0,
    dense_fp16_tflops=330.3,
    dense_int4_tops=1321.2,
    sfu_gops_s=128 * 16 * 2.52,  # 5,161 G SFU ops/s (FP32 special functions)
    die_mm2_note="608 mm² TSMC 4N [PUBLISHED]",
)

HYBRID_GDDR6 = ChipSpec(
    name="EML-Hybrid Target (GDDR6 256b)",
    provenance="[PROJECTED]",
    mem_bw_gb_s=512.0,
    vram_gb=16.0,
    tdp_w=100.0,
    dense_fp16_tflops=0.0,       # No FP16 Tensor Cores
    dense_int4_tops=524.3,       # [PROJECTED] 64 SMs * 2048 MACs/cyc * 2 * 2 GHz (unverified 32x scale-up)
    sfu_gops_s=1024 * 2.0,       # [PROJECTED] 1,024 complex e11m23 EML lanes @ 2 GHz = 2,048 G EML gates/s
    die_mm2_note="speculative N5/N6 target (not laid out)",
)

HYBRID_GDDR7 = ChipSpec(
    name="EML-Hybrid Target (GDDR7 256b)",
    provenance="[PROJECTED]",
    mem_bw_gb_s=896.0,
    vram_gb=24.0,
    tdp_w=120.0,
    dense_fp16_tflops=0.0,
    dense_int4_tops=524.3,
    sfu_gops_s=1024 * 2.0,
    die_mm2_note="speculative N5/N6 target (not laid out)",
)

# Multiplierless real-only bf16 EML SIMD accelerator concept (Path #2):
# GF180 eml_unit is ~0.09 mm² (stdcells); even conservatively assuming 40-80x shrink to N5/N7 (not 160x),
# 16,384 tiny multiplierless real bf16 EML lanes @ 1.5 GHz deliver ~24.6 T real EML gates/s (4.8x 4090 SFU).
REAL_EML_SIMD = ChipSpec(
    name="Multiplierless Real-EML Array (16k bf16 lanes @ 1.5 GHz)",
    provenance="[PROJECTED]",
    mem_bw_gb_s=512.0,
    vram_gb=16.0,
    tdp_w=75.0,
    dense_fp16_tflops=0.0,
    dense_int4_tops=524.3,       # Optional paired ternary/INT4 linear tiles
    sfu_gops_s=16384 * 1.5,      # 24,576 G real bf16 EML gates/s (~4.8x RTX 4090 SFU ceiling!)
    die_mm2_note="concept based on GF180 multiplierless eml_unit.v",
)


@dataclass(frozen=True)
class LanguageModel:
    name: str
    layers: int
    width: int
    feed_forward: int
    context: int
    gqa_ratio: float = 1.0
    swiglu: bool = False
    kv_bytes_per_elem: float = 2.0  # FP16/BF16 KV cache by default

    @property
    def weight_macs_per_token(self) -> int:
        attention_projections = (2.0 + 2.0 * self.gqa_ratio) * self.width * self.width
        ffn_matrices = 3 if self.swiglu else 2
        feed_forward = ffn_matrices * self.width * self.feed_forward
        return int(self.layers * (attention_projections + feed_forward))

    @property
    def attention_macs_per_token(self) -> int:
        return self.layers * 2 * self.context * self.width

    @property
    def kv_cache_bytes_per_token(self) -> float:
        # Reading K and V for `context` tokens across `layers` for 1 sequence:
        # 2 (K,V) * layers * context * (width * gqa_ratio) * kv_bytes_per_elem
        return 2.0 * self.layers * self.context * (self.width * self.gqa_ratio) * self.kv_bytes_per_elem

    def total_decode_bytes(self, bytes_per_weight: float, batch: int = 1) -> float:
        # Weights read once per batch; KV cache read once per sequence in the batch.
        weight_bytes = self.weight_macs_per_token * bytes_per_weight
        kv_bytes = self.kv_cache_bytes_per_token * batch
        return weight_bytes + kv_bytes


MODELS = [
    LanguageModel("TinyStories-1M class", 8, 64, 256, 256),
    LanguageModel("Llama-3.2 1B (ctx 2k)", 16, 2048, 8192, 2048, gqa_ratio=0.25, swiglu=True),
    LanguageModel("BitNet b1.58 2B4T-class (ctx 2k)", 30, 2560, 6912, 2048, gqa_ratio=0.25, swiglu=True),
    LanguageModel("Llama-3 8B (ctx 2k)", 32, 4096, 14336, 2048, gqa_ratio=0.25, swiglu=True),
    LanguageModel("Llama-3 8B (ctx 32k)", 32, 4096, 14336, 32768, gqa_ratio=0.25, swiglu=True),
    LanguageModel("Llama-3 70B (ctx 2k, 2-card)", 80, 8192, 28672, 2048, gqa_ratio=0.125, swiglu=True),
]


def decode_roofline(
    chip: ChipSpec,
    model: LanguageModel,
    bytes_per_weight: float,
    batch: int = 1,
    bw_eff: float = DEFAULT_BW_EFF,
    cards: int = 1,
) -> dict[str, float]:
    """Compute equal-footing decode tok/s (both 100% ceiling and realistic bw_eff)."""
    weight_bytes = model.weight_macs_per_token * bytes_per_weight
    kv_bytes = model.kv_cache_bytes_per_token * batch
    total_bytes = weight_bytes + kv_bytes

    total_bw = chip.mem_bw_gb_s * 1e9 * cards
    mem_ceiling = (total_bw / total_bytes) * batch
    mem_realistic = mem_ceiling * bw_eff

    # Compute bound (using dense INT4/ternary TOPS; 2 ops per MAC)
    total_ops = 2.0 * (model.weight_macs_per_token + model.attention_macs_per_token) * batch
    comp_ceiling = (chip.dense_int4_tops * 1e12 * cards) / total_ops if chip.dense_int4_tops > 0 else 0.0
    comp_realistic = comp_ceiling * 0.50

    tok_s_ceiling = min(mem_ceiling, comp_ceiling) if comp_ceiling > 0 else mem_ceiling
    tok_s_realistic = min(mem_realistic, comp_realistic) if comp_realistic > 0 else mem_realistic
    total_w = chip.tdp_w * cards
    return {
        "weight_gb": weight_bytes / 1e9,
        "kv_gb": kv_bytes / 1e9,
        "total_gb": total_bytes / 1e9,
        "tok_s_ceiling": tok_s_ceiling,
        "tok_s_realistic": tok_s_realistic,
        "tok_per_joule": tok_s_realistic / total_w,
        "fits_vram": (weight_bytes + kv_bytes * 1.2) <= (chip.vram_gb * 1e9 * cards),
    }


@dataclass(frozen=True)
class ScientificWorkload:
    name: str
    gates_per_elem_step: int
    bytes_per_elem_step: int
    elements: int
    accuracy_note: str


SCIENTIFIC_WORKLOADS = [
    ScientificWorkload(
        "Quantum Trotter EML-5S (20q TFIM, 11 layers)",
        gates_per_elem_step=5 * 43,
        bytes_per_elem_step=16,
        elements=1 << 20,
        accuracy_note="8.84x lower spectral err vs Suzuki-4 [PROJECTED from eml-integrators]",
    ),
    ScientificWorkload(
        "Symplectic MD / MLIP EML-5S (4,096 particles)",
        gates_per_elem_step=5 * 64,
        bytes_per_elem_step=48,
        elements=4096,
        accuracy_note="6.69e-6 RMS energy err vs 5.31e-5 Suzuki-4 [PROJECTED]",
    ),
    ScientificWorkload(
        "Stiff 20D HMC EML-5S (20-stage trajectory)",
        gates_per_elem_step=20 * 64 + 36,
        bytes_per_elem_step=320,
        elements=1024,
        accuracy_note="99.5-100% accept, 2.17x lower |dH| vs Verlet [PROJECTED]",
    ),
    ScientificWorkload(
        "3D Gaussian Splatting (4K, 100M splat-pixel evals)",
        gates_per_elem_step=1,   # 1 real bf16 eml(d, 1) = exp(-0.5*d^2) gate!
        bytes_per_elem_step=6,   # 2B exponent + 4B color/alpha accumulation
        elements=100_000_000,
        accuracy_note="1-gate multiplierless bf16 exp (0.68 ULP certified [MEASURED])",
    ),
]


def print_apples_to_apples_llm():
    print("=== 1. Equal-Footing LLM Decode Roofline (Weights + KV Cache, Identical 45% BW Eff.) ===")
    print("Note: All target ASIC numbers are [PROJECTED]. RTX 4090 specs are [PUBLISHED] evaluated")
    print("      under the EXACT SAME formula (including 4090 running INT4 and 2-bit ternary!).\n")

    chips = [RTX_4090, HYBRID_GDDR6, HYBRID_GDDR7]
    configs = [
        ("Llama-3 8B (ctx 2k)", 0.5, "INT4 (0.5 B/wt)", 1),
        ("Llama-3 8B (ctx 2k)", 0.25, "2-bit Ternary (0.25 B/wt)", 1),
        ("Llama-3 8B (ctx 32k)", 0.25, "2-bit Ternary (0.25 B/wt)", 1),
        ("BitNet b1.58 2B4T-class (ctx 2k)", 0.25, "Native 2b Ternary", 1),
        ("Llama-3 70B (ctx 2k, 2-card)", 0.5, "INT4 (0.5 B/wt, 2x 24GB)", 2),
    ]
    by_name = {m.name: m for m in MODELS}
    for model_name, bpw, label, cards in configs:
        m = by_name[model_name]
        print(f"{model_name} | {label} | batch=1 (weights={m.weight_macs_per_token*bpw/1e9:.2f} GB, KV={m.kv_cache_bytes_per_token/1e9:.2f} GB)")
        print(f"  {'Chip':34s} | {'100% ceil':>10} | {'45% real':>10} | {'tok/J':>7} | {'VRAM fit':>8}")
        for chip in chips:
            if cards == 2 and chip.vram_gb * cards < (m.weight_macs_per_token * bpw / 1e9):
                fit_str = f"NO ({chip.vram_gb*cards:.0f}GB)"
            else:
                r = decode_roofline(chip, m, bpw, batch=1, bw_eff=DEFAULT_BW_EFF, cards=cards)
                fit_str = f"YES ({chip.vram_gb*cards:.0f}GB)" if r["fits_vram"] else f"NO ({chip.vram_gb*cards:.0f}GB)"
            r = decode_roofline(chip, m, bpw, batch=1, bw_eff=DEFAULT_BW_EFF, cards=cards)
            print(
                f"  {chip.name:34s} | {r['tok_s_ceiling']:7.1f} t/s | {r['tok_s_realistic']:7.1f} t/s | "
                f"{r['tok_per_joule']:7.2f} | {fit_str:>8}"
            )
        print()


def print_sfu_comparison():
    print("=== 2. Where EML Actually Wins: Transcendental / SFU Throughput [PROJECTED] ===")
    print("On GEMM-heavy LLMs, memory bandwidth and Tensor Cores win (4090 leads raw tok/s on equal terms).")
    print("Where EML wins is SFU/exp/ln density per watt & mm² — ESPECIALLY with multiplierless real bf16 lanes:\n")
    print(f"  {'Chip':50s} | {'Peak SFU/EML':>14} | {'SFU ops/W':>12} | {'Provenance'}")
    for chip in (RTX_4090, HYBRID_GDDR6, REAL_EML_SIMD):
        print(
            f"  {chip.name:50s} | {chip.sfu_gops_s/1e3:9.2f} T/s | "
            f"{chip.sfu_gops_s/chip.tdp_w:8.1f} G/W | {chip.provenance}"
        )


def print_scientific_roofline():
    print("\n=== 3. Scientific & 3DGS Roofline (45% Sustained BW Eff., [PROJECTED]) ===")
    for w in SCIENTIFIC_WORKLOADS:
        total_gates = w.gates_per_elem_step * w.elements
        total_bytes = w.bytes_per_elem_step * w.elements
        ai = total_gates / total_bytes
        print(f"\n{w.name}: {total_gates/1e6:.2f} M gates, {total_bytes/1e6:.2f} MB (AI={ai:.2f} g/B)")
        print(f"  Note: {w.accuracy_note}")
        for chip in (RTX_4090, HYBRID_GDDR6, REAL_EML_SIMD):
            comp_s = (chip.sfu_gops_s * 1e9) / total_gates
            mem_s = (chip.mem_bw_gb_s * 1e9 * DEFAULT_BW_EFF) / total_bytes
            achieved = min(comp_s, mem_s)
            bound = "compute(SFU)" if comp_s <= mem_s else "memory(45%)"
            print(f"    {chip.name:50s} -> {achieved:8.1f} steps/s ({bound})")


def main():
    print_apples_to_apples_llm()
    print_sfu_comparison()
    print_scientific_roofline()


if __name__ == "__main__":
    main()
