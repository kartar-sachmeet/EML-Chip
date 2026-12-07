"""Architecture, GF180MCU slot-fit budget, and end-to-end simulation of a Hybrid Hardwired-Ternary + EML ASIC.

Combines the two silicon-proven blocks in this workspace:
  1. Hardwired ternary-weight linear layers (`hardwired-classifier/`):
     - Measured GF180MCU cell area: 202,182.31 um^2 for 13,184 ternary weights (~15.34 um^2/weight)
     - Signed off at 15 MHz, zero multipliers, zero weight RAM
  2. In-place bfloat16 EML nonlinear co-processor (`eml-chip/`):
     - Measured GF180MCU cell area: 131,727.37 um^2 (5,359 cells) per EML compute-memory lane
     - Signed off at 20 MHz across all 9 GF180 corners

Instead of paying 11-17 EML gates per linear MAC, the hardwired ternary fabric executes dense
linear projections directly while the EML co-processor executes transcendental nonlinearities
(`exp`, `softmax`, `sigmoid`, `rsqrt`, log-domain scaling) on the resulting logits/activations.
"""

from dataclasses import dataclass
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import certify_support as cs
import eml_model as bf16_eml

# Measured GF180MCU 7-track 5V synthesis numbers from this workspace
TERNARY_REF_CELL_AREA_UM2 = 202_182.3104
TERNARY_REF_WEIGHTS = 13_184
UM2_PER_TERNARY_WEIGHT = TERNARY_REF_CELL_AREA_UM2 / TERNARY_REF_WEIGHTS  # ~15.34 um^2/weight
EML_UNIT_CELL_AREA_UM2 = 131_727.3664  # tt_um_kartar_eml_memory (16-word bf16 EML unit)
PAD_RING_DEPTH_MM = 0.45
PLACEMENT_UTILIZATION = 0.50
CLOCK_HZ = 15e6  # conservative 15 MHz shared clock (both blocks signed off >= 15 MHz)

# wafer.space GF180MCU Run 3 usable die sizes (mm), from hardwired-classifier/synth/report_slot_fit.py
WAFER_SPACE_SLOTS_MM = {
    "quarter (0p5x0p5)": (1.94, 2.53),
    "half    (0p5x1)":   (1.94, 5.12),
    "full    (1x1)":     (3.93, 5.12),
}


@dataclass(frozen=True)
class HybridChipConfig:
    name: str
    slot_name: str
    eml_lanes: int
    routing_overhead_frac: float = 0.10


def core_area_mm2(width_mm: float, height_mm: float) -> float:
    return (width_mm - 2.0 * PAD_RING_DEPTH_MM) * (height_mm - 2.0 * PAD_RING_DEPTH_MM)


def plan_hybrid_slot(cfg: HybridChipConfig) -> dict:
    w_mm, h_mm = WAFER_SPACE_SLOTS_MM[cfg.slot_name]
    avail_core_mm2 = core_area_mm2(w_mm, h_mm)
    max_cell_um2 = avail_core_mm2 * PLACEMENT_UTILIZATION * 1e6

    eml_area_um2 = cfg.eml_lanes * EML_UNIT_CELL_AREA_UM2
    glue_area_um2 = max_cell_um2 * cfg.routing_overhead_frac
    remaining_for_ternary_um2 = max(0.0, max_cell_um2 - eml_area_um2 - glue_area_um2)
    max_ternary_weights = int(remaining_for_ternary_um2 / UM2_PER_TERNARY_WEIGHT)

    # Streaming ternary layer processes 1 input feature per clock across all parallel neurons.
    # For a 2-layer MLP (in=196, hidden=H, out=10): weights = 196*H + 10*H = 206*H.
    est_hidden_neurons = max_ternary_weights // 206
    # Effective ops/sec: 196 cycles per inference -> all `max_ternary_weights` MACs completed!
    inferences_per_sec = CLOCK_HZ / 200.0  # 196 streaming cycles + 4 pipeline cycles
    eff_macs_per_sec = max_ternary_weights * inferences_per_sec

    return {
        "name": cfg.name,
        "slot": cfg.slot_name,
        "core_mm2": avail_core_mm2,
        "eml_lanes": cfg.eml_lanes,
        "eml_area_mm2": eml_area_um2 / 1e6,
        "max_ternary_weights": max_ternary_weights,
        "est_mnist_hidden": est_hidden_neurons,
        "inferences_per_s": inferences_per_sec,
        "eff_mmacs_per_s": eff_macs_per_sec / 1e6,
    }


def bf16_exp(val: float) -> float:
    """Single-gate bfloat16 `exp(x) = eml(x, 1)` on the bit-exact GF180 `eml_model.py`."""
    return bf16_eml.to_float(bf16_eml.eml(bf16_eml.to_bfloat16(val), bf16_eml.ONE))


def run_hybrid_inference_check(n_samples: int = 50, seed: int = 7):
    """End-to-end check: ternary linear logits -> bfloat16 EML softmax probabilities."""
    rng = random.Random(seed)
    n_in, n_classes = 64, 10
    weights = [[rng.choice((-1, 0, 1)) for _ in range(n_in)] for _ in range(n_classes)]
    biases = [rng.randint(-3, 3) for _ in range(n_classes)]
    logit_scale = 0.25  # keeps logits in comfortable bfloat16 exp range

    max_prob_err = 0.0
    top1_matches = 0
    for _ in range(n_samples):
        bits = [rng.randint(0, 1) for _ in range(n_in)]
        # 1. Hardwired ternary linear layer (exact integer population count)
        int_scores = [sum(w * b for w, b in zip(row, bits)) + bias for row, bias in zip(weights, biases)]
        max_s = max(int_scores)
        shifted = [(s - max_s) * logit_scale for s in int_scores]

        # 2. GF180 bfloat16 EML unit computes exp(s_i - max_s) in 1 EML gate per class!
        bf16_exps = [bf16_exp(v) for v in shifted]
        bf16_sum = sum(bf16_exps)
        bf16_probs = [e / bf16_sum for e in bf16_exps]

        # Float64 reference
        ref_exps = [math.exp(v) for v in shifted]
        ref_sum = sum(ref_exps)
        ref_probs = [e / ref_sum for e in ref_exps]

        if max(range(n_classes), key=lambda i: bf16_probs[i]) == max(range(n_classes), key=lambda i: ref_probs[i]):
            top1_matches += 1
        for g, r in zip(bf16_probs, ref_probs):
            max_prob_err = max(max_prob_err, abs(g - r))

    assert top1_matches == n_samples, f"top-1 mismatch: {top1_matches}/{n_samples}"
    assert max_prob_err < 0.01, f"bf16 EML softmax error too high: {max_prob_err}"
    return top1_matches, n_samples, max_prob_err


def compare_eml_vs_piecewise_bf16():
    """Compare GF180 multi-step bf16 EML activations against `eml-certify` piecewise bf16
    polynomials and Cody-Waite range-reduced fp32 `exp` on exact 256-bit Arb error vs budget.
    """
    if not cs.HAS_ARB:
        print("\nSkipping EML vs piecewise polynomial comparison (python-flint not installed).")
        return []

    cases = [
        # (label, target_expr, domain, eml_gates, eml_fn, segs, deg)
        ("exp(x) [-4, 4]",       "exp(x)",      (-4.0, 4.0),   1, cs.bf16_eml_exp,            4, 3),
        ("sigmoid(x) [-6, 6]",   "sigmoid(x)",  (-6.0, 6.0),   5, cs.bf16_eml_sigmoid_5step,  4, 3),
        ("ln(x) [0.25, 8]",      "ln(x)",       (0.25, 8.0),   3, cs.bf16_eml_ln_3step,       4, 3),
        ("softplus(x) [-4, 6]",  "softplus(x)", (-4.0, 6.0),   6, cs.bf16_eml_softplus_6step, 4, 3),
    ]

    print("\n=== GF180 bf16 Multi-Step EML vs. Piecewise bf16 Polynomials (256-bit Arb Exhaustive) ===")
    print(f"{'activation':22s} | {'EML g':>5} {'EML abs':>9} {'EML ulp':>8} | "
          f"{'PW ops':>7} {'PW B':>4} {'PW abs':>9} {'PW ulp':>8}")
    rows = []
    for label, target_expr, dom, gates, eml_fn, segs, deg in cases:
        eml_cert = cs.fp_certification.certify_exhaustive_lowprec(
            f"eml_{label}", target_expr, eml_fn, dom, dtype="bf16"
        )
        pw = cs.synthesize_piecewise_bf16_poly(
            f"pw_{label}", target_expr, dom, num_segments=segs, degree=deg, fma=True
        )
        pw_cert = pw["certificate"]
        eml_ulp = f"{eml_cert['max_ulp_err']:.2f}" if eml_cert["max_ulp_err"] < 1e4 else f"{eml_cert['max_ulp_err']:.1e}"
        pw_ulp = f"{pw_cert['max_ulp_err']:.2f}" if pw_cert["max_ulp_err"] < 1e4 else f"{pw_cert['max_ulp_err']:.1e}"
        pw_ops = f"{pw['segment_select_cmps']}c+{pw['fma_ops']}f"
        print(
            f"{label:22s} | {gates:5d} {eml_cert['max_abs_err']:9.2e} {eml_ulp:>8s} | "
            f"{pw_ops:>7s} {pw['coeff_bytes']:4d} {pw_cert['max_abs_err']:9.2e} {pw_ulp:>8s}"
        )
        rows.append((label, eml_cert, pw))

    # Also certify Cody-Waite range-reduced fp32 exp as a high-precision baseline reference.
    rr_exp = cs.synthesize_range_reduced_exp_fp32("hybrid_fast_exp_f32", domain=(-12.0, 12.0), degree=5)
    assert rr_exp["epistemic_grade"] == "CERTIFIED_ARB_256B"
    print(
        f"Cody-Waite range-reduced fp32 exp [-12, 12] (deg 5): "
        f"max_rel_err <= {rr_exp['max_relative_err_bound']:.3e} [{rr_exp['epistemic_grade']}]"
    )
    print(
        "Silicon note (eml-fast-bilinear Yosys 0.69): adding multiplier-based polynomial/bilinear tiles "
        "must be gated on post-synthesis DSP/cell area, not source mult counts (e.g. sym3_matmul_18mult "
        "regressed 96->108 DSP48E1 due to operand bit-width growth, whereas cl30_21mult saved 256->96)."
    )
    return rows


def main():
    configs = [
        HybridChipConfig("Edge Classifier + Softmax", "quarter (0p5x0p5)", eml_lanes=1),
        HybridChipConfig("Mid Hybrid Ternary + 2xEML", "half    (0p5x1)",   eml_lanes=2),
        HybridChipConfig("Max GF180 Hybrid + 4xEML", "full    (1x1)",     eml_lanes=4),
    ]

    print("=== Hybrid Hardwired-Ternary + EML GF180MCU ASIC Sizing (50% util, 15 MHz) ===")
    print(f"{'config':27s} {'slot':18s} {'core':>6} {'EML':>4} {'weights':>9} {'H(196->10)':>11} {'MMAC/s':>9}")
    for cfg in configs:
        r = plan_hybrid_slot(cfg)
        print(f"{r['name']:27s} {r['slot']:18s} {r['core_mm2']:5.2f} {r['eml_lanes']:4d} "
              f"{r['max_ternary_weights']:9,d} {r['est_mnist_hidden']:11d} {r['eff_mmacs_per_s']:9.1f}")

    # Contrast with pure GF180 EML at 20 MHz (11 gates/MAC -> 1.82 MMAC/s per lane)
    pure_eml_4lane_mmacs = 4 * (20e6 / 11.0) / 1e6
    full_hybrid = plan_hybrid_slot(configs[-1])
    speedup = full_hybrid["eff_mmacs_per_s"] / pure_eml_4lane_mmacs
    print(f"\nFull-slot Hybrid vs 4-lane Pure GF180 EML @ 20 MHz:")
    print(f"  Pure 4-lane GF180 EML:  {pure_eml_4lane_mmacs:7.2f} MMAC/s")
    print(f"  Full-slot Hybrid ASIC:  {full_hybrid['eff_mmacs_per_s']:7.1f} MMAC/s ({speedup:,.0f}x linear MAC throughput)")

    matches, total, max_err = run_hybrid_inference_check()
    print(f"\nEnd-to-end Ternary-Linear -> GF180 bf16 EML Softmax check: "
          f"{matches}/{total} top-1 exact, max prob err = {max_err:.4e}")
    compare_eml_vs_piecewise_bf16()
    print("PASS: Hybrid Ternary + EML ASIC model verified")


if __name__ == "__main__":
    main()
