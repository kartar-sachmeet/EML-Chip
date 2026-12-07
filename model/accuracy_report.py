"""Measure how far the chip's eml is from the correctly rounded bfloat16 answer,
and run exhaustive 256-bit Arb certification (`eml-certify` v1.1.0) across all
representable bfloat16 inputs for single-op and multi-step EML programs.
"""

import argparse
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import certify_support as cs
import eml_model as model

WORD_COUNT = 1 << 16
RANDOM_PAIRS = 200_000
SEED = 7


def ordinal(word):
    """Position of a finite word on the number line, so neighbouring bfloat16 values differ by 1."""
    magnitude = word & 0x7FFF
    return -magnitude if word >> 15 else magnitude


def is_finite(word):
    return (word >> model.MANTISSA_BITS) & model.EXPONENT_ALL_ONES != model.EXPONENT_ALL_ONES


def reference(x_word, y_word):
    x, y = model.to_float(x_word), model.to_float(y_word)
    try:
        exp_x = math.exp(x) if x != -math.inf else 0.0
    except OverflowError:
        exp_x = math.inf
    if math.isnan(y) or y < 0:
        return model.CANONICAL_NAN
    ln_y = -math.inf if y == 0 else math.log(y)
    return model.to_bfloat16(exp_x - ln_y)


def larger_term(x_word, y_word):
    """max(exp(x), |ln(y)|): when the two nearly cancel, error is only small relative to this."""
    x, y = model.to_float(x_word), model.to_float(y_word)
    exp_x = math.exp(x) if x != -math.inf else 0.0
    return max(exp_x, abs(math.log(y)) if y > 0 else 0.0)


def summarise(name, pairs):
    errors = []
    worst_relative_to_larger_term = 0.0
    for x_word, y_word in pairs:
        expected, chip = reference(x_word, y_word), model.eml(x_word, y_word)
        if is_finite(expected) and is_finite(chip):
            errors.append(abs(ordinal(expected) - ordinal(chip)))
            if errors[-1] > 1:
                difference = abs(model.to_float(chip) - model.to_float(expected))
                worst_relative_to_larger_term = max(worst_relative_to_larger_term, difference / larger_term(x_word, y_word))
    exact = sum(error == 0 for error in errors) / len(errors)
    within_one = sum(error <= 1 for error in errors) / len(errors)
    print(f"{name:24s} {len(errors):7d} finite  exact {exact:7.2%}  within 1 ulp {within_one:7.2%}  "
          f"max {max(errors)} ulp  errors past 1 ulp are within {worst_relative_to_larger_term:.2e} of the larger term")


def run_exhaustive_bf16_arb_audit():
    """Certify single-op and multi-step GF180 bfloat16 EML programs against 256-bit Arb."""
    cs.require_arb()
    specs = [
        # (name, gates, target_expr, callable, domain, error_budget, ulp_budget, notes)
        ("bf16_exp_1gate", 1, "exp(x)", cs.bf16_eml_exp, (-8.0, 8.0), None, 1.0,
         "Single-gate eml(x, 1); all normal + subnormal bf16 inputs"),
        ("bf16_neg_ln_1gate", 1, "-ln(x)", cs.bf16_eml_neg_ln, (0.0625, 64.0), 0.02, 1.0,
         "Single-gate eml(-inf, x)"),
        ("bf16_inv_2gate", 2, "1/x", cs.bf16_eml_inv_2step, (0.0625, 64.0), 0.20, 3.0,
         "2-gate reciprocal eml(eml(-inf, x), 1)"),
        ("bf16_ln_3gate_full", 3, "ln(x)", cs.bf16_eml_ln_3step, (0.25, 8.0), 0.02, None,
         "3-gate ln(x); pins x=1.0 cancellation residual (ULP unbounded at ln(1)=0)"),
        ("bf16_ln_3gate_gt1", 3, "ln(x)", cs.bf16_eml_ln_3step, (1.125, 8.0), 0.02, 12.0,
         "3-gate ln(x) away from x=1 cancellation pole (measured max 11.22 ULP)"),
        ("bf16_sigmoid_5gate", 5, "sigmoid(x)", cs.bf16_eml_sigmoid_5step, (-6.0, 6.0), 0.01, 5.0,
         "5-gate pure-real sigmoid using e^-1 shift"),
        ("bf16_softplus_6gate", 6, "softplus(x)", cs.bf16_eml_softplus_6step, (-4.0, 6.0), 0.025, None,
         "6-gate pure-real softplus = ln(eml(x, e^-1))"),
    ]

    print("\n=== Exhaustive 256-Bit Arb Certification (GF180 bfloat16 EML Programs) ===")
    print(f"{'program':22s} {'gates':>5} {'inputs':>6} {'max_abs_err':>11} {'max_ulp':>10} {'worst_x':>12} {'grade'}")
    results = []
    all_passed = True
    for name, gates, target_expr, fn, domain, err_bgt, ulp_bgt, notes in specs:
        cert = cs.fp_certification.certify_exhaustive_lowprec(
            name, target_expr, fn, domain, dtype="bf16",
            error_budget=err_bgt, ulp_budget=ulp_bgt,
        )
        cert["gates"] = gates
        cert["notes"] = notes
        results.append(cert)
        ulp_str = f"{cert['max_ulp_err']:.2f}" if cert["max_ulp_err"] < 1e6 else f"{cert['max_ulp_err']:.2e}"
        print(
            f"{name:22s} {gates:5d} {cert['num_inputs_tested']:6d} "
            f"{cert['max_abs_err']:11.4e} {ulp_str:>10s} {cert['worst_x']:12.6g} {cert['epistemic_grade']}"
        )
        if cert["epistemic_grade"] != "EXHAUSTIVE_BF16_ARB_256B":
            all_passed = False

    # Highlight exact cancellation diagnostic at x = 1.0 for 3-step ln(x).
    ln_at_1 = float(cs.bf16_eml_ln_3step(cs.fp_certification.LowPrecision(1, cs.fp_certification.FLOAT_FORMATS["bf16"])))
    ln_at_2 = float(cs.bf16_eml_ln_3step(cs.fp_certification.LowPrecision(2, cs.fp_certification.FLOAT_FORMATS["bf16"])))
    print(f"Cancellation probe: 3-step bf16 ln(1.0) = {ln_at_1:+.6g} (exact 0.0), ln(2.0) = {ln_at_2:.6g} (exact {math.log(2):.6g})")
    if not all_passed:
        raise AssertionError("One or more GF180 bf16 EML programs failed EXHAUSTIVE_BF16_ARB_256B certification")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="GF180 bfloat16 EML accuracy and 256-bit Arb certification report")
    parser.add_argument("--require-arb", action="store_true", help="Fail if python-flint is not available")
    parser.add_argument("--skip-arb", action="store_true", help="Skip 256-bit Arb exhaustive audit")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path for Arb certificates")
    args = parser.parse_args(argv)

    finite_words = [word for word in range(WORD_COUNT) if is_finite(word)]
    summarise("exp(x) = eml(x, 1)", ((word, model.ONE) for word in finite_words))
    positive_words = [word for word in finite_words if not word >> 15]
    summarise("-ln(y) = eml(-inf, y)", ((model.NEGATIVE_INFINITY, word) for word in positive_words))
    generator = random.Random(SEED)
    # Random pairs from the range where both terms matter: |x| < 8 and y in (2^-8, 2^8).
    def near_unity():
        return model.to_bfloat16(generator.uniform(-8, 8)), model.to_bfloat16(2 ** generator.uniform(-8, 8))
    summarise("eml(x, y), mixed terms", (near_unity() for _ in range(RANDOM_PAIRS)))

    if not args.skip_arb:
        if cs.HAS_ARB or args.require_arb:
            certs = run_exhaustive_bf16_arb_audit()
            if args.json is not None:
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps({"tool": "eml-certify", "version": "1.1.0", "certificates": certs}, indent=2) + "\n")
                print(f"Wrote {args.json}")
        else:
            print("\nNote: skipping 256-bit Arb exhaustive audit (python-flint not installed in this interpreter; run via .venv/bin/python).")


if __name__ == "__main__":
    main()
