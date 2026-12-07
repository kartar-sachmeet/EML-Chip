"""Shared `eml-certify` v1.1.0 bridge for exhaustive bfloat16 & e11m23 certification.

Wraps the vendored 256-bit Arb verifier (`model/third_party/eml_certify/`) so that:
  1. Single-op and multi-step bfloat16 EML programs (`eml_model.py`) can be exhaustively
     certified across every representable finite bf16 encoding in a domain.
  2. Compiled complex `e11m23` EML-SIMT kernels (`eml_compiler.py`) can be exhaustively
     audited on all finite bf16 inputs against 256-bit Arb exact ground truth.
  3. Piecewise bf16/fp32 Chebyshev polynomials and Cody-Waite range-reduced `exp`
     can be synthesized and compared directly against multi-step EML activations on
     exact Arb-256b ULP/abs error vs. gate/cycle/area budgets.
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys
from typing import Any, Callable

_MODEL_DIR = Path(__file__).resolve().parent
_VENDOR_DIR = _MODEL_DIR / "third_party" / "eml_certify"
for _p in (str(_MODEL_DIR), str(_VENDOR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import eml_certify  # type: ignore[import-not-found]
    import fp_certification  # type: ignore[import-not-found]
    HAS_ARB = True
except ImportError as _exc:  # pragma: no cover
    eml_certify = None  # type: ignore[assignment]
    fp_certification = None  # type: ignore[assignment]
    HAS_ARB = False
    _IMPORT_ERROR = _exc

import eml_model as bf16_eml  # noqa: E402


def require_arb() -> None:
    if not HAS_ARB:
        raise RuntimeError(
            "python-flint is required for 256-bit Arb certification. "
            "Run with `.venv/bin/python` or install `python-flint numpy`."
        ) from _IMPORT_ERROR


# ------------------------------------------------------------------ 1. Bit-exact bf16 EML programs

BF16_INV_E = bf16_eml.to_bfloat16(1.0 / math.e)
BF16_ZERO = bf16_eml.POSITIVE_ZERO
BF16_ONE = bf16_eml.ONE
BF16_NEG_INF = bf16_eml.NEGATIVE_INFINITY
BF16_E = bf16_eml.eml(BF16_ONE, BF16_ONE)


def _lp_to_bf16_word(x: Any) -> int:
    """Convert `fp_certification.LowPrecision` (exact Fraction) to hardware bf16 word.

    Matches `eml_model.to_bfloat16`, including subnormal flush-to-zero.
    """
    return bf16_eml.to_bfloat16(float(x.value))


def _bf16_word_to_fraction(word: int) -> Fraction:
    val = bf16_eml.to_float(word)
    if not math.isfinite(val):
        raise ArithmeticError(f"Nonfinite bfloat16 output word 0x{word:04X}")
    return Fraction(val)


def bf16_eml_exp(x: Any) -> Fraction:
    """1-gate GF180 bfloat16 program: exp(x) = eml(x, 1)."""
    w = _lp_to_bf16_word(x)
    return _bf16_word_to_fraction(bf16_eml.eml(w, BF16_ONE))


def bf16_eml_neg_ln(x: Any) -> Fraction:
    """1-gate GF180 bfloat16 program: -ln(x) = eml(-inf, x)."""
    w = _lp_to_bf16_word(x)
    return _bf16_word_to_fraction(bf16_eml.eml(BF16_NEG_INF, w))


def bf16_eml_ln_3step(x: Any) -> Fraction:
    """3-gate GF180 bfloat16 program: ln(x) = eml(1, eml(eml(1, x), 1))."""
    w = _lp_to_bf16_word(x)
    t1 = bf16_eml.eml(BF16_ONE, w)
    t2 = bf16_eml.eml(t1, BF16_ONE)
    out = bf16_eml.eml(BF16_ONE, t2)
    return _bf16_word_to_fraction(out)


def bf16_eml_inv_2step(x: Any) -> Fraction:
    """2-gate GF180 bfloat16 program: 1/x = eml(eml(-inf, x), 1) for x > 0."""
    w = _lp_to_bf16_word(x)
    t1 = bf16_eml.eml(BF16_NEG_INF, w)
    out = bf16_eml.eml(t1, BF16_ONE)
    return _bf16_word_to_fraction(out)


def bf16_eml_sigmoid_5step(x: Any) -> Fraction:
    """5-gate pure-real GF180 bfloat16 program: sigmoid(x) = 1 / (1 + exp(-x)).

    Uses constant `e^-1` (`ln(e^-1) = -1`) so every `ln` operand stays strictly positive:
      1. ex    = eml(x, 1)        = exp(x)
      2. nx    = eml(-inf, ex)    = -x
      3. denom = eml(nx, e^-1)    = exp(-x) + 1
      4. nld   = eml(-inf, denom) = -ln(1 + exp(-x))
      5. sig   = eml(nld, 1)      = 1 / (1 + exp(-x))
    """
    w = _lp_to_bf16_word(x)
    ex = bf16_eml.eml(w, BF16_ONE)
    nx = bf16_eml.eml(BF16_NEG_INF, ex)
    denom = bf16_eml.eml(nx, BF16_INV_E)
    nld = bf16_eml.eml(BF16_NEG_INF, denom)
    sig = bf16_eml.eml(nld, BF16_ONE)
    return _bf16_word_to_fraction(sig)


def bf16_eml_softplus_6step(x: Any) -> Fraction:
    """6-gate pure-real GF180 bfloat16 program: softplus(x) = ln(1 + exp(x)) = ln(eml(x, e^-1))."""
    w = _lp_to_bf16_word(x)
    one_plus_ex = bf16_eml.eml(w, BF16_INV_E)
    t1 = bf16_eml.eml(BF16_ONE, one_plus_ex)
    t2 = bf16_eml.eml(t1, BF16_ONE)
    out = bf16_eml.eml(BF16_ONE, t2)
    return _bf16_word_to_fraction(out)


# ------------------------------------------------------------------ 2. Compiled e11m23 wrapper

def make_compiled_e11m23_bf16_callable(program: Any, input_leaf: int = 1) -> Callable[[Any], Fraction]:
    """Wrap a compiled 1-input `eml_compiler.Program` for exhaustive bf16 certification.

    Evaluates the bit-exact `complex_eml_model` (`e11m23`) pipeline on each bf16 input `x`
    and returns its real part as an exact `Fraction` (which `certify_exhaustive_lowprec`
    rounds to `bf16` via `fmt.quantize` when checking `bf16` output precision).

    When `program.latency == 1` and `program.batch == 1` (single-context sequential check),
    uses a pre-flattened instruction list and template register file that executes the exact
    same `complex_eml_model.eml` operations as `compiler.run` without per-input dict overhead.
    """
    import complex_eml_model as cmodel
    import eml_compiler as compiler

    if program.latency == 1 and program.batch == 1:
        base_slots: list[Any] = [None] * program.slot_count
        base_slots[compiler.ONE_SLOT] = compiler.ONE_WORDS
        for slot, words in program.constant_slots.items():
            base_slots[slot] = words
        in_slot = program.input_slots[input_leaf]
        out_slot = program.output_slots[0]
        ops = [
            (ins.destination, ins.first_operand, ins.second_operand)
            for bundle in program.bundles
            for ins in bundle
        ]
        eml_fn = cmodel.eml
        to_words = cmodel.complex_to_words
        from_words = cmodel.words_to_complex

        # Sanity-verify once against `compiler.run` so both paths stay bit-identical.
        probe_slots = list(base_slots)
        probe_slots[in_slot] = to_words(1.0)
        for dst, a, b in ops:
            probe_slots[dst] = eml_fn(probe_slots[a], probe_slots[b])
        assert probe_slots[out_slot] == compiler.run(program, [{input_leaf: 1.0}])[0][0]

        def _eval_fast(x: Any) -> Fraction:
            xv = float(x.value)
            slots = list(base_slots)
            slots[in_slot] = to_words(xv)
            for dst, a, b in ops:
                slots[dst] = eml_fn(slots[a], slots[b])
            val = from_words(slots[out_slot])
            if not (math.isfinite(val.real) and math.isfinite(val.imag)):
                raise ArithmeticError(f"Nonfinite e11m23 output {val} at x={xv}")
            return Fraction(val.real)

        return _eval_fast

    def _eval(x: Any) -> Fraction:
        xv = float(x.value)
        out_words = compiler.run(program, [{input_leaf: xv}])[0][0]
        val = cmodel.words_to_complex(out_words)
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            raise ArithmeticError(f"Nonfinite e11m23 output {val} at x={xv}")
        return Fraction(val.real)

    return _eval


def certify_compiled_e11m23_on_bf16(
    name: str,
    target_expr: str,
    program: Any,
    domain: tuple[float, float],
    *,
    error_budget: float | None = None,
    ulp_budget: float | None = None,
) -> dict[str, Any]:
    """Exhaustively certify a compiled `e11m23` EML program across all finite bf16 inputs in `domain`."""
    require_arb()
    fn = make_compiled_e11m23_bf16_callable(program)
    return fp_certification.certify_exhaustive_lowprec(
        name,
        target_expr,
        fn,
        domain,
        dtype="bf16",
        error_budget=error_budget,
        ulp_budget=ulp_budget,
    )


# ------------------------------------------------------------------ 3. Piecewise bf16 / fp32 synthesis

def synthesize_piecewise_bf16_poly(
    name: str,
    target_expr: str,
    domain: tuple[float, float],
    num_segments: int = 4,
    degree: int = 3,
    *,
    fma: bool = True,
    error_budget: float | None = None,
    ulp_budget: float | None = None,
) -> dict[str, Any]:
    """Fit piecewise Chebyshev polynomials, quantize to bf16, and exhaustively certify in 256-bit Arb.

    Because `fp_certification.synthesize_piecewise_poly` emits C99/Triton for fp32/fp64,
    this helper reuses its exact Chebyshev fitting (`_fit`) and bf16 IEEE quantizer
    (`FLOAT_FORMATS["bf16"]`), then certifies every finite bf16 encoding in `domain` with
    `certify_exhaustive_lowprec(..., dtype="bf16")`.
    """
    require_arb()
    fmt = fp_certification.FLOAT_FORMATS["bf16"]
    a, b = fp_certification._domain(domain)
    bounds = [a] + [float(fmt.quantize(a + (b - a) * i / num_segments)) for i in range(1, num_segments)] + [b]

    segments: list[dict[str, Any]] = []
    for lo, hi in zip(bounds, bounds[1:]):
        raw_coeffs = fp_certification._fit(target_expr, (lo, hi), degree)
        q_coeffs = [fmt.quantize(c) for c in raw_coeffs]
        segments.append({"domain": (lo, hi), "coeffs": q_coeffs, "coeffs_float": [float(c) for c in q_coeffs]})

    def _eval_piecewise(x: Any) -> Fraction:
        xv = x.value
        seg = segments[-1]
        for s in segments[:-1]:
            if xv < Fraction(s["domain"][1]):
                seg = s
                break
        # Horner evaluation in bf16 (exact rational simulation with ties-to-even).
        coeffs = seg["coeffs"]
        acc = coeffs[-1]
        for c in reversed(coeffs[:-1]):
            prod = xv * acc
            acc = fmt.quantize((prod if fma else fmt.quantize(prod)) + c)
        return acc

    cert = fp_certification.certify_exhaustive_lowprec(
        name,
        target_expr,
        _eval_piecewise,
        domain,
        dtype="bf16",
        fma=fma,
        error_budget=error_budget,
        ulp_budget=ulp_budget,
    )
    # Estimate hardware cost: 1 comparator tree (ceil(log2(S)) steps) + `degree` FMAs.
    return {
        "name": name,
        "dtype": "bf16",
        "domain": (a, b),
        "num_segments": num_segments,
        "degree": degree,
        "fma_ops": degree,
        "segment_select_cmps": max(0, num_segments - 1),
        "coeff_bytes": num_segments * (degree + 1) * 2,
        "segments": [{"domain": s["domain"], "coeffs_float": s["coeffs_float"]} for s in segments],
        "certificate": cert,
    }


def synthesize_piecewise_fp32_poly(
    name: str,
    target_expr: str,
    domain: tuple[float, float],
    num_segments: int = 4,
    degree: int = 4,
    **options: Any,
) -> dict[str, Any]:
    """Thin wrapper around vendored `fp_certification.synthesize_piecewise_poly` (fp32)."""
    require_arb()
    return fp_certification.synthesize_piecewise_poly(
        name, target_expr, domain, num_segments=num_segments, degree=degree, dtype="fp32", **options
    )


def synthesize_range_reduced_exp_fp32(
    name: str = "eml_fast_exp_f32",
    domain: tuple[float, float] = (-20.0, 20.0),
    degree: int = 5,
) -> dict[str, Any]:
    """Thin wrapper around vendored `fp_certification.synthesize_range_reduced_exp` (fp32)."""
    require_arb()
    return fp_certification.synthesize_range_reduced_exp(name=name, domain=domain, degree=degree, dtype="fp32")
