"""EML-Certify: Production-Grade 256-Bit Arb Continuum Interval Verifier & Synthesizer.

Proves mathematically rigorous worst-case L_inf error bounds, range bounds, and
pole/NaN/branch-cut safety over the ENTIRE real continuum [a, b] using 256-bit
python-flint Arb interval balls + first-order forward-mode DualArb mean-value
(centered) form + adaptive branch-and-bound.

Subcommands:
  eml-certify builtin
  eml-certify check --target "..." --approx "..." --domain A B --budget E
  eml-certify synth --target "..." --domain A B --degree D [--max-bound M]
  eml-certify audit-lean <lean_dir>

Epistemic Grade (TRUST_BOUNDARY.md): CERTIFIED_ARB_256B.
"""
from __future__ import annotations

import argparse
import ast
import heapq
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import flint

from fp_certification import (
    FLOAT_FORMATS, FloatFormat, _out, certify_exhaustive_lowprec,
    certify_float_expr, certify_float_horner, synthesize_piecewise_poly,
    synthesize_range_reduced_exp, verify_c99_kernel,
)

__version__ = "1.1.0"

ArbFn = Callable[[Any], Any]


# ------------------------------------------------------------------ 1. DualArb Forward-Mode AD

class DualArb:
    """First-order forward-mode Automatic Differentiation over 256-bit Arb balls.

    Enables the Mean-Value (Centered) Form enclosure:
        g([lo, hi]) <= |g(mid)| + |g'([lo, hi])| * (hi - lo) / 2
    which eliminates the classic interval dependency problem (e.g. x - x) and
    achieves quadratic convergence in sub-interval width.
    """
    __slots__ = ("v", "d")

    def __init__(self, v: Any, d: Any = None) -> None:
        self.v = v if isinstance(v, flint.arb) else flint.arb(v)
        self.d = flint.arb(0) if d is None else (d if isinstance(d, flint.arb) else flint.arb(d))

    def _lift(self, o: Any) -> "DualArb":
        return o if isinstance(o, DualArb) else DualArb(o, flint.arb(0))

    def __add__(self, o: Any) -> "DualArb":
        o = self._lift(o)
        return DualArb(self.v + o.v, self.d + o.d)

    def __radd__(self, o: Any) -> "DualArb":
        return self._lift(o) + self

    def __sub__(self, o: Any) -> "DualArb":
        o = self._lift(o)
        return DualArb(self.v - o.v, self.d - o.d)

    def __rsub__(self, o: Any) -> "DualArb":
        return self._lift(o) - self

    def __neg__(self) -> "DualArb":
        return DualArb(-self.v, -self.d)

    def __pos__(self) -> "DualArb":
        return self

    def __mul__(self, o: Any) -> "DualArb":
        o = self._lift(o)
        return DualArb(self.v * o.v, self.d * o.v + self.v * o.d)

    def __rmul__(self, o: Any) -> "DualArb":
        return self._lift(o) * self

    def __truediv__(self, o: Any) -> "DualArb":
        o = self._lift(o)
        return DualArb(self.v / o.v, (self.d * o.v - self.v * o.d) / (o.v * o.v))

    def __rtruediv__(self, o: Any) -> "DualArb":
        return self._lift(o) / self

    def __pow__(self, n: Any) -> "DualArb":
        if isinstance(n, int):
            if n == 0:
                return DualArb(flint.arb(1), flint.arb(0))
            if n == 1:
                return self
            return DualArb(self.v ** n, flint.arb(n) * (self.v ** (n - 1)) * self.d)
        o = self._lift(n)
        # x^y = exp(y * log(x))
        return (o * self.log()).exp()

    def exp(self) -> "DualArb":
        e = self.v.exp()
        return DualArb(e, e * self.d)

    def log(self) -> "DualArb":
        return DualArb(self.v.log(), self.d / self.v)

    def sqrt(self) -> "DualArb":
        s = self.v.sqrt()
        return DualArb(s, self.d / (flint.arb(2) * s))

    def sin(self) -> "DualArb":
        return DualArb(self.v.sin(), self.v.cos() * self.d)

    def cos(self) -> "DualArb":
        return DualArb(self.v.cos(), -self.v.sin() * self.d)

    def tan(self) -> "DualArb":
        t = self.v.tan()
        return DualArb(t, (flint.arb(1) + t * t) * self.d)

    def sinh(self) -> "DualArb":
        return DualArb(self.v.sinh(), self.v.cosh() * self.d)

    def cosh(self) -> "DualArb":
        return DualArb(self.v.cosh(), self.v.sinh() * self.d)

    def tanh(self) -> "DualArb":
        t = self.v.tanh()
        return DualArb(t, (flint.arb(1) - t * t) * self.d)

    def erf(self) -> "DualArb":
        c = flint.arb(2) / flint.arb.pi().sqrt()
        return DualArb(self.v.erf(), c * (-(self.v * self.v)).exp() * self.d)

    def atan(self) -> "DualArb":
        return DualArb(self.v.atan(), self.d / (flint.arb(1) + self.v * self.v))


# ------------------------------------------------------------------ 2. Safe AST Expression Compiler

def _fn_exp(x: Any) -> Any:
    return x.exp()


def _fn_log(x: Any) -> Any:
    return x.log()


def _fn_sqrt(x: Any) -> Any:
    return x.sqrt()


def _fn_sin(x: Any) -> Any:
    return x.sin()


def _fn_cos(x: Any) -> Any:
    return x.cos()


def _fn_tan(x: Any) -> Any:
    return x.tan()


def _fn_sinh(x: Any) -> Any:
    return x.sinh()


def _fn_cosh(x: Any) -> Any:
    return x.cosh()


def _fn_tanh(x: Any) -> Any:
    return x.tanh()


def _fn_erf(x: Any) -> Any:
    return x.erf()


def _fn_atan(x: Any) -> Any:
    return x.atan()


def _fn_sigmoid(x: Any) -> Any:
    return flint.arb(1) / (flint.arb(1) + (-x).exp())


def _fn_silu(x: Any) -> Any:
    return x * _fn_sigmoid(x)


def _fn_gelu(x: Any) -> Any:
    return flint.arb("0.5") * x * (flint.arb(1) + (x / flint.arb(2).sqrt()).erf())


def _fn_softplus(x: Any) -> Any:
    return (flint.arb(1) + x.exp()).log()


def _fn_rsqrt(x: Any) -> Any:
    return flint.arb(1) / x.sqrt()


SAFE_FUNCS: dict[str, Callable[[Any], Any]] = {
    "exp": _fn_exp,
    "log": _fn_log,
    "ln": _fn_log,
    "sqrt": _fn_sqrt,
    "rsqrt": _fn_rsqrt,
    "sin": _fn_sin,
    "cos": _fn_cos,
    "tan": _fn_tan,
    "sinh": _fn_sinh,
    "cosh": _fn_cosh,
    "tanh": _fn_tanh,
    "erf": _fn_erf,
    "atan": _fn_atan,
    "arctan": _fn_atan,
    "sigmoid": _fn_sigmoid,
    "silu": _fn_silu,
    "swish": _fn_silu,
    "gelu": _fn_gelu,
    "softplus": _fn_softplus,
}


def compile_expr(expr_str: str) -> ArbFn:
    """Safely compile a mathematical expression string into an Arb/DualArb evaluator.

    Uses Python's `ast` module with a strict allowlist (zero `eval()` execution risk).
    Supports variable `x`, constants `pi`, `e`, arithmetic `+ - * / **`, and
    functions in `SAFE_FUNCS`.
    """
    cleaned = expr_str.strip().replace("^", "**")
    if not cleaned:
        raise ValueError("Empty expression")
    tree = ast.parse(cleaned, mode="eval")

    def _eval_node(node: ast.AST, x: Any) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, x)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, int):
                return flint.arb(int(node.value))
            return flint.arb(ast.get_source_segment(cleaned, node).replace("_", ""))
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x
            if node.id == "pi":
                return flint.arb.pi()
            if node.id == "e":
                return flint.arb(1).exp()
            raise ValueError(f"Unknown identifier '{node.id}'. Allowed: x, pi, e")
        if isinstance(node, ast.UnaryOp):
            v = _eval_node(node.operand, x)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            raise ValueError(f"Unsupported unary op {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            l = _eval_node(node.left, x)
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                return l ** int(node.right.value)
            r = _eval_node(node.right, x)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.Pow):
                return l ** r
            raise ValueError(f"Unsupported binary op {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name not in SAFE_FUNCS:
                raise ValueError(f"Unsupported function '{fn_name}'. Allowed: {sorted(SAFE_FUNCS.keys())}")
            if len(node.args) != 1 or node.keywords:
                raise ValueError(f"Function '{fn_name}' expects exactly 1 positional argument")
            return SAFE_FUNCS[fn_name](_eval_node(node.args[0], x))
        raise ValueError(f"Unsupported AST syntax: {type(node).__name__}")

    def _compiled(x: Any) -> Any:
        return _eval_node(tree, x)

    return _compiled


# ------------------------------------------------------------------ 3. Continuum Interval Certifier

@dataclass
class IntervalCertificate:
    name: str
    domain: tuple[float, float]
    prec_bits: int
    subintervals_checked: int
    certified_linf_upper_bound: float
    certified_linf_lower_bound: float
    argmax_interval: tuple[float, float]
    approx_min_lower_bound: float
    approx_max_upper_bound: float
    all_finite_no_domain_error: bool
    passed_budget: bool
    error_budget: float | None
    passed_min_bound: bool
    min_bound: float | None
    passed_max_bound: bool
    max_bound: float | None
    epistemic_grade: str
    seconds: float


def _arb_ub(x: flint.arb) -> float:
    return _out(x)


def _arb_lb(x: flint.arb) -> float:
    return _out(x, False)


def _make_interval_ball(lo: float, hi: float) -> flint.arb:
    return flint.arb(lo).union(flint.arb(hi))


def certify_1d_interval(
    name: str,
    target_fn: ArbFn | str,
    approx_fn: ArbFn | str,
    domain: tuple[float, float],
    *,
    n_intervals: int = 256,
    refine_steps: int = 8,
    prec: int = 256,
    error_budget: float | None = None,
    min_bound: float | None = None,
    max_bound: float | None = None,
) -> IntervalCertificate:
    """Rigorously enclose sup_{x in [a, b]} |target(x) - approx(x)| using 256-bit Arb
    interval arithmetic + DualArb centered-form derivatives + priority-queue branch-and-bound.
    """
    t0 = time.time()
    flint.ctx.prec = prec
    tfn: ArbFn = compile_expr(target_fn) if isinstance(target_fn, str) else target_fn
    afn: ArbFn = compile_expr(approx_fn) if isinstance(approx_fn, str) else approx_fn

    a, b = float(domain[0]), float(domain[1])
    span = b - a
    if span <= 0:
        raise ValueError("Domain must satisfy a < b")

    intervals: list[tuple[float, float]] = [
        (a + span * (i / n_intervals), b if i + 1 == n_intervals else a + span * ((i + 1) / n_intervals))
        for i in range(n_intervals)
    ]

    def eval_box(lo: float, hi: float) -> tuple[float, float, float, float, bool]:
        ball = _make_interval_ball(lo, hi)
        mid_pt = (flint.arb(lo) + flint.arb(hi)) / 2
        half_w = abs(ball - mid_pt).upper()
        try:
            tv = tfn(ball)
            av = afn(ball)
            diff = abs(tv - av)
            if not (tv.is_finite() and av.is_finite() and diff.is_finite()):
                return float("inf"), float("inf"), float("-inf"), float("inf"), False
            ub = _arb_ub(diff)
            mid_diff = abs(tfn(mid_pt) - afn(mid_pt))
            lb = max(0.0, _arb_lb(mid_diff))
            amin, amax = _arb_lb(av), _arb_ub(av)
            try:
                dball = DualArb(ball, flint.arb(1))
                d_res = tfn(dball) - afn(dball)
                if isinstance(d_res, DualArb) and d_res.d.is_finite():
                    mv_ub = _arb_ub(mid_diff + abs(d_res.d) * half_w)
                    if mv_ub < ub:
                        ub = mv_ub
                d_av = afn(dball)
                if isinstance(d_av, DualArb) and d_av.d.is_finite():
                    mid_av = afn(mid_pt)
                    av_rad = abs(d_av.d) * half_w
                    amin = max(amin, _arb_lb(mid_av - av_rad))
                    amax = min(amax, _arb_ub(mid_av + av_rad))
            except Exception:
                pass
            return ub, lb, amin, amax, True
        except Exception:
            return float("inf"), float("inf"), float("-inf"), float("inf"), False

    heap: list[tuple[float, float, float, float, float, float, bool]] = []
    max_lb = 0.0
    for lo, hi in intervals:
        ub, lb, amin, amax, ok = eval_box(lo, hi)
        if lb > max_lb:
            max_lb = lb
        heapq.heappush(heap, (-ub, lb, lo, hi, amin, amax, ok))

    total_checked = len(heap)
    max_splits = max(64, refine_steps * 64)
    rel_tol = 0.015
    for _ in range(max_splits):
        neg_ub, lb, lo, hi, amin, amax, ok = heap[0]
        cur_ub = -neg_ub
        if not ok or (cur_ub - max_lb) <= max(1e-7, rel_tol * max_lb):
            break
        heapq.heappop(heap)
        mid = 0.5 * (lo + hi)
        for sub_lo, sub_hi in ((lo, mid), (mid, hi)):
            s_ub, s_lb, s_amin, s_amax, s_ok = eval_box(sub_lo, sub_hi)
            if s_lb > max_lb:
                max_lb = s_lb
            heapq.heappush(heap, (-s_ub, s_lb, sub_lo, sub_hi, s_amin, s_amax, s_ok))
            total_checked += 1

    records = [(-r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in heap]
    all_ok = all(r[6] for r in records)
    worst = max(records, key=lambda r: r[0])
    linf_ub = worst[0]
    linf_lb = max(r[1] for r in records)
    approx_min_lb = min(r[4] for r in records)
    approx_max_ub = max(r[5] for r in records)

    passed_budget = True if error_budget is None else (all_ok and linf_ub <= error_budget)
    passed_min = True if min_bound is None else (all_ok and approx_min_lb >= min_bound)
    passed_max = True if max_bound is None else (all_ok and approx_max_ub <= max_bound)
    passed_all = all_ok and passed_budget and passed_min and passed_max
    grade = "CERTIFIED_ARB_256B" if passed_all else "FAILED_CERTIFICATION"

    return IntervalCertificate(
        name=name,
        domain=(a, b),
        prec_bits=prec,
        subintervals_checked=total_checked,
        certified_linf_upper_bound=linf_ub,
        certified_linf_lower_bound=linf_lb,
        argmax_interval=(worst[2], worst[3]),
        approx_min_lower_bound=approx_min_lb,
        approx_max_upper_bound=approx_max_ub,
        all_finite_no_domain_error=all_ok,
        passed_budget=passed_budget,
        error_budget=error_budget,
        passed_min_bound=passed_min,
        min_bound=min_bound,
        passed_max_bound=passed_max,
        max_bound=max_bound,
        epistemic_grade=grade,
        seconds=round(time.time() - t0, 4),
    )


# ------------------------------------------------------------------ 4. Certified Polynomial Synthesizer

def _horner_code(coeffs: list[float], var: str = "x") -> str:
    """Format monomial coefficients [c0, c1, ..., cd] as Horner's method."""
    d = len(coeffs) - 1
    expr = f"{coeffs[d]:.17g}"
    for k in range(d - 1, -1, -1):
        c = coeffs[k]
        sign = "+" if c >= 0 else "-"
        expr = f"({expr}) * {var} {sign} {abs(c):.17g}"
    return expr


def synthesize_certified_poly(
    name: str,
    target_expr: str,
    domain: tuple[float, float],
    degree: int,
    *,
    max_bound: float | None = None,
    min_bound: float | None = None,
    prec: int = 256,
) -> dict[str, Any]:
    """Synthesize a near-minimax Chebyshev polynomial approximation of `target_expr` on [a, b],
    optionally enforce [min_bound, max_bound], and certify it with 256-bit DualArb intervals.
    """
    import numpy as np

    flint.ctx.prec = prec
    tfn = compile_expr(target_expr)
    a, b = float(domain[0]), float(domain[1])
    # Oversampled Chebyshev nodes for near-minimax least-squares fit
    m = max(64, 8 * (degree + 1))
    k = np.arange(m)
    t_nodes = np.cos((2 * k + 1) * math.pi / (2 * m))
    x_nodes = 0.5 * (a + b) + 0.5 * (b - a) * t_nodes
    y_nodes = np.array([float(tfn(flint.arb(float(xv))).mid()) for xv in x_nodes], dtype=np.float64)

    # Fit in normalized u in [-1, 1] then expand to monomial basis in x
    cheb = np.polynomial.Chebyshev.fit(x_nodes, y_nodes, deg=degree, domain=[a, b])
    poly = cheb.convert(kind=np.polynomial.Polynomial, domain=[-1, 1], window=[-1, 1])
    # Direct stable monomial fit via Chebyshev.convert(kind=Polynomial) in original x:
    poly_x = cheb.convert(kind=np.polynomial.Polynomial)
    coeffs = [float(c) for c in poly_x.coef]
    while len(coeffs) < degree + 1:
        coeffs.append(0.0)

    def make_poly_fn(cs: list[float]) -> ArbFn:
        arb_cs = [flint.arb(repr(c)) for c in cs]
        def _p(x: Any) -> Any:
            acc: Any = arb_cs[-1]
            for c in reversed(arb_cs[:-1]):
                acc = acc * x + c
            return acc
        return _p

    cert = certify_1d_interval(
        name, tfn, make_poly_fn(coeffs), (a, b),
        prec=prec, min_bound=min_bound, max_bound=max_bound,
    )
    # If max_bound was exceeded by tiny overshoot, apply certified safety scale/shift
    if max_bound is not None and cert.approx_max_upper_bound > max_bound and cert.approx_max_upper_bound > 0:
        margin = 1e-4
        scale = (max_bound - margin) / cert.approx_max_upper_bound
        coeffs = [c * scale for c in coeffs]
        cert = certify_1d_interval(
            name, tfn, make_poly_fn(coeffs), (a, b),
            prec=prec, min_bound=min_bound, max_bound=max_bound,
        )

    horner = _horner_code(coeffs, "x")
    c99_code = (
        f"/* Certified sup_[{a},{b}] |{name} - ({target_expr})| <= {cert.certified_linf_upper_bound:.6e} */\n"
        f"static inline double {name}(double x) {{\n"
        f"    return {horner};\n"
        f"}}"
    )
    triton_code = (
        f"@triton.jit\n"
        f"def {name}_triton(x):\n"
        f"    # Certified sup_[{a},{b}] L_inf <= {cert.certified_linf_upper_bound:.6e} (256-bit Arb)\n"
        f"    return {horner}"
    )
    return {
        "name": name,
        "target_expr": target_expr,
        "degree": degree,
        "coeffs_monomial": coeffs,
        "certificate": asdict(cert),
        "c99": c99_code,
        "triton": triton_code,
    }


# ------------------------------------------------------------------ 5. Lean 4 Static Axiom/Sorry Auditor

def audit_lean_directory(lean_dir: Path) -> dict[str, Any]:
    """Static audit of Lean 4 files for sorry/admit and custom axioms."""
    files = sorted(lean_dir.rglob("*.lean"))
    theorems = lemmas = sorries = custom_axioms = 0
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        cleaned = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        cleaned = re.sub(r"--[^\n]*", "", cleaned)
        theorems += len(re.findall(r"(?m)^\s*(?:private\s+)?theorem\s+", cleaned))
        lemmas += len(re.findall(r"(?m)^\s*(?:private\s+)?lemma\s+", cleaned))
        sorries += len(re.findall(r"\bsorry\b", cleaned))
        custom_axioms += len(re.findall(r"(?m)^\s*axiom\s+", cleaned))
    return {
        "lean_dir": str(lean_dir),
        "files": len(files),
        "theorems": theorems,
        "lemmas": lemmas,
        "sorry_count": sorries,
        "custom_axioms": custom_axioms,
        "clean": (sorries == 0 and custom_axioms == 0 and len(files) > 0),
    }


# ------------------------------------------------------------------ 6. Built-In ML & QSVT Kernel Suite

def certify_builtin_ml_kernels() -> list[IntervalCertificate]:
    """Certify 8 real-world ML / DSP / QSVT kernels on closed domains in 256-bit Arb."""
    specs = [
        (
            "tanh_gelu_vs_exact_gelu",
            "gelu(x)",
            "0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x**3)))",
            (-6.0, 6.0), 5e-4, None, None,
        ),
        (
            "quick_gelu_vs_exact_gelu",
            "gelu(x)",
            "x * sigmoid(1.702 * x)",
            (-6.0, 6.0), 0.025, None, None,
        ),
        (
            "pade33_tanh_vs_exact_tanh",
            "tanh(x)",
            "x*(15 + x**2)/(15 + 6*x**2)",
            (-2.0, 2.0), 0.015, -1.0, 1.0,
        ),
        (
            "eml_qsvt_softmax_p6_beta25",
            "exp(2.5*(x - 1))",
            "13/165 + (92/463)*x + (126/445)*x**2 + (1/5)*x**3 + (58/241)*x**4 - (33/452)*x**5 + (23/397)*x**6",
            (0.0, 1.0), 0.02, 0.0, 1.0,
        ),
        (
            "fast_rational_sigmoid_vs_exact",
            "sigmoid(x)",
            "0.5 + 0.5*(x*(15 + 0.25*x**2)/(30 + 3*x**2))",
            (-4.0, 4.0), 0.01, 0.0, 1.0,
        ),
        (
            "fast_rational_silu_vs_exact",
            "silu(x)",
            "x * (0.5 + 0.5*(x*(15 + 0.25*x**2)/(30 + 3*x**2)))",
            (-4.0, 4.0), 0.025, None, None,
        ),
        (
            "pade33_exp_vs_exact_exp",
            "exp(x)",
            "(120 + 60*x + 12*x**2 + x**3) / (120 - 60*x + 12*x**2 - x**3)",
            (-1.0, 1.0), 5e-5, 0.0, None,
        ),
        (
            "poly_sin_vs_exact_sin",
            "sin(x)",
            "x - x**3/6 + x**5/120 - x**7/5040",
            (-1.5707963267948966, 1.5707963267948966), 2e-4, -1.01, 1.01,
        ),
    ]
    return [
        certify_1d_interval(nm, tgt, apx, dom, error_budget=bgt, min_bound=mn, max_bound=mx)
        for nm, tgt, apx, dom, bgt, mn, mx in specs
    ]


def emit_certified_headers(certs: list[IntervalCertificate], out_dir: Path) -> None:
    by = {c.name: c for c in certs}
    c99_lines = [
        f"/* Generated by eml-certify v{__version__}. Bounds refer to the exact reference expressions. */",
        "#ifndef EML_CERTIFIED_ACTIVATIONS_H",
        "#define EML_CERTIFIED_ACTIVATIONS_H",
        "#include <math.h>",
        "",
        f"/* Certified sup_[-6,6] |tanh_gelu - erf_gelu| <= {by['tanh_gelu_vs_exact_gelu'].certified_linf_upper_bound!r} */",
        "static inline double eml_tanh_gelu(double x) {",
        "    const double k = 0.79788456080286535588;",
        "    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));",
        "}",
        "",
        f"/* Certified sup_[-2,2] |pade33_tanh - tanh| <= {by['pade33_tanh_vs_exact_tanh'].certified_linf_upper_bound!r} */",
        "static inline double eml_pade33_tanh(double x) {",
        "    double x2 = x * x;",
        "    return x * (15.0 + x2) / (15.0 + 6.0 * x2);",
        "}",
        "",
        f"/* Certified sup_[0,1] |P6 - exp(2.5*(x-1))| <= {by['eml_qsvt_softmax_p6_beta25'].certified_linf_upper_bound!r}, max_ub={by['eml_qsvt_softmax_p6_beta25'].approx_max_upper_bound!r} <= 1.0 */",
        "static inline double eml_qsvt_softmax_p6(double x) {",
        "    return ((((((23.0/397.0)*x - 33.0/452.0)*x + 58.0/241.0)*x + 0.2)*x + 126.0/445.0)*x + 92.0/463.0)*x + 13.0/165.0;",
        "}",
        "",
        f"/* Certified sup_[-4,4] |fast_rational_sigmoid - sigmoid| <= {by['fast_rational_sigmoid_vs_exact'].certified_linf_upper_bound!r} */",
        "static inline double eml_fast_rational_sigmoid(double x) {",
        "    double x2 = x * x;",
        "    return 0.5 + 0.5 * (x * (15.0 + 0.25 * x2) / (30.0 + 3.0 * x2));",
        "}",
        "",
        f"/* Certified sup_[-4,4] |fast_rational_silu - silu| <= {by['fast_rational_silu_vs_exact'].certified_linf_upper_bound!r} */",
        "static inline double eml_fast_rational_silu(double x) {",
        "    return x * eml_fast_rational_sigmoid(x);",
        "}",
        "",
        f"/* Certified sup_[-1,1] |pade33_exp - exp| <= {by['pade33_exp_vs_exact_exp'].certified_linf_upper_bound!r} */",
        "static inline double eml_pade33_exp(double x) {",
        "    double x2 = x * x, x3 = x2 * x;",
        "    return (120.0 + 60.0*x + 12.0*x2 + x3) / (120.0 - 60.0*x + 12.0*x2 - x3);",
        "}",
        "",
        "#endif /* EML_CERTIFIED_ACTIVATIONS_H */",
        "",
    ]
    (out_dir / "certified_activations.h").write_text("\n".join(c99_lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eml-certify", description="256-bit Arb Continuum Interval Verifier & Synthesizer")
    sub = parser.add_subparsers(dest="cmd")

    p_b = sub.add_parser("builtin", help="Certify all 8 built-in ML/DSP/QSVT kernels and emit C99 header")
    p_b.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)

    p_c = sub.add_parser("check", help="Certify a custom approximation on [a, b] (CI gate: exits 0 on pass, 1 on fail)")
    p_c.add_argument("--name", default="custom_kernel")
    p_c.add_argument("--target", required=True, help="Exact target expression in x, e.g. 'gelu(x)'")
    p_c.add_argument("--approx", required=True, help="Candidate approximation in x")
    p_c.add_argument("--domain", nargs=2, type=float, required=True, metavar=("A", "B"))
    p_c.add_argument("--budget", type=float, default=None, help="Maximum allowed L_inf error")
    p_c.add_argument("--min-bound", type=float, default=None)
    p_c.add_argument("--max-bound", type=float, default=None)
    p_c.add_argument("--json", action="store_true", dest="as_json")

    p_c.add_argument("--dtype", choices=("exact", *FLOAT_FORMATS), default=None)
    p_c.add_argument("--fma", action="store_true")
    p_c.add_argument("--ulp-budget", type=float)

    p_fp = sub.add_parser("fp-audit", parents=[p_c], add_help=False)

    p_piece = sub.add_parser("synth-piecewise")
    p_piece.add_argument("--name", default="eml_piecewise")
    p_piece.add_argument("--target", required=True)
    p_piece.add_argument("--domain", type=float, nargs=2, required=True)
    p_piece.add_argument("--num-segments", type=int, default=4)
    p_piece.add_argument("--degree", type=int, default=4)
    p_piece.add_argument("--dtype", choices=("exact", "fp32", "fp64"), default="fp32")
    p_exp = sub.add_parser("synth-exp")
    p_exp.add_argument("--name", default="eml_fast_exp_f32")
    p_exp.add_argument("--domain", type=float, nargs=2, default=(-20., 20.))
    p_exp.add_argument("--degree", type=int, default=5)
    p_exp.add_argument("--dtype", choices=("fp32", "fp64"), default="fp32")

    p_s = sub.add_parser("synth", help="Synthesize & 256-bit Arb certify a minimax polynomial approximation")
    p_s.add_argument("--name", default="synthesized_kernel")
    p_s.add_argument("--target", required=True)
    p_s.add_argument("--domain", nargs=2, type=float, required=True, metavar=("A", "B"))
    p_s.add_argument("--degree", type=int, default=6)
    p_s.add_argument("--min-bound", type=float, default=None)
    p_s.add_argument("--max-bound", type=float, default=None)

    p_l = sub.add_parser("audit-lean", help="Audit a Lean 4 directory for sorry and custom axioms")
    p_l.add_argument("lean_dir", type=Path)

    args = parser.parse_args(argv)
    cmd = args.cmd or "builtin"

    if cmd == "builtin":
        out_dir = getattr(args, "out_dir", Path(__file__).resolve().parent)
        certs = certify_builtin_ml_kernels()
        emit_certified_headers(certs, out_dir)
        report = {
            "tool": "eml-certify",
            "version": __version__,
            "precision_bits": 256,
            "certificates": [asdict(c) for c in certs],
            "all_passed": all(c.epistemic_grade == "CERTIFIED_ARB_256B" for c in certs),
        }
        (out_dir / "certification_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("=== EML-Certify 256-Bit Arb Continuum Certification Report (8 Kernels) ===")
        for c in certs:
            print(
                f"  [{c.epistemic_grade}] {c.name:34s} on {c.domain} | "
                f"L_inf <= {c.certified_linf_upper_bound:.6e} (lb={c.certified_linf_lower_bound:.6e}) | "
                f"range=[{c.approx_min_lower_bound:.4f}, {c.approx_max_upper_bound:.4f}] | boxes={c.subintervals_checked}"
            )
        return 0 if report["all_passed"] else 1

    if cmd in ("synth-piecewise", "synth-exp"):
        if cmd == "synth-piecewise":
            result = synthesize_piecewise_poly(args.name, args.target, args.domain,
                                               args.num_segments, args.degree, args.dtype)
        else:
            result = synthesize_range_reduced_exp(args.name, args.domain, args.degree, args.dtype)
        print(json.dumps(result, indent=2))
        return int(result["epistemic_grade"] == "FAILED_CERTIFICATION")

    if cmd in ("check", "fp-audit"):
        dtype = args.dtype or ("exact" if cmd == "check" else "fp32")
        if cmd == "fp-audit" and dtype == "exact":
            parser.error("fp-audit requires a floating-point dtype")
        if dtype != "exact":
            options = dict(fma=args.fma, error_budget=args.budget, ulp_budget=args.ulp_budget)
            if cmd == "fp-audit" and dtype in ("bf16", "fp16"):
                if args.min_bound is not None or args.max_bound is not None:
                    parser.error("range budgets apply to continuum checks")
                result = certify_exhaustive_lowprec(args.name, args.target, args.approx,
                                                   args.domain, dtype, **options)
            else:
                result = certify_float_expr(args.name, args.target, args.approx, args.domain,
                                            dtype, min_bound=args.min_bound,
                                            max_bound=args.max_bound, **options)
            if args.as_json:
                print(json.dumps({k: v if not isinstance(v, float) or math.isfinite(v) else None
                                  for k, v in result.items()}, indent=2))
            else:
                error = result.get("max_abs_err_bound", result.get("max_abs_err"))
                ulp = result.get("max_ulp_err_bound", result.get("max_ulp_err"))
                print(f"[{result['epistemic_grade']}] {args.name} | absolute <= {error} | ULP <= {ulp}")
            return int(result["epistemic_grade"] == "FAILED_CERTIFICATION")
        if args.ulp_budget is not None or args.fma:
            parser.error("--ulp-budget and --fma require a floating-point dtype")
        cert = certify_1d_interval(
            args.name, args.target, args.approx, (args.domain[0], args.domain[1]),
            error_budget=args.budget, min_bound=args.min_bound, max_bound=args.max_bound,
        )
        if args.as_json:
            print(json.dumps(asdict(cert), indent=2))
        else:
            print(
                f"[{cert.epistemic_grade}] {cert.name} on {cert.domain} | "
                f"L_inf <= {cert.certified_linf_upper_bound:.6e} (lb={cert.certified_linf_lower_bound:.6e}) | "
                f"range=[{cert.approx_min_lower_bound:.6f}, {cert.approx_max_upper_bound:.6f}]"
            )
        return 0 if cert.epistemic_grade == "CERTIFIED_ARB_256B" else 1

    if cmd == "synth":
        res = synthesize_certified_poly(
            args.name, args.target, (args.domain[0], args.domain[1]), args.degree,
            min_bound=args.min_bound, max_bound=args.max_bound,
        )
        print(json.dumps(res["certificate"], indent=2))
        print("\n--- C99 ---\n" + res["c99"])
        print("\n--- Triton ---\n" + res["triton"])
        return 0 if res["certificate"]["epistemic_grade"] == "CERTIFIED_ARB_256B" else 1

    if cmd == "audit-lean":
        aud = audit_lean_directory(args.lean_dir)
        print(json.dumps(aud, indent=2))
        return 0 if aud["clean"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
