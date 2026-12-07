"""IEEE round-to-nearest certification and kernel generation."""
from __future__ import annotations

import ast
import ctypes
import math
import operator
import random
import re
import subprocess
import struct
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import flint

Arb = flint.arb


@dataclass(frozen=True)
class FloatFormat:
    p: int
    emin: int
    emax: int

    @property
    def u(self):
        return Fraction(2) ** -self.p

    @property
    def eta(self):
        return Fraction(2) ** (self.emin - self.p)

    @property
    def max_finite(self):
        return (2 - 2 * self.u) * Fraction(2) ** self.emax

    def ulp(self, magnitude):
        return Fraction(2) ** (max(self.emin, _exponent(magnitude)) - self.p + 1)

    def quantize(self, value):
        """Return the exact dyadic result, including ties-to-even and subnormals."""
        value = Fraction(value)
        step = self.ulp(abs(value))
        result = round(value / step) * step
        if abs(result) > self.max_finite:
            raise OverflowError("IEEE rounding overflow")
        return result


FLOAT_FORMATS = {
    "fp64": FloatFormat(53, -1022, 1023),
    "fp32": FloatFormat(24, -126, 127),
    "bf16": FloatFormat(8, -126, 127),
    "fp16": FloatFormat(11, -14, 15),
}


def _exponent(value):
    if not value:
        return -10000
    shift = value.numerator.bit_length() - value.denominator.bit_length()
    return shift - (value < Fraction(2) ** shift)


def _arb(value):
    value = Fraction(value)
    return Arb(value.numerator) / value.denominator


def _fraction(value):
    mantissa, exponent = value.man_exp()
    return Fraction(int(mantissa)) * Fraction(2) ** int(exponent)


def _dyadic(value):
    mantissa, exponent = value.man_exp()
    return [int(mantissa), int(exponent)]


def _out(value, upper=True):
    if not value.is_finite():
        return math.inf if upper else -math.inf
    exact = _fraction(value.upper() if upper else value.lower())
    try:
        result = float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf
    if (upper and result < exact) or (not upper and result > exact):
        result = math.nextafter(result, math.inf if upper else -math.inf)
    return result


def _inward_sample(x, limit, fmt, upward):
    if (upward and x >= limit) or (not upward and x <= limit):
        return x
    value = Fraction(x)
    # The predecessor of a positive power of two uses the preceding binade.
    toward_zero = (value > 0 and not upward) or (value < 0 and upward)
    magnitude = abs(value)
    if toward_zero:
        magnitude /= 2
    step = fmt.ulp(magnitude)
    if toward_zero and abs(value) != Fraction(2) ** _exponent(abs(value)):
        step = fmt.ulp(abs(value))
    return float(value + step if upward else value - step)


def _domain(domain):
    a, b = map(float, domain)
    if not (math.isfinite(b - a) and a < b):
        raise ValueError("Domain must have finite endpoints and positive finite width")
    return a, b


def _rounded(fmt, value):
    ball = getattr(value, "v", value)
    if not ball.is_finite() or abs(ball).upper() > _arb(fmt.max_finite):
        raise ArithmeticError("Cannot exclude overflow or invalid arithmetic")
    scale = Arb(1, _arb(fmt.u))
    offset = Arb(0, _arb(fmt.eta))
    return value * scale + offset


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def _round_arb_constant(value, fmt):
    if not value.is_finite():
        raise ArithmeticError("Cannot round a nonfinite enclosure")
    lo = fmt.quantize(_fraction(value.lower()))
    hi = fmt.quantize(_fraction(value.upper()))
    if lo != hi:
        raise ArithmeticError("Arb enclosure does not resolve the rounding decision")
    return lo


def _expression(source, constant, rnd, fma, call=None, named=None):
    source = source.replace("^", "**").strip()
    tree = ast.parse(source, mode="eval")

    def evaluate(node, x):
        if isinstance(node, ast.Name):
            if node.id == "x":
                return x
            if named and node.id in named:
                return named[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = node.value if type(node.value) is int else ast.get_source_segment(source, node)
            return constant(Fraction(literal))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = evaluate(node.operand, x)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                n = ast.literal_eval(node.right)
                if type(n) is not int or abs(n) > 1024:
                    raise ValueError("Rounded powers require integer exponents of magnitude <= 1024")
                if not n:
                    return constant(1)
                base = result = evaluate(node.left, x)
                for _ in range(abs(n) - 1):
                    result = rnd(result * base)
                return rnd(constant(1) / result) if n < 0 else result
            left, right = node.left, node.right
            if fma and isinstance(node.op, (ast.Add, ast.Sub)):
                if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mult):
                    product = evaluate(left.left, x) * evaluate(left.right, x)
                    return rnd(_OPS[type(node.op)](product, evaluate(right, x)))
            if type(node.op) in _OPS:
                return rnd(_OPS[type(node.op)](evaluate(left, x), evaluate(right, x)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords and call:
            return call(node.func.id, evaluate(node.args[0], x))
        raise ValueError("Unsupported rounded expression syntax")

    return lambda x: evaluate(tree.body, x)


def _horner(coeffs, rnd, fma):
    def evaluate(x):
        result = coeffs[-1]
        for c in reversed(coeffs[:-1]):
            product = x * result
            result = rnd((product if fma else rnd(product)) + c)
        return result
    return evaluate


def _coeffs(coeffs, fmt):
    result = [fmt.quantize(c) if fmt else Fraction(c) for c in coeffs]
    if not result:
        raise ValueError("At least one coefficient is required")
    return result


def _continuum(name, target_expr, domain, dtype, build, *, error_budget=None,
               ulp_budget=None, min_bound=None, max_bound=None, n_intervals=1024,
               round_input=True):
    from eml_certify import DualArb, compile_expr
    a, b = _domain(domain)
    if n_intervals < 1:
        raise ValueError("n_intervals must be positive")
    fmt = FLOAT_FORMATS.get(dtype)
    with flint.ctx.workprec(256):
        target = compile_expr(target_expr)
        rnd = (lambda value: _rounded(fmt, value)) if fmt else (lambda value: value)

        def lifted(value):
            return DualArb(_arb(value))

        kernel = build(lifted, rnd)

        def evaluate(x):
            return kernel(rnd(x) if round_input else x)

        abs_max = ulp_max = 0.0
        ymin, ymax = math.inf, -math.inf
        worst = (a, b)
        finite = True
        edges = [a + (b - a) * (i / n_intervals) for i in range(n_intervals)] + [b]
        for lo, hi in zip(edges, edges[1:]):
            ball = Arb(lo).union(Arb(hi))
            center = (Arb(lo) + Arb(hi)) / 2
            radius = abs(ball - center).upper()
            try:
                x = DualArb(ball, 1)
                truth = target(x)
                truth = truth if isinstance(truth, DualArb) else DualArb(truth)
                approx = evaluate(x)
                error = abs((approx - truth).v).upper()
                midpoint = DualArb(center)
                residual = evaluate(midpoint) - target(midpoint)
                derivative = (approx - truth).d
                if derivative.is_finite() and residual.v.is_finite():
                    centered = (abs(residual.v) + abs(derivative) * radius).upper()
                    if centered < error:
                        error = centered
                if not (error.is_finite() and approx.v.is_finite() and truth.v.is_finite()):
                    raise ArithmeticError("Nonfinite evaluation")
                bound = _out(error)
                if bound > abs_max:
                    abs_max, worst = bound, (lo, hi)
                if fmt:
                    minimum = _fraction(abs(truth.v).abs_lower())
                    ulp_max = max(ulp_max, _out(error / _arb(fmt.ulp(minimum))))
                ymin = min(ymin, _out(approx.v, False))
                ymax = max(ymax, _out(approx.v))
            except ArithmeticError:
                finite = False
                abs_max, ulp_max, ymin, ymax = math.inf, math.inf, -math.inf, math.inf
                break
    passed_budget = finite and (error_budget is None or abs_max <= error_budget)
    passed_ulp = finite and (ulp_budget is None or (fmt is not None and ulp_max <= ulp_budget))
    passed_min = min_bound is None or (finite and ymin >= min_bound)
    passed_max = max_bound is None or (finite and ymax <= max_bound)
    return dict(name=name, domain=(a, b), dtype=dtype, prec_bits=256,
                certified_linf_upper_bound=abs_max, max_abs_err_bound=abs_max,
                max_ulp_err_bound=ulp_max if fmt else None, argmax_interval=worst,
                approx_min_lower_bound=ymin, approx_max_upper_bound=ymax,
                all_finite_no_domain_error=finite, passed_budget=passed_budget,
                passed_ulp_budget=passed_ulp, passed_min_bound=passed_min,
                passed_max_bound=passed_max,
                epistemic_grade="CERTIFIED_ARB_256B" if all(
                    (passed_budget, passed_ulp, passed_min, passed_max)) else "FAILED_CERTIFICATION")


def certify_float_horner(name, target_expr, coeffs, domain, dtype="fp32", fma=True, **options):
    """Certify ascending monomial coefficients under the specified Horner schedule."""
    coefficients = _coeffs(coeffs, FLOAT_FORMATS[dtype])
    return _continuum(name, target_expr, domain, dtype,
                      lambda c, r: _horner([c(v) for v in coefficients], r, fma), **options)


def certify_float_expr(name, target_expr, approx_expr, domain, dtype="fp32", fma=False, **options):
    """Certify arithmetic ASTs. Elementary calls assume correctly rounded primitives."""
    from eml_certify import SAFE_FUNCS
    fmt = FLOAT_FORMATS[dtype]

    def build(c, r):
        def call(name, value):
            if name not in SAFE_FUNCS:
                raise ValueError(f"Unsupported rounded function {name}")
            # Composite activations use the explicit rounded arithmetic AST.
            if name in _ACTIVATIONS:
                return _expression(_ACTIVATIONS[name], constants, r, False, call)(value)
            return r(SAFE_FUNCS[name](value))

        def constants(value):
            return c(fmt.quantize(value))

        named = {name: c(_round_arb_constant(value, fmt)) for name, value in
                 (("pi", Arb.pi()), ("e", Arb(1).exp()))}
        return _expression(approx_expr, constants, r, fma, call, named)

    return _continuum(name, target_expr, domain, dtype, build, **options)


_ACTIVATIONS = {
    "sigmoid": "1/(1+exp(-x))", "silu": "x*sigmoid(x)", "swish": "x*sigmoid(x)",
    "gelu": "0.5*x*(1+erf(x/sqrt(2)))", "softplus": "log(1+exp(x))",
    "rsqrt": "1/sqrt(x)",
}


class LowPrecision:
    """Exact rational simulation value for arithmetic callables."""
    def __init__(self, value, fmt):
        self.value = fmt.quantize(value)
        self.fmt = fmt

    def _op(self, other, operation, reverse=False):
        other = other.value if isinstance(other, LowPrecision) else self.fmt.quantize(other)
        a, b = (other, self.value) if reverse else (self.value, other)
        return LowPrecision(operation(a, b), self.fmt)

    def __add__(self, other): return self._op(other, operator.add)
    def __sub__(self, other): return self._op(other, operator.sub)
    def __mul__(self, other): return self._op(other, operator.mul)
    def __truediv__(self, other): return self._op(other, operator.truediv)
    def __radd__(self, other): return self.__add__(other)
    def __rsub__(self, other): return self._op(other, operator.sub, True)
    def __rmul__(self, other): return self.__mul__(other)
    def __rtruediv__(self, other): return self._op(other, operator.truediv, True)
    def __neg__(self): return LowPrecision(-self.value, self.fmt)
    def __pos__(self): return self

    def __pow__(self, exponent):
        if type(exponent) is not int or abs(exponent) > 1024:
            raise ValueError("Simulated powers require integer exponents of magnitude <= 1024")
        if not exponent:
            return LowPrecision(1, self.fmt)
        result = self
        for _ in range(abs(exponent) - 1):
            result = result * self
        return 1 / result if exponent < 0 else result

    def fma(self, multiplier, addend):
        multiplier = multiplier.value if isinstance(multiplier, LowPrecision) else self.fmt.quantize(multiplier)
        addend = addend.value if isinstance(addend, LowPrecision) else self.fmt.quantize(addend)
        return LowPrecision(self.value * multiplier + addend, self.fmt)


def certify_exhaustive_lowprec(name, target_expr, approx_fn_or_coeffs, domain,
                               dtype="bf16", *, fma=True, error_budget=None, ulp_budget=None):
    """Visit every finite encoding in the domain, including both signed zeros."""
    from eml_certify import compile_expr
    if dtype not in ("bf16", "fp16"):
        raise ValueError("Exhaustive audit requires bf16 or fp16")
    fmt = FLOAT_FORMATS[dtype]
    a, b = _domain(domain)
    if isinstance(approx_fn_or_coeffs, str):
        kernel = _expression(approx_fn_or_coeffs, fmt.quantize, fmt.quantize, fma)
    elif callable(approx_fn_or_coeffs):
        def kernel(x):
            y = approx_fn_or_coeffs(LowPrecision(x, fmt))
            if isinstance(y, LowPrecision):
                return y.value
            if isinstance(y, (int, Fraction)):
                return fmt.quantize(y)
            raise ValueError("Callable must return a simulated value or exact constant")
    else:
        kernel = _horner(_coeffs(approx_fn_or_coeffs, fmt), fmt.quantize, fma)
    target = compile_expr(target_expr)
    fraction_bits = fmt.p - 1
    exponent_mask = 2 * fmt.emax + 1
    max_abs = max_ulp = abs_lower = ulp_lower = Arb(0)
    count = 0
    worst = worst_ulp = None
    finite = True
    with flint.ctx.workprec(256):
        for bits in range(1 << 16):
            exponent = (bits & 0x7fff) >> fraction_bits
            if exponent == exponent_mask:
                continue
            significand = bits & ((1 << fraction_bits) - 1)
            if exponent:
                significand += 1 << fraction_bits
            x = math.ldexp(significand, max(fmt.emin, exponent - fmt.emax) - fraction_bits)
            if bits & 0x8000:
                x = -x
            if not a <= x <= b:
                continue
            count += 1
            truth = target(Arb(x))
            try:
                error = abs(_arb(kernel(Fraction(x))) - truth)
                if not error.is_finite():
                    raise ArithmeticError("Nonfinite target")
            except ArithmeticError:
                finite = False
                continue
            ulp_low = _arb(fmt.ulp(_fraction(abs(truth).abs_lower())))
            ulp_high = _arb(fmt.ulp(_fraction(abs(truth).abs_upper())))
            if worst is None or error.upper() > max_abs:
                max_abs, worst = error.upper(), x
            upper = (error / ulp_low).upper()
            if worst_ulp is None or upper > max_ulp:
                max_ulp, worst_ulp = upper, x
            abs_lower = max(abs_lower, error.abs_lower())
            ulp_lower = max(ulp_lower, (error / ulp_high).abs_lower())
        abs_bound = _out(max_abs) if finite else math.inf
        ulp_bound = _out(max_ulp) if finite else math.inf
        passed = finite and count > 0 and (error_budget is None or max_abs <= Arb(error_budget))
        passed_ulp = finite and count > 0 and (ulp_budget is None or max_ulp <= Arb(ulp_budget))
        return dict(name=name, dtype=dtype, domain=(a, b), prec_bits=256,
                    max_abs_err=abs_bound, max_ulp_err=ulp_bound,
                    max_abs_err_enclosure=[_out(abs_lower, False), abs_bound],
                    max_ulp_err_enclosure=[_out(ulp_lower, False), ulp_bound],
                    max_abs_err_arb=str(abs_lower.union(max_abs)) if finite else None,
                    max_ulp_err_arb=str(ulp_lower.union(max_ulp)) if finite else None,
                    max_abs_err_dyadic=[_dyadic(abs_lower), _dyadic(max_abs)] if finite and count else None,
                    max_ulp_err_dyadic=[_dyadic(ulp_lower), _dyadic(max_ulp)] if finite and count else None,
                    worst_x=worst, worst_ulp_x=worst_ulp, num_inputs_tested=count,
                    passed_budget=passed, passed_ulp_budget=passed_ulp,
                    epistemic_grade=f"EXHAUSTIVE_{dtype.upper()}_ARB_256B" if passed and passed_ulp
                    else "FAILED_CERTIFICATION")


def _kernel_type(name, dtype):
    if not re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", name):
        raise ValueError("Kernel name must be a C and Python identifier")
    if dtype not in ("exact", "fp32", "fp64"):
        raise ValueError("Code generation supports exact, fp32, and fp64")
    return ("float", "f") if dtype == "fp32" else ("double", "")


def _fit(target_expr, domain, degree):
    import numpy as np
    from eml_certify import compile_expr
    if degree < 0:
        raise ValueError("Degree must be nonnegative")
    a, b = domain
    nodes = (a + b) / 2 + (b - a) / 2 * np.cos(
        (np.arange(max(64, degree + 1)) + 0.5) * np.pi / max(64, degree + 1))
    target = compile_expr(target_expr)
    with flint.ctx.workprec(256):
        values = [float(target(Arb(float(x)).mid()).mid()) for x in nodes]
    fit = np.polynomial.Chebyshev.fit(nodes, values, degree, domain=domain)
    return fit.convert(kind=np.polynomial.Polynomial).coef.tolist()


def _triton_literal(value, suffix):
    fmt, width = (">f", 32) if suffix else (">d", 64)
    bits = int.from_bytes(struct.pack(fmt, value), "big")
    return f"tl.full((), {bits}, tl.uint{width}).to(tl.float{width}, bitcast=True)"


def _emit_horner(coefficients, suffix, triton=False, fused=True):
    literal = (lambda x: _triton_literal(x, suffix)) if triton else lambda x: x.hex() + suffix
    result = literal(coefficients[-1])
    fn = "tl.fma" if triton else "fma" + suffix
    for c in reversed(coefficients[:-1]):
        result = f"{fn}(x, {result}, {literal(c)})" if fused else f"(x * ({result}) + {literal(c)})"
    return result


def _triton_header(name, dtype):
    ty = "tl.float32" if dtype == "fp32" else "tl.float64"
    return (
        "import triton\nimport triton.language as tl\n"
        "from triton.language.extra.cuda import libdevice\n\n"
        f"@triton.jit\ndef {name}(X, Y, N, BLOCK: tl.constexpr):\n"
        "    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        f"    x = tl.load(X + i, i < N, other=0).to({ty})\n"
    )


def synthesize_piecewise_poly(name, target_expr, domain, num_segments=4, degree=4,
                              dtype="fp32", **options):
    """Fit and certify each interval independently, with shared segment boundaries."""
    ty, suffix = _kernel_type(name, dtype)
    a, b = _domain(domain)
    if num_segments < 1:
        raise ValueError("num_segments must be positive")
    fmt = FLOAT_FORMATS.get(dtype)
    bounds = [a] + [a + (b - a) * i / num_segments for i in range(1, num_segments)] + [b]
    if fmt:
        bounds[1:-1] = [float(fmt.quantize(x)) for x in bounds[1:-1]]
    segments = []
    c99 = ["#include <math.h>", f"static inline {ty} {name}({ty} x) {{"]
    triton = [_triton_header(name, dtype)]
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        _domain((lo, hi))
        coefficients = list(map(float, _coeffs(_fit(target_expr, (lo, hi), degree), fmt)))
        # Typed kernel inputs select segments by their exact represented value.
        cert = _continuum(name, target_expr, (lo, hi), dtype,
                          lambda c, r: _horner([c(v) for v in coefficients], r, True),
                          round_input=False, **options)
        segments.append(dict(domain=(lo, hi), coefficients=coefficients, certificate=cert))
        branch = f"if (x < {hi.hex()}{suffix}) " if i < num_segments - 1 else ""
        c99.append(f"    {branch}return {_emit_horner(coefficients, suffix, fused=bool(fmt))};")
        triton.append(f"    y{i} = {_emit_horner(coefficients, suffix, triton=True, fused=bool(fmt))}")
    triton.append(f"    y = y{num_segments - 1}")
    for i in reversed(range(num_segments - 1)):
        triton.append(f"    y = tl.where(x < {_triton_literal(bounds[i + 1], suffix)}, y{i}, y)")
    triton.append("    tl.store(Y + i, y, i < N)")
    maximum = max(s["certificate"]["max_abs_err_bound"] for s in segments)
    grade = ("CERTIFIED_ARB_256B" if all(
        s["certificate"]["epistemic_grade"] == "CERTIFIED_ARB_256B" for s in segments)
        else "FAILED_CERTIFICATION")
    return dict(name=name, dtype=dtype, domain=(a, b), segments=segments,
                max_abs_err_bound=maximum, epistemic_grade=grade,
                c99="\n".join(c99 + ["}", ""]), triton="\n".join(triton) + "\n")


def _exp_remez(radius, degree):
    """Numerical exchange fit. The subsequent Arb check supplies the error bound."""
    import numpy as np
    from numpy.polynomial import chebyshev as cheb
    if not 0 <= degree <= 8:
        raise ValueError("Range-reduced exp supports degrees 0 through 8")
    points = np.sort(np.cos(np.linspace(0, np.pi, degree + 2)))
    grid = np.linspace(-1, 1, 16385)
    signs = (-1.0) ** np.arange(degree + 2)
    for _ in range(12):
        matrix = np.column_stack((cheb.chebvander(points, degree), signs))
        coeffs = np.linalg.solve(matrix, np.exp(radius * points))[:-1]
        residual = np.exp(radius * grid) - cheb.chebval(grid, coeffs)
        slope = np.diff(residual)
        indices = np.r_[0, np.flatnonzero(slope[:-1] * slope[1:] < 0) + 1, len(grid) - 1]
        extrema = []
        for index in indices:
            if extrema and residual[index] * residual[extrema[-1]] > 0:
                if abs(residual[index]) > abs(residual[extrema[-1]]):
                    extrema[-1] = index
            else:
                extrema.append(index)
        if len(extrema) != len(points) or np.array_equal(points, grid[extrema]):
            break
        points = grid[extrema]
    return (cheb.cheb2poly(coeffs) / radius ** np.arange(degree + 1)).tolist()


def synthesize_range_reduced_exp(name="eml_fast_exp_f32", domain=(-20.0, 20.0),
                                degree=5, dtype="fp32"):
    """Certify Cody–Waite reduction, the rounded exp core, and normal scaling."""
    ty, suffix = _kernel_type(name, dtype)
    if dtype == "exact":
        raise ValueError("Range reduction requires fp32 or fp64")
    fmt = FLOAT_FORMATS[dtype]
    a, b = _domain(domain)
    if max(abs(a), abs(b)) > 700:
        raise ValueError("Range reduction is limited to |x| <= 700")
    with flint.ctx.workprec(256):
        ln2 = Arb(2).log()
        inv = float(fmt.quantize(_fraction((1 / ln2).mid())))
        # Clear low significand bits in the high term for a short split constant.
        split = Fraction(2) ** -(fmt.p - 12)
        hi = float(round(_fraction(ln2.mid()) / split) * split)
        lo = float(fmt.quantize(_fraction((ln2 - hi).mid())))
        x_max = Arb(max(abs(a), abs(b)))
        u, eta = _arb(fmt.u), _arb(fmt.eta)
        q_error = x_max * (abs(Arb(inv) - 1 / ln2) + abs(Arb(inv)) * u) + eta
        k_max = (x_max / ln2 + q_error + Arb("0.5")).upper()
        ideal_radius = (Arb("0.5") + q_error) * ln2
        first_error = u * (ideal_radius + k_max * abs(ln2 - hi)) + eta
        split_error = k_max * abs(ln2 - hi - lo)
        second_error = u * (ideal_radius + first_error + split_error) + eta
        reduction_error = first_error + split_error + second_error
        radius = _out(ideal_radius + reduction_error)
        coefficients = list(map(float, _coeffs(_exp_remez(_out(ln2 / 2), degree), fmt)))
        core = certify_float_horner(name, "exp(x)", coefficients, (-radius, radius),
                                    dtype, round_input=False, n_intervals=4096)
        if core["epistemic_grade"] != "CERTIFIED_ARB_256B":
            raise ArithmeticError("Could not certify the reduced polynomial")
        core_error = Arb(core["max_abs_err_bound"])
        relative = core_error * Arb(radius).exp() * reduction_error.exp() + reduction_error.expm1()
        low_output = Arb(a).exp() * (1 - relative)
        high_output = Arb(b).exp() * (1 + relative)
        if not (low_output >= _arb(Fraction(2) ** fmt.emin)
                and high_output <= _arb(fmt.max_finite)):
            raise ValueError("Domain must keep reconstructed outputs normal and finite")
        absolute = _out(Arb(b).exp() * relative)
        relative_bound = _out(relative)
    c99 = (
        f"#include <math.h>\nstatic inline {ty} {name}({ty} x) {{\n"
        f"    int k = (int)round{suffix}(x * {inv.hex()}{suffix});\n"
        f"    x = fma{suffix}(-({ty})k, {hi.hex()}{suffix}, x);\n"
        f"    x = fma{suffix}(-({ty})k, {lo.hex()}{suffix}, x);\n"
        f"    return ldexp{suffix}({_emit_horner(coefficients, suffix)}, k);\n}}\n"
    )
    triton = _triton_header(name, dtype) + (
        f"    k = libdevice.round(x * {_triton_literal(inv, suffix)})\n"
        f"    x = tl.fma(-k, {_triton_literal(hi, suffix)}, x)\n"
        f"    x = tl.fma(-k, {_triton_literal(lo, suffix)}, x)\n"
        f"    y = libdevice.ldexp({_emit_horner(coefficients, suffix, triton=True)}, k.to(tl.int32))\n"
        "    tl.store(Y + i, y, i < N)\n"
    )
    return dict(name=name, dtype=dtype, domain=(a, b), coefficients=coefficients,
                reduced_radius_bound=radius, reduction_error_bound=_out(reduction_error.upper()),
                core_certificate=core, max_abs_err_bound=absolute,
                max_relative_err_bound=relative_bound, epistemic_grade="CERTIFIED_ARB_256B",
                c99=c99, triton=triton)


def verify_c99_kernel(c99_code, fn_name, target_expr, domain, max_abs_err_bound,
                      dtype="fp64", n_samples=2048):
    """Compile and check endpoint, uniform-grid, and seeded random typed inputs."""
    from eml_certify import compile_expr
    if dtype not in ("fp32", "fp64") or n_samples < 2:
        raise ValueError("Provide fp32 or fp64 and at least two samples")
    if not math.isfinite(max_abs_err_bound) or max_abs_err_bound < 0:
        raise ValueError("The certified bound must be finite and nonnegative")
    ty, _ = _kernel_type(fn_name, dtype)
    fmt = FLOAT_FORMATS[dtype]
    a, b = _domain(domain)
    rng = random.Random(0)
    points = [a, b]
    points.extend(a + (b - a) * i / (n_samples - 1) for i in range(n_samples))
    points.extend(rng.uniform(a, b) for _ in range(n_samples))
    observed = 0.0
    with tempfile.TemporaryDirectory() as tmp, flint.ctx.workprec(256):
        source = Path(tmp) / "verify.c"
        binary = Path(tmp) / "verify.so"
        source.write_text(c99_code + f"\n{ty} eml_verify_call({ty} x) {{ return {fn_name}(x); }}\n")
        subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-shared",
                        "-fPIC", str(source), "-lm", "-o", str(binary)], check=True)
        kernel = ctypes.CDLL(str(binary)).eml_verify_call
        ctype = ctypes.c_float if dtype == "fp32" else ctypes.c_double
        kernel.argtypes = [ctype]
        kernel.restype = ctype
        target = compile_expr(target_expr)
        for point in points:
            x = float(fmt.quantize(point))
            x = _inward_sample(x, a, fmt, True)
            x = _inward_sample(x, b, fmt, False)
            if not a <= x <= b:
                raise ValueError("Could not select a typed sample inside the domain")
            y = kernel(x)
            error = abs(Arb(y) - target(Arb(x)))
            if not (math.isfinite(y) and error.is_finite() and error.upper() <= Arb(max_abs_err_bound)):
                raise AssertionError(f"{fn_name} at {x.hex()}: error {error} exceeds {max_abs_err_bound}")
            observed = max(observed, _out(error))
    return dict(epistemic_grade="BOUNDED_FINITE_CHECK", num_inputs_tested=len(points),
                max_observed_abs_err_upper_bound=observed)
