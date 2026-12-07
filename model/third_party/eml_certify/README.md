# Vendored `eml-certify` v1.1.0

Verbatim vendored copy of `eml_certify.py` and `fp_certification.py` from
`ExperimentEML` v1.1.0 (`EML-based Products/eml-certify/`, Author: Sachmeet Singh Bhatia, License: Apache-2.0).

Provides:
- `certify_exhaustive_lowprec(..., dtype="bf16"|"fp16")` — visits every representable
  finite 16-bit floating-point encoding in `[a, b]` against 256-bit `python-flint` Arb
  ground truth (`EXHAUSTIVE_BF16_ARB_256B`).
- `certify_float_expr(..., dtype="bf16"|"fp32"|"fp64")` — continuum 256-bit Arb rounding
  and ULP enclosure (`CERTIFIED_ARB_256B`).
- `synthesize_piecewise_poly(...)` and `synthesize_range_reduced_exp(...)` — certified
  Chebyshev piecewise polynomials and Cody–Waite range-reduced `exp`.

Requires `python-flint>=0.9` and `numpy>=1.24`.
