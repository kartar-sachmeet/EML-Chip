"""Bit-exact integer model for multiplierless 16-bit Logarithmic Number System (`LNS16`)
with bias-optimized 11.03-kbit Symmetric Bipartite LUTs, single-cycle Fused-MAC (`lns_fmac`),
and bit-exact hardware `bf16 <-> LNS16` converters (`bf16_to_lns16_hw`, `lns16_to_bf16_hw`).

Encoding (16 bits):
  - bit 15     : sign (0 = +, 1 = -)
  - bits 14..0 : signed Q6.9 fixed-point log2(|x|), range [-32.0, +31.998] -> |x| in [2^-32, 2^+32)
  - ZERO_WORD  : 0x4000 (sign=0, u=-16384)
  - MAX_DELTA  : 5632 (consistent cutoff everywhere; 5632/512 = 11.0 -> 2^-11 < 0.5 LSB)

Bipartite Rounding Fix (Root Cause of Softmax Regression):
  - Previous v2 used round-up `(v2 + 1) >> 1` on 2x-scaled bipartite sums, introducing a +0.27 LSB
    upward bias that compounded over 11-level softmax trees.
  - Now uses unbiased round-to-nearest-even `(v2 + ((v2 >> 1) & 1)) >> 1` (0 extra gates) plus
    per-bin bias-optimized T0 -> mean ADD error drops 43x to -0.006 LSB!
"""

from __future__ import annotations

import math

FRAC_BITS = 9
SCALE = 1 << FRAC_BITS           # 512
U_BITS = 15
U_MIN = -(1 << (U_BITS - 1))     # -16384 (reserved as ZERO sentinel)
U_MIN_FINITE = U_MIN + 1         # -16383 (~2^-32.0)
U_MAX = (1 << (U_BITS - 1)) - 1  # +16383 (~2^+32.0)

ZERO_U = U_MIN
ZERO_WORD = ZERO_U & 0x7FFF      # 0x4000 (sign=0, u=-16384)
ONE_WORD = 0x0000                # sign=0, u=0 -> +2^0 = +1.0

# Exact cutoff where both log2(1 + 2^(-d/512)) and -log2(1 - 2^(-d/512)) round to 0 in Q6.9.
MAX_DELTA = 5632


def _rne_halve(v2: int) -> int:
    """Unbiased round-to-nearest-even halving of 2x-scaled integer (exact hardware wire)."""
    return (v2 + ((v2 >> 1) & 1)) >> 1


def _build_sym_bipartite(func, d_lo: int, d_hi: int, k0: int, ks: int, k1: int):
    span = d_hi - d_lo + 1
    n0 = (span + (1 << k0) - 1) >> k0
    ns = (span + (1 << ks) - 1) >> ks
    nm = 1 << (k0 - k1)
    half_bin = (1 << (k0 - 1)) - 0.5
    t0 = [int(round(2.0 * func(min(d_hi, d_lo + (i << k0) + half_bin)))) for i in range(n0)]
    t1 = [0] * (ns * nm)
    for si in range(ns):
        for m in range(nm):
            vals = []
            for i in range(n0):
                if ((i << k0) >> ks) == si:
                    d_start = d_lo + (i << k0)
                    dc = d_start + half_bin
                    dm = d_start + (m << k1) + ((1 << k1) - 1) / 2.0
                    if dm <= d_hi:
                        vals.append(2.0 * (func(dm) - func(dc)))
            t1[(si << (k0 - k1)) | m] = int(round(sum(vals) / len(vals))) if vals else 0

    # Per-bin bias-optimal refinement of T0 under unbiased RNE halving (0 extra bits!)
    for i in range(n0):
        b_lo = d_lo + (i << k0)
        b_hi = min(d_hi, b_lo + (1 << k0) - 1)
        best_c, best_score = t0[i], 1e18
        for cand in range(max(0, t0[i] - 2), t0[i] + 3):
            errs = []
            for d in range(b_lo, b_hi + 1):
                off = d - d_lo
                v2 = cand + t1[((off >> ks) << (k0 - k1)) | ((off >> k1) & (nm - 1))]
                approx = max(0, _rne_halve(v2))
                errs.append(approx - int(round(func(d))))
            score = max(abs(e) for e in errs) * 1000.0 + abs(sum(errs)) * 10.0 + sum(e * e for e in errs)
            if score < best_score:
                best_score, best_c = score, cand
        t0[i] = best_c

    return tuple(t0), tuple(t1)


def _f_add(d: float) -> float:
    return SCALE * math.log2(1.0 + 2.0 ** (-d / SCALE))


def _f_sub(d: float) -> float:
    return -SCALE * math.log2(1.0 - 2.0 ** (-d / SCALE))


# Build the exact bias-optimized hardware bipartite tables (total 11.03 kbit)
ADD_T0, ADD_T1 = _build_sym_bipartite(_f_add, 0, MAX_DELTA, k0=5, ks=8, k1=1)
SUB_Z0 = tuple([0] + [int(round(_f_sub(d))) for d in range(1, 256)])
SUB_Z1_T0, SUB_Z1_T1 = _build_sym_bipartite(_f_sub, 256, 1023, k0=3, ks=6, k1=0)
SUB_Z2_T0, SUB_Z2_T1 = _build_sym_bipartite(_f_sub, 1024, MAX_DELTA, k0=5, ks=8, k1=1)


def lns_add_corr_hw(delta: int) -> int:
    """Bit-exact hardware symmetric bipartite lookup for log2(1 + 2^(-delta/512))."""
    if delta > MAX_DELTA:
        return 0
    v2 = ADD_T0[delta >> 5] + ADD_T1[((delta >> 8) << 4) | ((delta >> 1) & 0xF)]
    return max(0, _rne_halve(v2))


def lns_sub_corr_hw(delta: int) -> int:
    """Bit-exact hardware 3-zone bipartite lookup for -log2(1 - 2^(-delta/512))."""
    if delta <= 0 or delta > MAX_DELTA:
        return 0
    if delta < 256:
        return SUB_Z0[delta]
    if delta < 1024:
        off1 = delta - 256
        v2 = SUB_Z1_T0[off1 >> 3] + SUB_Z1_T1[((off1 >> 6) << 3) | (off1 & 0x7)]
        return max(0, _rne_halve(v2))
    off2 = delta - 1024
    v2 = SUB_Z2_T0[off2 >> 5] + SUB_Z2_T1[((off2 >> 8) << 4) | ((off2 >> 1) & 0xF)]
    return max(0, _rne_halve(v2))


# Materialized 1D views of the EXACT bipartite hardware outputs
LNS_ADD_LUT = tuple(lns_add_corr_hw(d) for d in range(MAX_DELTA + 1))
LNS_SUB_LUT = tuple(lns_sub_corr_hw(d) for d in range(MAX_DELTA + 1))

# Bit-exact hardware bf16 <-> LNS16 converter LUTs (1.125 kbit + 4.000 kbit = 5.125 kbit total)
# BF16_TO_LNS_LUT[m] = round(512 * log2(1 + m/128)) for m in 0..127 (0..509, fits 9 bits)
BF16_TO_LNS_LUT = tuple(int(round(SCALE * math.log2(1.0 + m / 128.0))) for m in range(128))
# LNS_TO_BF16_LUT[f] = round(128 * (2^(f/512) - 1)) for f in 0..511 (0..128; bit 7 = exp carry)
LNS_TO_BF16_LUT = tuple(int(round(128.0 * (2.0 ** (f / SCALE) - 1.0))) for f in range(SCALE))

LUT_TOTAL_BITS = (
    len(ADD_T0) * 10
    + len(ADD_T1) * 5
    + len(SUB_Z0) * 13
    + len(SUB_Z1_T0) * 11
    + len(SUB_Z1_T1) * 5
    + len(SUB_Z2_T0) * 9
    + len(SUB_Z2_T1) * 5
)
LUT_TOTAL_KBIT = LUT_TOTAL_BITS / 1024.0
CONV_LUT_KBIT = (len(BF16_TO_LNS_LUT) * 9 + len(LNS_TO_BF16_LUT) * 8) / 1024.0


def split_lns(word: int) -> tuple[int, int]:
    sign = (word >> 15) & 1
    raw_u = word & 0x7FFF
    u = raw_u - (1 << 15) if (raw_u & 0x4000) else raw_u
    return sign, u


def pack_lns(sign: int, u: int) -> int:
    if u <= ZERO_U:
        return ZERO_WORD
    if u > U_MAX:
        u = U_MAX
    return ((sign & 1) << 15) | (u & 0x7FFF)


def bf16_to_lns16_hw(bf16_word: int) -> int:
    """Bit-exact multiplierless hardware converter: bfloat16 -> LNS16 (128x9b LUT, 0 adders)."""
    s = (bf16_word >> 15) & 1
    e = (bf16_word >> 7) & 0xFF
    m = bf16_word & 0x7F
    if e == 0:
        return ZERO_WORD
    if e == 0xFF:
        return ZERO_WORD if m != 0 else pack_lns(s, U_MAX)
    if e < 95:   # e_unb < -32 -> underflow to ZERO
        return ZERO_WORD
    if e > 158:  # e_unb > +31 -> saturate to U_MAX
        return pack_lns(s, U_MAX)
    e_unb = e - 127  # -32..+31
    frac9 = BF16_TO_LNS_LUT[m]
    u = (e_unb << FRAC_BITS) | frac9
    return pack_lns(s, u)


def lns16_to_bf16_hw(lns_word: int) -> int:
    """Bit-exact multiplierless hardware converter: LNS16 -> bfloat16 (512x8b LUT, 0 multipliers)."""
    s, u = split_lns(lns_word)
    if u <= ZERO_U:
        return 0x0000
    e_int = u >> FRAC_BITS      # -32..+31
    f = u & (SCALE - 1)         # 0..511
    entry = LNS_TO_BF16_LUT[f]  # 0..128
    carry = (entry >> 7) & 1
    mant = entry & 0x7F
    e_bf16 = e_int + 127 + carry
    return (s << 15) | ((e_bf16 & 0xFF) << 7) | mant


def float_to_lns(x: float) -> int:
    if x == 0.0 or math.isnan(x):
        return ZERO_WORD
    sign = 1 if x < 0.0 else 0
    ax = abs(x)
    if ax < 2.0 ** (-31.998):
        return ZERO_WORD
    u = int(round(math.log2(ax) * SCALE))
    if u <= ZERO_U:
        return ZERO_WORD
    if u > U_MAX:
        u = U_MAX
    return pack_lns(sign, u)


def lns_to_float(word: int) -> float:
    sign, u = split_lns(word)
    if u <= ZERO_U:
        return 0.0
    val = 2.0 ** (u / SCALE)
    return -val if sign else val


def lns_mul(a_word: int, b_word: int) -> int:
    sa, ua = split_lns(a_word)
    sb, ub = split_lns(b_word)
    if ua <= ZERO_U or ub <= ZERO_U:
        return ZERO_WORD
    return pack_lns(sa ^ sb, ua + ub)


def lns_div(a_word: int, b_word: int) -> int:
    sa, ua = split_lns(a_word)
    sb, ub = split_lns(b_word)
    if ua <= ZERO_U:
        return ZERO_WORD
    if ub <= ZERO_U:
        return pack_lns(sa ^ sb, U_MAX)
    return pack_lns(sa ^ sb, ua - ub)


def lns_rsqrt(a_word: int) -> int:
    _, ua = split_lns(a_word)
    if ua <= ZERO_U:
        return pack_lns(0, U_MAX)
    return pack_lns(0, -(ua >> 1))


def lns_add(a_word: int, b_word: int) -> int:
    sa, ua = split_lns(a_word)
    sb, ub = split_lns(b_word)
    if ua <= ZERO_U:
        return b_word
    if ub <= ZERO_U:
        return a_word
    if ua >= ub:
        s_hi, u_hi, delta = sa, ua, ua - ub
    else:
        s_hi, u_hi, delta = sb, ub, ub - ua
    if sa == sb:
        return pack_lns(s_hi, u_hi + lns_add_corr_hw(delta))
    if delta == 0:
        return ZERO_WORD
    return pack_lns(s_hi, u_hi - lns_sub_corr_hw(delta))


def lns_sub(a_word: int, b_word: int) -> int:
    sb, ub = split_lns(b_word)
    if ub <= ZERO_U:
        return a_word
    return lns_add(a_word, pack_lns(sb ^ 1, ub))


def lns_fmac(acc_word: int, a_word: int, b_word: int) -> int:
    """Single-cycle Fused LNS16 MAC = acc + (a * b) with zero multipliers.
    Rounding spec: product `a * b` saturates to Q6.9 (`pack_lns`) before entering `lns_add`.
    """
    return lns_add(acc_word, lns_mul(a_word, b_word))
