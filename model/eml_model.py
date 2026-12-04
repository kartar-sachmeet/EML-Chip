"""Bit-exact model of the EML unit: eml(x, y) = exp(x) - ln(y) on bfloat16 words.

eml together with the constant 1 generates every elementary function (e = eml(1, 1),
exp(x) = eml(x, 1), ln(x) = eml(1, eml(eml(1, x), 1)), ...), so a chip with this one
operation and a word fixed at 1.0 can evaluate any of them as a short program.

The hardware has no multiplier or iterative algorithm. Each function is a lookup table
built into the logic as fixed gates, much like the weights in the hardwired classifier:
  exp(x) = 2^n * 2^f  with x*log2(e) = n + f, and 2^f read from a 512-entry table
  ln(y)  = (E + log2(1.m)) * ln(2)  with log2(1.m) read from a 128-entry table
Then one floating-point subtraction gives exp(x) - ln(y), rounded to nearest even.

This file is the reference the RTL must match bit for bit. It works on integers only,
and each step mirrors one step in rtl/eml_unit.v. Subnormal inputs and results are
flushed to zero, and every NaN comes out as the canonical quiet NaN.
"""

from dataclasses import dataclass
import math

# bfloat16 layout: sign, 8 exponent bits, 7 mantissa bits.
MANTISSA_BITS = 7
EXPONENT_BIAS = 127
EXPONENT_ALL_ONES = 0xFF
CANONICAL_NAN = 0x7FC0
POSITIVE_INFINITY = 0x7F80
NEGATIVE_INFINITY = 0xFF80
POSITIVE_ZERO = 0x0000
ONE = 0x3F80

# exp path. |x| >= 2^7 overflows or underflows for any mantissa, so x fits a fixed-point
# number with 7 integer bits. 13 fraction bits keep x's quantisation far below the table step.
EXP_INPUT_OVERFLOW_EXPONENT = 7
EXP_INPUT_FRACTION_BITS = 13
EXP_INPUT_FIXED_BITS = 20
LOG2E_FRACTION_BITS = 15
LOG2E_CONSTANT = round(math.log2(math.e) * 2**LOG2E_FRACTION_BITS)
# x*log2(e) is rounded to this many fraction bits; that fraction indexes the 2^f table.
EXP_TABLE_INDEX_BITS = 9
EXP_TABLE_FRACTION_BITS = 11
EXP_PRODUCT_SHIFT = LOG2E_FRACTION_BITS + EXP_INPUT_FRACTION_BITS - EXP_TABLE_INDEX_BITS

# ln path. log2(1.m) is stored with 16 fraction bits so ln(y) for y near 1 keeps its
# relative precision; the smallest nonzero |log2(y)| is 2^-8-ish, about 370 in these units.
LOG_TABLE_FRACTION_BITS = 16
LN2_FRACTION_BITS = 16
LN2_CONSTANT = round(math.log(2) * 2**LN2_FRACTION_BITS)
LN_PRODUCT_FRACTION_BITS = LOG_TABLE_FRACTION_BITS + LN2_FRACTION_BITS
LN_PRODUCT_BITS = 39

# The subtractor works on significands with a leading one at bit 13, plus guard, round
# and sticky bits; that is 6 bits beyond bfloat16's 8, enough to absorb table error.
SIGNIFICAND_BITS = 14
EXTRA_ALIGNMENT_BITS = 3
EXTENDED_BITS = SIGNIFICAND_BITS + EXTRA_ALIGNMENT_BITS
RESULT_SIGNIFICAND_BITS = MANTISSA_BITS + 1
ROUNDED_AWAY_BITS = EXTENDED_BITS - RESULT_SIGNIFICAND_BITS
# Exponent given to a zero operand so it always sorts below any nonzero one (10-bit minimum).
ZERO_OPERAND_EXPONENT = -512


def exp2_table():
    """2^(i / 512) for i in [0, 512), as the 11 fraction bits after the leading one."""
    entries = 1 << EXP_TABLE_INDEX_BITS
    scale = 1 << EXP_TABLE_FRACTION_BITS
    return [round(2 ** (index / entries) * scale) - scale for index in range(entries)]


def log2_table():
    """log2(1 + m / 128) for every 7-bit mantissa m, with 16 fraction bits."""
    mantissas = 1 << MANTISSA_BITS
    scale = 1 << LOG_TABLE_FRACTION_BITS
    return [round(math.log2(1 + mantissa / mantissas) * scale) for mantissa in range(mantissas)]


EXP2_TABLE = exp2_table()
LOG2_TABLE = log2_table()


@dataclass(frozen=True)
class Operand:
    """A value entering the subtractor: (-1)^sign * significand * 2^(exponent - 13)."""

    is_nan: bool = False
    is_infinite: bool = False
    sign: int = 0
    exponent: int = ZERO_OPERAND_EXPONENT
    significand: int = 0  # 0 means the value is zero

    def negated(self):
        return Operand(self.is_nan, self.is_infinite, self.sign ^ 1, self.exponent, self.significand)


NAN_OPERAND = Operand(is_nan=True)
ZERO_OPERAND = Operand()
UNIT_OPERAND = Operand(exponent=0, significand=1 << (SIGNIFICAND_BITS - 1))


def infinite_operand(sign):
    return Operand(is_infinite=True, sign=sign)


def split(word):
    return word >> 15, (word >> MANTISSA_BITS) & EXPONENT_ALL_ONES, word & ((1 << MANTISSA_BITS) - 1)


def exponential(word):
    sign, exponent, mantissa = split(word)
    if exponent == EXPONENT_ALL_ONES:
        if mantissa:
            return NAN_OPERAND
        return ZERO_OPERAND if sign else infinite_operand(0)
    if exponent == 0:
        return UNIT_OPERAND
    unbiased = exponent - EXPONENT_BIAS
    if unbiased >= EXP_INPUT_OVERFLOW_EXPONENT:
        return ZERO_OPERAND if sign else infinite_operand(0)

    # |x| as fixed point. Shifting the significand to the top of the field and then right
    # keeps a single shifter; bits below the last fraction bit are dropped.
    significand = (1 << MANTISSA_BITS) | mantissa
    top_aligned = significand << (EXP_INPUT_FIXED_BITS - MANTISSA_BITS - 1)
    magnitude = top_aligned >> (EXP_INPUT_OVERFLOW_EXPONENT - 1 - unbiased)

    scaled = (magnitude * LOG2E_CONSTANT + (1 << (EXP_PRODUCT_SHIFT - 1))) >> EXP_PRODUCT_SHIFT
    power = -scaled if sign else scaled
    integer_part = power >> EXP_TABLE_INDEX_BITS
    table_index = power & ((1 << EXP_TABLE_INDEX_BITS) - 1)

    biased = integer_part + EXPONENT_BIAS
    if biased >= EXPONENT_ALL_ONES:
        return infinite_operand(0)
    if biased <= 0:
        return ZERO_OPERAND
    fraction = EXP2_TABLE[table_index]
    significand = ((1 << EXP_TABLE_FRACTION_BITS) | fraction) << (SIGNIFICAND_BITS - 1 - EXP_TABLE_FRACTION_BITS)
    return Operand(exponent=integer_part, significand=significand)


def logarithm(word):
    sign, exponent, mantissa = split(word)
    if exponent == EXPONENT_ALL_ONES:
        return NAN_OPERAND if mantissa or sign else infinite_operand(0)
    if exponent == 0:
        return infinite_operand(1)
    if sign:
        return NAN_OPERAND

    log2_value = ((exponent - EXPONENT_BIAS) << LOG_TABLE_FRACTION_BITS) + LOG2_TABLE[mantissa]
    if log2_value == 0:
        return ZERO_OPERAND
    magnitude = abs(log2_value) * LN2_CONSTANT
    assert magnitude < 1 << LN_PRODUCT_BITS
    leading_one = magnitude.bit_length() - 1
    significand = magnitude >> (leading_one - (SIGNIFICAND_BITS - 1))
    return Operand(
        sign=int(log2_value < 0),
        exponent=leading_one - LN_PRODUCT_FRACTION_BITS,
        significand=significand,
    )


def shift_right_sticky(value, distance):
    """Shift right, ORing every bit shifted out into the lowest remaining bit."""
    shifted = value >> distance
    lost_bits = value != shifted << distance
    return shifted | int(lost_bits)


def pack(sign, exponent, significand):
    biased = exponent + EXPONENT_BIAS
    if biased >= EXPONENT_ALL_ONES:
        return (sign << 15) | POSITIVE_INFINITY
    if biased <= 0:
        return sign << 15
    return (sign << 15) | (biased << MANTISSA_BITS) | (significand & ((1 << MANTISSA_BITS) - 1))


def add(first, second):
    """Round first + second to bfloat16. Both are finite; either may be zero."""
    first_is_larger = (first.exponent, first.significand) >= (second.exponent, second.significand)
    larger, smaller = (first, second) if first_is_larger else (second, first)

    extended_larger = larger.significand << EXTRA_ALIGNMENT_BITS
    # Distances past the whole extended width all leave just the sticky bit.
    distance = min(larger.exponent - smaller.exponent, EXTENDED_BITS + 1)
    aligned_smaller = shift_right_sticky(smaller.significand << EXTRA_ALIGNMENT_BITS, distance)
    if larger.sign == smaller.sign:
        total = extended_larger + aligned_smaller
    else:
        total = extended_larger - aligned_smaller
    if total == 0:
        return POSITIVE_ZERO

    exponent = larger.exponent
    if total >> EXTENDED_BITS:
        total = shift_right_sticky(total, 1)
        exponent += 1
    else:
        leading_zeros = EXTENDED_BITS - total.bit_length()
        total <<= leading_zeros
        exponent -= leading_zeros

    kept = total >> ROUNDED_AWAY_BITS
    round_bit = (total >> (ROUNDED_AWAY_BITS - 1)) & 1
    sticky = total & ((1 << (ROUNDED_AWAY_BITS - 1)) - 1) != 0
    if round_bit and (sticky or kept & 1):
        kept += 1
        if kept >> RESULT_SIGNIFICAND_BITS:
            kept >>= 1
            exponent += 1
    return pack(larger.sign, exponent, kept)


def eml(x_word, y_word):
    exp_x = exponential(x_word)
    ln_y = logarithm(y_word)
    if exp_x.is_nan or ln_y.is_nan:
        return CANONICAL_NAN
    if exp_x.is_infinite:
        return CANONICAL_NAN if ln_y.is_infinite and not ln_y.sign else POSITIVE_INFINITY
    if ln_y.is_infinite:
        return POSITIVE_INFINITY if ln_y.sign else NEGATIVE_INFINITY
    return add(exp_x, ln_y.negated())


# Conversions between Python floats and bfloat16 words, for programs and accuracy checks.

def to_bfloat16(value):
    """Round a float to the nearest bfloat16 word (ties to even), flushing subnormals."""
    if math.isnan(value):
        return CANONICAL_NAN
    if math.isinf(value):
        return POSITIVE_INFINITY if value > 0 else NEGATIVE_INFINITY
    sign = int(math.copysign(1, value) < 0)
    if value == 0:
        return sign << 15
    fraction, exponent = math.frexp(abs(value))  # abs(value) = fraction * 2^exponent, fraction in [0.5, 1)
    scaled = fraction * (1 << RESULT_SIGNIFICAND_BITS)
    significand = round(scaled)  # Python rounds half to even
    exponent -= 1
    if significand >> RESULT_SIGNIFICAND_BITS:
        significand >>= 1
        exponent += 1
    return pack(sign, exponent, significand)


def to_float(word):
    sign, exponent, mantissa = split(word)
    magnitude_sign = -1.0 if sign else 1.0
    if exponent == EXPONENT_ALL_ONES:
        return math.nan if mantissa else magnitude_sign * math.inf
    if exponent == 0:
        return magnitude_sign * 0.0
    significand = (1 << MANTISSA_BITS) | mantissa
    return magnitude_sign * math.ldexp(significand, exponent - EXPONENT_BIAS - MANTISSA_BITS)
