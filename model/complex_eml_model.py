"""Bit-exact model of the complex EML unit: eml(a, b) = exp(a) - Log(b), principal branch.

Each complex value is two "e11m23" floats (real, imaginary): sign, 11 exponent bits (bias
1023, the range of a double), 23 mantissa bits (the 24-bit significand of fp32); 35 bits, one
36-bit block-RAM word per part. 16-bit significands let a transformer block from the EML
experiment drift by 2e-2; 24-bit keeps it within 1e-4 (model/precision_sweep.py). The exponent
must be a double's: the experiment's total (zero-safe) gadgets pass through values up to
2^1003, and with fp32's 8-bit exponent 3 of 8 transformer-block inputs overflow to wrong
results or NaN.

Every function comes from quadratic-interpolated tables, which live in block RAM on an FPGA,
plus multipliers. Multipliers, not RAM, bound how many lanes fit (docs/architecture.md), so
the design spends table space to save multipliers:

  exp(ar)        2^(ar * log2 e): 2^n shifts the exponent, 2^f from a table
  cos, sin(ai)   |ai| / 2pi in quarter turns, quarter wave: sin(pi/2 p) = p * S(p), and
                 cos(pi/2 p) = sin(pi/2 (1 - p))
  ln|b|          |b|^2 = re^2 + im^2 summed exactly (two squarers, one wide adder), written as
                 2^e (1 + x) with x in [-1/4, 1/2); ln|b| = (e ln 2 + x G(x)) / 2, G(x) = ln(1 + x) / x
  arg b          r * A(r) with r = smaller / larger part, A(r) = atan(r) / r, folded into the right octant

Where a function vanishes (ln at 1, atan and sin at 0) the table holds f(x)/x, which is smooth
and near 1, and the multiplication by x restores the value. That keeps relative accuracy near
the zero without a separate small-argument path. Only angles below 2^-15, where cos = 1 and
sin = ai to well below the result's rounding, skip the tables.

Each multiply has the operand widths the hardware builds: the constants log2 e and 1/2pi
multiply the 24-bit significand exactly, and every wide product is 30 x 30 bits.

Each table segment is the quadratic through the segment's ends and midpoint, so values at
segment ends, such as ln 1 = 0 and sin(pi/2) = 1, are exact.

The branch follows the experiment's evaluator: arg is in (-pi, pi], and the negative real
axis gives +pi whatever the sign of a zero imaginary part. Log(0) = -inf; subnormals flush
to zero; every NaN result is the canonical quiet NaN.

All arithmetic is on integers, so the RTL can match it bit for bit.
"""

from dataclasses import dataclass
import math

# ------------------------------------------------------------------ e11m23 parts
MANTISSA_BITS = 23
SIGNIFICAND_BITS = MANTISSA_BITS + 1
EXPONENT_BITS = 11
EXPONENT_BIAS = (1 << (EXPONENT_BITS - 1)) - 1
EXPONENT_ALL_ONES = (1 << EXPONENT_BITS) - 1
PART_BITS = 1 + EXPONENT_BITS + MANTISSA_BITS
SIGN_SHIFT = PART_BITS - 1
MANTISSA_MASK = (1 << MANTISSA_BITS) - 1
POSITIVE_INFINITY = EXPONENT_ALL_ONES << MANTISSA_BITS
NEGATIVE_INFINITY = (1 << SIGN_SHIFT) | POSITIVE_INFINITY
CANONICAL_NAN = POSITIVE_INFINITY | (1 << (MANTISSA_BITS - 1))
ONE = EXPONENT_BIAS << MANTISSA_BITS

# ------------------------------------------------------------------ internal precision
# Intermediate floats carry WIDE_BITS-bit significands, a few bits beyond the result, so table
# and truncation errors stay well below the final rounding. Their products set the width of
# the two exp(a) * (cos, sin) multipliers.
WIDE_BITS = 30
GUARD_BITS = 3
EXTENDED_BITS = WIDE_BITS + GUARD_BITS
ROUNDED_AWAY_BITS = EXTENDED_BITS - SIGNIFICAND_BITS
ZERO_EXPONENT = -(1 << 16)  # below any product of two finite exponents

# Table values are fixed point with this many fraction bits; every tabulated function lies
# in [1/4, 2), so this is 32-33 significant bits.
TABLE_VALUE_BITS = 34
# Only this many bits below the segment index take part in interpolation.
INTERPOLATION_FRACTION_BITS = 24

# exp(ar): the significand times log2(e), exactly, then shifted by ar's exponent.
EXP_OVERFLOW_EXPONENT = 10  # |ar| >= 2^10 always overflows or underflows
LOG2E_FRACTION_BITS = 46  # |ar| log2 e reaches 1477, so the constant needs ~2^-46 relative error
LOG2E = round(math.log2(math.e) * 2**LOG2E_FRACTION_BITS)
POWER_FRACTION_BITS = 34
EXP2_INDEX_BITS = 8

# cos and sin(ai): the significand times 1/(2 pi), exactly, gives turns of |ai|.
TRIG_MAX_EXPONENT = 15  # |ai| >= 2^16 has no meaningful phase at 24 bits; gives NaN
TRIG_TINY_EXPONENT = -16  # |ai| < 2^-15: 1 - cos and ai - sin are below 2^-31 relative
INV_2PI_FRACTION_BITS = 56  # turns of ai up to 2^16 stay exact to 2^-39
INV_2PI = round(2**INV_2PI_FRACTION_BITS / (2 * math.pi))
# Position within the quarter turn, fixed point. 62 bits keep the product's bits down to
# |ai| = 2^-15, so sin near 0 and cos near pi/2 keep their relative accuracy.
QUARTER_POSITION_BITS = 62
QUARTER_TURN_SHIFT = MANTISSA_BITS + INV_2PI_FRACTION_BITS - 2 - QUARTER_POSITION_BITS  # at exponent 0
QUADRANT_MASK = 3
SINE_POSITION_BITS = 36  # table position; S is smooth, so these bits are plenty
SINE_INDEX_BITS = 9

# Log(b): composite angles and ln|b| with a nonzero exponent term are summed in fixed point
# this wide. Such sums are at least 0.14 and at most 710 (k ln 2 / 2 with k < 2^12), so 48
# bits hold them, and the constants, to below 2^-44 relative.
LOG_FRACTION_BITS = 48
HALF_LN2 = round(math.log(2) / 2 * 2**LOG_FRACTION_BITS)
PI = round(math.pi * 2**LOG_FRACTION_BITS)
HALF_PI = round(math.pi / 2 * 2**LOG_FRACTION_BITS)
LOG_INDEX_BITS = 9
RECIPROCAL_INDEX_BITS = 8
ATAN_INDEX_BITS = 9
RATIO_FRACTION_BITS = 34  # table position for r
# |b|^2 relative to the larger part's 2^(2u): the larger significand squared has 2 * MANTISSA_BITS
# fraction bits; the extra bits keep the smaller part's square when it is far below, so
# |b|^2 - 1 is resolved down to 2^-78.
SQUARE_FRACTION_BITS = 2 * MANTISSA_BITS + 32
LOG_POSITION_BITS = SIGNIFICAND_BITS  # position of x + 1/2 in the log table


# ------------------------------------------------------------------ quadratic tables

@dataclass(frozen=True)
class QuadraticTable:
    """f on [domain_start, domain_start + domain_width] in 2^index_bits segments.

    A segment holds (c0, c1, c2) so that f(start + d * width) = c0 + c1 d + c2 d^2 for d in
    [0, 1], all scaled by 2^TABLE_VALUE_BITS. The quadratic passes through the segment's
    two ends and its midpoint."""

    index_bits: int
    segments: tuple

    @classmethod
    def build(cls, function, index_bits, domain_start=0.0, domain_width=1.0):
        count = 1 << index_bits
        scale = 1 << TABLE_VALUE_BITS

        def sample(half_steps):
            return round(function(domain_start + domain_width * half_steps / (2 * count)) * scale)

        segments = []
        for index in range(count):
            start, middle, end = sample(2 * index), sample(2 * index + 1), sample(2 * index + 2)
            square = 2 * (start - 2 * middle + end)
            segments.append((start, end - start - square, square))
        return cls(index_bits, tuple(segments))

    def evaluate(self, position, position_bits):
        """f at position / 2^position_bits of the domain; position may equal the full domain."""
        remainder_bits = position_bits - self.index_bits
        index = position >> remainder_bits
        if index == len(self.segments):
            start, linear, square = self.segments[-1]
            return start + linear + square
        dropped_bits = max(0, remainder_bits - INTERPOLATION_FRACTION_BITS)
        fraction_bits = remainder_bits - dropped_bits
        fraction = (position & ((1 << remainder_bits) - 1)) >> dropped_bits
        start, linear, square = self.segments[index]
        slope = linear + ((square * fraction) >> fraction_bits)
        return start + ((slope * fraction + (1 << (fraction_bits - 1))) >> fraction_bits)


def ratio_over_argument(function, limit_at_zero):
    """x -> f(x) / x, continuous through x = 0."""
    return lambda x: limit_at_zero if x == 0 else function(x) / x


EXP2_TABLE = QuadraticTable.build(lambda f: 2**f, EXP2_INDEX_BITS)
# sin(pi/2 p) / p on p in [0, 1]: quarter turns.
SINE_TABLE = QuadraticTable.build(ratio_over_argument(lambda p: math.sin(math.pi / 2 * p), math.pi / 2),
                                  SINE_INDEX_BITS)
# ln(1 + x) / x on x in [-1/2, 1/2); the re-centred x only reaches [-1/4, 1/2).
LOG_TABLE = QuadraticTable.build(ratio_over_argument(math.log1p, 1.0), LOG_INDEX_BITS, -0.5)
# 1 / m on m in [1, 2]; gives r = smaller / larger.
RECIPROCAL_TABLE = QuadraticTable.build(lambda m: 1 / m, RECIPROCAL_INDEX_BITS, 1.0)
# atan(r) / r on r in [0, 1].
ATAN_TABLE = QuadraticTable.build(ratio_over_argument(math.atan, 1.0), ATAN_INDEX_BITS)

TABLES = {"exp2": EXP2_TABLE, "sine": SINE_TABLE, "log": LOG_TABLE, "reciprocal": RECIPROCAL_TABLE,
          "atan": ATAN_TABLE}


# ------------------------------------------------------------------ wide floats

@dataclass(frozen=True)
class Wide:
    """(-1)^sign * significand * 2^(exponent - WIDE_BITS + 1); significand 0 means zero."""

    sign: int = 0
    exponent: int = ZERO_EXPONENT
    significand: int = 0
    is_infinite: bool = False
    is_nan: bool = False

    def negated(self):
        return Wide(self.sign ^ 1, self.exponent, self.significand, self.is_infinite, self.is_nan)

    @property
    def is_zero(self):
        return not (self.is_infinite or self.is_nan) and self.significand == 0


WIDE_ZERO = Wide()
WIDE_ONE = Wide(exponent=0, significand=1 << (WIDE_BITS - 1))
WIDE_NAN = Wide(is_nan=True)


def wide_infinity(sign):
    return Wide(sign=sign, is_infinite=True)


def wide_from_fixed(value, fraction_bits):
    """A signed fixed-point integer as a wide float, truncating bits past the significand."""
    if value == 0:
        return WIDE_ZERO
    magnitude = abs(value)
    leading_one = magnitude.bit_length() - 1
    if leading_one >= WIDE_BITS - 1:
        significand = magnitude >> (leading_one - (WIDE_BITS - 1))
    else:
        significand = magnitude << ((WIDE_BITS - 1) - leading_one)
    return Wide(int(value < 0), leading_one - fraction_bits, significand)


def fixed_from_wide(value, fraction_bits):
    """A wide float in signed fixed point, truncated toward zero."""
    if value.is_zero:
        return 0
    shift = value.exponent - (WIDE_BITS - 1) + fraction_bits
    magnitude = value.significand << shift if shift >= 0 else value.significand >> -shift
    return -magnitude if value.sign else magnitude


def wide_multiply(first, second):
    """Product, truncated to WIDE_BITS. Infinity times zero gives zero (see exp(+inf + 0i))."""
    sign = first.sign ^ second.sign
    if first.is_nan or second.is_nan:
        return WIDE_NAN
    if first.is_zero or second.is_zero:
        return Wide(sign=sign)
    if first.is_infinite or second.is_infinite:
        return wide_infinity(sign)
    product = first.significand * second.significand
    exponent = first.exponent + second.exponent
    if product >> (2 * WIDE_BITS - 1):
        return Wide(sign, exponent + 1, product >> WIDE_BITS)
    return Wide(sign, exponent, product >> (WIDE_BITS - 1))


def round_shift_right(value, distance):
    """value / 2^distance rounded to nearest, halves up; distance >= 1."""
    return (value + (1 << (distance - 1))) >> distance


def shift_right_sticky(value, distance):
    shifted = value >> distance
    return shifted | int(value != shifted << distance)


def pack(sign, exponent, significand):
    biased = exponent + EXPONENT_BIAS
    if biased >= EXPONENT_ALL_ONES:
        return (sign << SIGN_SHIFT) | POSITIVE_INFINITY
    if biased <= 0:
        return sign << SIGN_SHIFT
    return (sign << SIGN_SHIFT) | (biased << MANTISSA_BITS) | (significand & MANTISSA_MASK)


def round_sum(first, second):
    """first + second rounded to a part (nearest even)."""
    if first.is_nan or second.is_nan:
        return CANONICAL_NAN
    if first.is_infinite and second.is_infinite:
        return CANONICAL_NAN if first.sign != second.sign else (first.sign << SIGN_SHIFT) | POSITIVE_INFINITY
    if first.is_infinite or second.is_infinite:
        infinite = first if first.is_infinite else second
        return (infinite.sign << SIGN_SHIFT) | POSITIVE_INFINITY

    first_is_larger = (first.exponent, first.significand) >= (second.exponent, second.significand)
    larger, smaller = (first, second) if first_is_larger else (second, first)
    distance = min(larger.exponent - smaller.exponent, EXTENDED_BITS + 1)
    aligned = shift_right_sticky(smaller.significand << GUARD_BITS, distance)
    extended = larger.significand << GUARD_BITS
    total = extended + aligned if larger.sign == smaller.sign else extended - aligned
    if total == 0:
        return 0  # exact cancellation gives +0, as IEEE round-to-nearest does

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
        if kept >> SIGNIFICAND_BITS:
            kept >>= 1
            exponent += 1
    return pack(larger.sign, exponent, kept)


# ------------------------------------------------------------------ part decoding

@dataclass(frozen=True)
class Part:
    sign: int
    exponent: int  # biased
    mantissa: int

    @property
    def is_zero(self):
        return self.exponent == 0

    @property
    def is_special(self):
        return self.exponent == EXPONENT_ALL_ONES

    @property
    def is_nan(self):
        return self.is_special and self.mantissa != 0

    @property
    def is_infinite(self):
        return self.is_special and self.mantissa == 0

    @property
    def unbiased(self):
        return self.exponent - EXPONENT_BIAS

    @property
    def significand(self):
        return (1 << MANTISSA_BITS) | self.mantissa

    @property
    def magnitude_key(self):
        """Orders magnitudes; zeros (subnormals flushed) and infinities included."""
        return (self.exponent, 0 if self.is_zero else self.mantissa)

    def wide(self):
        if self.is_nan:
            return WIDE_NAN
        if self.is_infinite:
            return wide_infinity(self.sign)
        if self.is_zero:
            return Wide(sign=self.sign)
        return Wide(self.sign, self.unbiased, self.significand << (WIDE_BITS - SIGNIFICAND_BITS))


def split(word):
    return Part(word >> SIGN_SHIFT, (word >> MANTISSA_BITS) & EXPONENT_ALL_ONES, word & MANTISSA_MASK)


# ------------------------------------------------------------------ exp(a)

def exp_magnitude(real):
    """e^ar as a wide float."""
    if real.is_nan:
        return WIDE_NAN
    if real.is_infinite or real.unbiased >= EXP_OVERFLOW_EXPONENT:
        return WIDE_ZERO if real.sign else wide_infinity(0)
    if real.is_zero:
        return WIDE_ONE
    shift = MANTISSA_BITS + LOG2E_FRACTION_BITS - POWER_FRACTION_BITS - real.unbiased
    scaled = round_shift_right(real.significand * LOG2E, shift)
    power = -scaled if real.sign else scaled
    integer_part = power >> POWER_FRACTION_BITS
    fraction = power & ((1 << POWER_FRACTION_BITS) - 1)
    biased = integer_part + EXPONENT_BIAS
    if biased >= EXPONENT_ALL_ONES:
        return wide_infinity(0)
    if biased <= 0:
        return WIDE_ZERO
    power_of_two = wide_from_fixed(EXP2_TABLE.evaluate(fraction, POWER_FRACTION_BITS), TABLE_VALUE_BITS)
    return Wide(0, integer_part + power_of_two.exponent, power_of_two.significand)


def quarter_sine(position):
    """sin(pi/2 p) = p S(p) for p = position / 2^QUARTER_POSITION_BITS in [0, 1]."""
    table_position = position >> (QUARTER_POSITION_BITS - SINE_POSITION_BITS)
    factor = wide_from_fixed(SINE_TABLE.evaluate(table_position, SINE_POSITION_BITS), TABLE_VALUE_BITS)
    return wide_multiply(wide_from_fixed(position, QUARTER_POSITION_BITS), factor)


def cos_sin(imaginary):
    if imaginary.is_special or imaginary.unbiased > TRIG_MAX_EXPONENT:
        return WIDE_NAN, WIDE_NAN
    if imaginary.is_zero:
        return WIDE_ONE, WIDE_ZERO
    if imaginary.unbiased <= TRIG_TINY_EXPONENT:
        return WIDE_ONE, imaginary.wide()
    # |ai| / (pi/2) with QUARTER_POSITION_BITS fraction bits; whole turns above the quadrant drop.
    quarter_turns = (imaginary.significand * INV_2PI) >> (QUARTER_TURN_SHIFT - imaginary.unbiased)
    quadrant = (quarter_turns >> QUARTER_POSITION_BITS) & QUADRANT_MASK
    position = quarter_turns & ((1 << QUARTER_POSITION_BITS) - 1)
    rising = quarter_sine(position)
    falling = quarter_sine((1 << QUARTER_POSITION_BITS) - position)
    sine, cosine = [(rising, falling), (falling, rising.negated()),
                    (rising.negated(), falling.negated()), (falling.negated(), rising)][quadrant]
    return cosine, sine.negated() if imaginary.sign else sine


def exponential(real_word, imaginary_word):
    real, imaginary = split(real_word), split(imaginary_word)
    magnitude = exp_magnitude(real)
    if magnitude.is_zero and not imaginary.is_nan:
        return WIDE_ZERO, WIDE_ZERO
    cosine, sine = cos_sin(imaginary)
    return wide_multiply(magnitude, cosine), wide_multiply(magnitude, sine)


# ------------------------------------------------------------------ Log(b)

def squared_magnitude(larger, smaller):
    """|b|^2 / 2^(2u) with SQUARE_FRACTION_BITS, u the larger part's exponent; in [1, 8)."""
    extra_bits = SQUARE_FRACTION_BITS - 2 * MANTISSA_BITS
    total = larger.significand ** 2 << extra_bits
    if not smaller.is_zero:
        total += (smaller.significand ** 2 << extra_bits) >> (2 * (larger.unbiased - smaller.unbiased))
    return total


def log_magnitude(larger, smaller):
    """ln|b| = (k ln 2 + x G(x)) / 2 for |b|^2 = 2^k (1 + x), x in [-1/4, 1/2)."""
    square = squared_magnitude(larger, smaller)
    octave = square.bit_length() - 1 - SQUARE_FRACTION_BITS
    if square >= 3 << (octave + SQUARE_FRACTION_BITS - 1):  # (1 + x) >= 1.5: halve it
        octave += 1
    offset_bits = octave + SQUARE_FRACTION_BITS
    offset = square - (1 << offset_bits)
    position = (offset + (1 << (offset_bits - 1))) >> (offset_bits - LOG_POSITION_BITS)
    ratio = wide_from_fixed(LOG_TABLE.evaluate(position, LOG_POSITION_BITS), TABLE_VALUE_BITS + 1)
    half_log = wide_multiply(wide_from_fixed(offset, offset_bits), ratio)  # x G(x) / 2
    exponent_term = 2 * larger.unbiased + octave
    if exponent_term == 0:
        return half_log  # keeps its relative accuracy however close |b| is to 1
    return wide_from_fixed(exponent_term * HALF_LN2 + fixed_from_wide(half_log, LOG_FRACTION_BITS),
                           LOG_FRACTION_BITS)


def ratio_of_parts(smaller, larger):
    """r = |smaller| / |larger| as a wide float, for finite larger."""
    if smaller.is_zero:
        return WIDE_ZERO
    reciprocal = RECIPROCAL_TABLE.evaluate(larger.mantissa, MANTISSA_BITS)
    return wide_from_fixed(smaller.significand * reciprocal,
                           MANTISSA_BITS + TABLE_VALUE_BITS - (smaller.unbiased - larger.unbiased))


def scaled_by_table(value, table):
    """value * table(value) for a wide value in [0, 1]."""
    if value.is_zero:
        return WIDE_ZERO
    position = min(fixed_from_wide(value, RATIO_FRACTION_BITS), 1 << RATIO_FRACTION_BITS)
    return wide_multiply(value, wide_from_fixed(table.evaluate(position, RATIO_FRACTION_BITS), TABLE_VALUE_BITS))


def logarithm(real_word, imaginary_word):
    real, imaginary = split(real_word), split(imaginary_word)
    if real.is_nan or imaginary.is_nan:
        return WIDE_NAN, WIDE_NAN
    if real.is_zero and imaginary.is_zero:
        return wide_infinity(1), WIDE_ZERO
    imaginary_is_larger = imaginary.magnitude_key > real.magnitude_key
    larger, smaller = (imaginary, real) if imaginary_is_larger else (real, imaginary)

    if larger.is_infinite:
        ratio = WIDE_ONE if smaller.is_infinite else WIDE_ZERO
        magnitude = wide_infinity(0)
    else:
        ratio = ratio_of_parts(smaller, larger)
        magnitude = log_magnitude(larger, smaller)
    return magnitude, argument(real, imaginary, imaginary_is_larger, ratio)


def argument(real, imaginary, imaginary_is_larger, ratio):
    """arg b in (-pi, pi]; the negative real axis gives +pi."""
    negative_angle = imaginary.sign and not imaginary.is_zero
    base = scaled_by_table(ratio, ATAN_TABLE)  # atan r, the angle from the nearer axis
    if not imaginary_is_larger and not real.sign:
        return base.negated() if negative_angle and not base.is_zero else base
    angle = fixed_from_wide(base, LOG_FRACTION_BITS)
    if imaginary_is_larger:
        angle = HALF_PI - angle
    if real.sign:
        angle = PI - angle
    return wide_from_fixed(-angle if negative_angle else angle, LOG_FRACTION_BITS)


# ------------------------------------------------------------------ eml

def eml(a, b):
    """a and b are (real word, imaginary word) pairs; returns the same."""
    exp_real, exp_imaginary = exponential(*a)
    log_real, log_imaginary = logarithm(*b)
    return round_sum(exp_real, log_real.negated()), round_sum(exp_imaginary, log_imaginary.negated())


# ------------------------------------------------------------------ conversions

def to_word(value):
    """A Python float rounded to a part (nearest even, subnormals flushed)."""
    if math.isnan(value):
        return CANONICAL_NAN
    if math.isinf(value):
        return POSITIVE_INFINITY if value > 0 else NEGATIVE_INFINITY
    sign = int(math.copysign(1, value) < 0)
    if value == 0:
        return sign << SIGN_SHIFT
    fraction, exponent = math.frexp(abs(value))
    scaled = fraction * (1 << SIGNIFICAND_BITS)
    significand = round(scaled)  # Python rounds halves to even
    exponent -= 1
    if significand >> SIGNIFICAND_BITS:
        significand >>= 1
        exponent += 1
    return pack(sign, exponent, significand)


def to_float(word):
    part = split(word)
    sign = -1.0 if part.sign else 1.0
    if part.is_special:
        return math.nan if part.mantissa else sign * math.inf
    if part.is_zero:
        return sign * 0.0
    return sign * math.ldexp(part.significand, part.unbiased - MANTISSA_BITS)


def complex_to_words(value):
    return to_word(value.real), to_word(value.imag)


def words_to_complex(words):
    return complex(to_float(words[0]), to_float(words[1]))
