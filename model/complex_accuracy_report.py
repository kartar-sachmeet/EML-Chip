"""Error of the complex eml model against double precision, in units in the last place of its
24-bit significand.

Errors are judged against the larger of the terms being subtracted in each part, because when
exp(a) and Log(b) nearly cancel no 24-bit unit can do better than that term's rounding.

Besides random operands it samples the cases a table design gets wrong first: |b| close to 1
(ln|b| near zero), b near the real axis (arg near zero or pi), tiny and large angles, and
exp near overflow. It also prints each table's worst interpolation error.

    python model/complex_accuracy_report.py
"""

import cmath
import math
import random

import complex_eml_model as model

SAMPLES_PER_FAMILY = 20_000
SEED = 11
TABLE_CHECK_POINTS = 20_000
MAX_EXP_ARGUMENT = 709.0  # e^709 is close to the largest finite part


def reference(a, b):
    log_b = complex(math.log(-b.real), math.pi) if b.real < 0 and b.imag == 0 else cmath.log(b)
    return cmath.exp(a), log_b


def ulp(value):
    """Unit in the last place at |value| (normal range)."""
    if value == 0:
        return math.ldexp(1, -model.EXPONENT_BIAS + 1 - model.MANTISSA_BITS)
    return math.ldexp(1, math.frexp(abs(value))[1] - 1 - model.MANTISSA_BITS)


def representable(value):
    return model.words_to_complex(model.complex_to_words(value))


def general(generator):
    magnitude = generator.choice([1e-3, 0.1, 1, 3, 10, 50])
    real, imaginary = generator.uniform(-magnitude, magnitude), generator.uniform(-magnitude, magnitude)
    kind = generator.random()
    if kind < 0.2:
        imaginary = 0.0
    elif kind < 0.3:
        real = 0.0
    return complex(real, imaginary)


def near_one(generator):
    """|b| within 2^-10 of 1, on and off the real axis."""
    radius = 1 + generator.choice([-1, 1]) * math.ldexp(generator.random(), -generator.randint(10, 23))
    angle = generator.choice([0.0, generator.uniform(-math.pi, math.pi)])
    return cmath.rect(radius, angle)


def near_axis(generator):
    """b just off the positive or negative real axis."""
    real = generator.choice([-1, 1]) * generator.uniform(0.1, 10)
    return complex(real, generator.choice([-1, 1]) * math.ldexp(abs(real), -generator.randint(4, 30)))


def small_angle(generator):
    return complex(generator.uniform(-2, 2), generator.choice([-1, 1]) * math.ldexp(1, -generator.randint(3, 30)))


def large_angle(generator):
    return complex(generator.uniform(-2, 2), generator.uniform(-1000, 1000))


def large_exponent(generator):
    return complex(generator.choice([-1, 1]) * generator.uniform(MAX_EXP_ARGUMENT / 2, MAX_EXP_ARGUMENT), generator.uniform(-4, 4))


# (name, exponent argument a, logarithm argument b)
FAMILIES = [
    ("random", general, general),
    ("|b| near 1", general, near_one),
    ("b near real axis", general, near_axis),
    ("small Im a", small_angle, general),
    ("large Im a", large_angle, general),
    ("large Re a", large_exponent, general),
]


SMALLEST_NORMAL = math.ldexp(1, 1 - model.EXPONENT_BIAS)


def flushed(value):
    """The chip flushes subnormals to zero, so the reference does too."""
    return 0.0 if abs(value) < SMALLEST_NORMAL else value


def part_errors(a, b):
    exp_a, log_b = reference(a, b)
    exact = exp_a - log_b
    chip = model.words_to_complex(model.eml(model.complex_to_words(a), model.complex_to_words(b)))
    for chip_part, exact_part, terms in [(chip.real, exact.real, (exp_a.real, log_b.real)),
                                         (chip.imag, exact.imag, (exp_a.imag, log_b.imag))]:
        terms = [flushed(term) for term in terms]
        exact_part = flushed(exact_part)
        yield abs(chip_part - exact_part) / ulp(max(abs(terms[0]), abs(terms[1]), abs(exact_part)))


def family_report(name, make_a, make_b, generator):
    errors = []
    for _ in range(SAMPLES_PER_FAMILY):
        a, b = representable(make_a(generator)), representable(make_b(generator))
        if b == 0:
            continue
        errors.extend(part_errors(a, b))
    within_half = sum(error <= 0.5 for error in errors) / len(errors)
    within_one = sum(error <= 1 for error in errors) / len(errors)
    print(f"{name:18s} {within_half:8.3%} {within_one:9.3%} {max(errors):9.2f}")


def table_report():
    """Worst interpolation error of each table in units of 2^-TABLE_VALUE_BITS."""
    generator = random.Random(SEED)
    functions = {
        "exp2": (lambda f: 2**f, 0.0),
        "sine": (lambda p: math.sin(math.pi / 2 * p) / p if p else math.pi / 2, 0.0),
        "log": (lambda x: math.log1p(x) / x if x else 1.0, -0.5),
        "reciprocal": (lambda m: 1 / m, 1.0),
        "atan": (lambda r: math.atan(r) / r if r else 1.0, 0.0),
    }
    position_bits = 40
    print(f"\n{'table':12s}{'segments':>9}{'worst error (2^-34 units)':>27}")
    for name, table in model.TABLES.items():
        function, start = functions[name]
        worst = 0.0
        for _ in range(TABLE_CHECK_POINTS):
            position = generator.randrange(1 << position_bits)
            approximate = table.evaluate(position, position_bits) / 2**model.TABLE_VALUE_BITS
            worst = max(worst, abs(approximate - function(start + position / 2**position_bits)))
        print(f"{name:12s}{len(table.segments):9d}{worst * 2**model.TABLE_VALUE_BITS:27.2f}")


def main():
    generator = random.Random(SEED)
    print(f"{'operands':18s} {'<=0.5ulp':>8} {'<=1ulp':>9} {'worst':>9}   (ulp of the larger term, both parts)")
    for name, make_a, make_b in FAMILIES:
        family_report(name, make_a, make_b, generator)
    table_report()


if __name__ == "__main__":
    main()
