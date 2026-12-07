"""Test vectors for the complex eml lane RTL, with the model's intermediates.

Each line holds, in hex: a.re a.im b.re b.im, then the model's exp(a) real and imaginary
and Log(b) magnitude and angle as wide-float buses, then the result words. Operands are the
accuracy report's families, every pairing of special and boundary values, uniformly random
words, and random words with exponents near the bias.

    python model/write_lane_vectors.py --output build/lane/vectors.txt
"""

import argparse
import math
import random
from pathlib import Path

import complex_accuracy_report as report
import complex_eml_model as model
from generate_lane_rtl import WIDE_EXPONENT_BITS

SEED = 23
RANDOM_WORDS = 20_000
NEAR_BIAS_WORDS = 20_000
NEAR_BIAS_EXPONENT_SPREAD = 40
WORD_MASK = (1 << model.PART_BITS) - 1

BOUNDARY_VALUES = [0.0, -0.0, 1.0, -1.0, math.pi, -math.pi, math.pi / 2, -math.pi / 2, 2.0**-15, -2.0**-16,
                   2.0**15, -2.0**16, 709.0, -710.0, 1024.0, -1100.0, 1e-300, -1e300, 0.5, 3.0]
SPECIAL_WORDS = [model.POSITIVE_INFINITY, model.NEGATIVE_INFINITY, model.CANONICAL_NAN,
                 1,  # a subnormal, which flushes to zero
                 (1 << model.SIGN_SHIFT) | model.MANTISSA_MASK,
                 ((model.EXPONENT_ALL_ONES - 1) << model.MANTISSA_BITS) | model.MANTISSA_MASK,  # largest finite
                 1 << model.MANTISSA_BITS]  # smallest normal


def wide_bus(value):
    """The RTL bus {nan, infinite, sign, exponent, significand}; zeros carry exponent 0."""
    if value.is_nan:
        return 1 << (2 + WIDE_EXPONENT_BITS + model.WIDE_BITS)
    if value.is_infinite:
        return (1 << (1 + WIDE_EXPONENT_BITS + model.WIDE_BITS)) | (value.sign << (WIDE_EXPONENT_BITS + model.WIDE_BITS))
    exponent = 0 if value.significand == 0 else value.exponent & ((1 << WIDE_EXPONENT_BITS) - 1)
    return (value.sign << (WIDE_EXPONENT_BITS + model.WIDE_BITS)) | (exponent << model.WIDE_BITS) | value.significand


def operand_words(generator, count_per_family):
    for _, make_a, make_b in report.FAMILIES:
        for _ in range(count_per_family):
            yield model.complex_to_words(make_a(generator)) + model.complex_to_words(make_b(generator))
    parts = [model.to_word(value) for value in BOUNDARY_VALUES] + SPECIAL_WORDS
    for first in parts:
        for second in parts:
            yield first, second, generator.choice(parts), generator.choice(parts)
            yield generator.choice(parts), generator.choice(parts), first, second
    for _ in range(RANDOM_WORDS):
        yield tuple(generator.getrandbits(model.PART_BITS) for _ in range(4))
    for _ in range(NEAR_BIAS_WORDS):
        yield tuple(near_bias_word(generator) for _ in range(4))


def near_bias_word(generator):
    exponent = model.EXPONENT_BIAS + generator.randint(-NEAR_BIAS_EXPONENT_SPREAD, NEAR_BIAS_EXPONENT_SPREAD)
    return (generator.getrandbits(1) << model.SIGN_SHIFT) | (exponent << model.MANTISSA_BITS) | generator.getrandbits(model.MANTISSA_BITS)


def vector_line(words):
    a, b = words[:2], words[2:]
    exp_real, exp_imaginary = model.exponential(*a)
    log_magnitude, log_angle = model.logarithm(*b)
    result = model.eml(a, b)
    fields = list(words) + [wide_bus(value) for value in (exp_real, exp_imaginary, log_magnitude, log_angle)]
    return " ".join(f"{field:x}" for field in fields + list(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count-per-family", type=int, default=5_000)
    arguments = parser.parse_args()
    generator = random.Random(SEED)
    lines = [vector_line(words) for words in operand_words(generator, arguments.count_per_family)]
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} vectors -> {arguments.output}")


if __name__ == "__main__":
    main()
