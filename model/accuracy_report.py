"""Measure how far the chip's eml is from the correctly rounded bfloat16 answer, in units in the last place."""

import math
import random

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


def main():
    finite_words = [word for word in range(WORD_COUNT) if is_finite(word)]
    summarise("exp(x) = eml(x, 1)", ((word, model.ONE) for word in finite_words))
    positive_words = [word for word in finite_words if not word >> 15]
    summarise("-ln(y) = eml(-inf, y)", ((model.NEGATIVE_INFINITY, word) for word in positive_words))
    generator = random.Random(SEED)
    # Random pairs from the range where both terms matter: |x| < 8 and y in (2^-8, 2^8).
    def near_unity():
        return model.to_bfloat16(generator.uniform(-8, 8)), model.to_bfloat16(2 ** generator.uniform(-8, 8))
    summarise("eml(x, y), mixed terms", (near_unity() for _ in range(RANDOM_PAIRS)))


if __name__ == "__main__":
    main()
