"""Write "x y expected" hex lines for the RTL testbench: specials, full exp and ln sweeps, random pairs."""

import argparse
import random
from pathlib import Path

import eml_model as model

WORD_COUNT = 1 << 16
DEFAULT_RANDOM_PAIRS = 200_000
SPECIAL_WORDS = [
    0x0000, 0x8000, model.ONE, 0xBF80, model.POSITIVE_INFINITY, model.NEGATIVE_INFINITY,
    model.CANONICAL_NAN, 0xFFC1, 0x0001, 0x8001, 0x7F7F, 0xFF7F, 0x0080, 0x8080,
]


def operand_pairs(random_pairs, seed):
    for x in SPECIAL_WORDS:
        for y in SPECIAL_WORDS:
            yield x, y
    for word in range(WORD_COUNT):
        yield word, model.ONE  # eml(x, 1) = exp(x)
        yield model.NEGATIVE_INFINITY, word  # eml(-inf, y) = -ln(y)
    generator = random.Random(seed)
    for _ in range(random_pairs):
        yield generator.randrange(WORD_COUNT), generator.randrange(WORD_COUNT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/eml_unit_vectors.txt"))
    parser.add_argument("--random-pairs", type=int, default=DEFAULT_RANDOM_PAIRS)
    parser.add_argument("--seed", type=int, default=2026)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w") as output:
        for x, y in operand_pairs(arguments.random_pairs, arguments.seed):
            output.write(f"{x:04x} {y:04x} {model.eml(x, y):04x}\n")


if __name__ == "__main__":
    main()
