"""Write operand lookup tables and reference vectors for graph.cc (little-endian host)."""
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import eml_model as model


def prepare(path):
    rng = random.Random(73)
    with path.open("wb") as stream:
        for component in (model.exponential, model.logarithm):
            for word in range(65536):
                op = component(word)
                stream.write(struct.pack("<hHBB", op.exponent, op.significand,
                                         op.sign, op.is_nan + 2 * op.is_infinite))
        for index in range(10000):
            words = [rng.randrange(65536) if index % 2 else rng.randrange(0x3f80, 0x4000)
                     for _ in range(4)]
            a, b, c, d = words
            p, q = model.eml(a, b), model.eml(c, d)
            stream.write(struct.pack("<7H", *words, p, q, model.eml(p, q)))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
