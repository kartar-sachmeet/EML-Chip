"""Generate 20,000 real-valued (a, b >= 0) test vectors for `eml_real_lane.v`."""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import complex_eml_model as model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20000)
    args = parser.parse_args()

    rng = random.Random(777)
    pairs = [
        (0.0, 1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.5), (0.0, 2.0),
        (0.0, 0.0), (2.5, 1.5), (-3.0, 0.25), (10.0, 100.0), (-20.0, 1e-6),
        (1.0, 1.4999), (1.0, 1.5001), (1.0, 1.0001), (1.0, 0.9999),
    ]
    while len(pairs) < args.count:
        a = rng.uniform(-50.0, 50.0)
        b = math.exp(rng.uniform(-40.0, 40.0))
        pairs.append((a, b))

    lines = []
    for a, b in pairs:
        aw = model.to_word(a)
        bw = model.to_word(b)
        af = model.to_float(aw)
        bf = model.to_float(bw)
        exp_a = math.exp(af) if af < 709.0 else math.inf
        ln_b = math.log(bf) if bf > 0.0 else -math.inf
        rw = model.to_word(exp_a - ln_b)
        lines.append(f"{aw:x} {bw:x} {rw:x}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} real lane vectors to {args.output}")


if __name__ == "__main__":
    main()
