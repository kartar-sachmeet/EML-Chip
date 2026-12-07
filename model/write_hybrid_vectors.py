"""Generate bit-exact test vectors for `hybrid_ternary_eml_top` from real MNIST test images.

Each line encodes:
  <196 pixel bits> <expected_digit> <expected_winning_score> <10 hex bf16 exp((score[c]-max)/4) words>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eml_model as bf16_eml


def class_score_offset(output_weights: list[list[int]], output_biases: list[int]) -> int:
    negative_counts = [sum(1 for w in row if w == -1) for row in output_weights]
    return max(neg - bias for neg, bias in zip(negative_counts, output_biases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mnist-vectors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()

    model = json.loads(args.model.read_text())
    hw = model["hidden_weights"]
    ht = model["hidden_thresholds"]
    ow = model["output_weights"]
    ob = model["output_biases"]
    offset = class_score_offset(ow, ob)

    lines = []
    with args.mnist_vectors.open() as f:
        for idx, line in enumerate(f):
            if idx >= args.count:
                break
            bits_str, golden_digit_str = line.strip().split()
            pixels = [int(ch) for ch in bits_str]
            hidden_sums = [sum(w * p for w, p in zip(row, pixels)) for row in hw]
            fired = [1 if s >= t else 0 for s, t in zip(hidden_sums, ht)]
            scores = [sum(w * h for w, h in zip(row, fired)) + bias + offset for row, bias in zip(ow, ob)]
            # Match hardware argmax tie-breaking (strictly greater keeps lower index)
            win_digit = 0
            win_score = scores[0]
            for c in range(1, len(scores)):
                if scores[c] > win_score:
                    win_score = scores[c]
                    win_digit = c
            assert win_digit == int(golden_digit_str), f"image {idx}: digit mismatch {win_digit} vs {golden_digit_str}"

            exp_words = []
            for c in range(len(scores)):
                delta = win_score - scores[c]
                x_bf16 = bf16_eml.to_bfloat16(-delta * 0.25)
                exp_w = bf16_eml.eml(x_bf16, bf16_eml.ONE)
                exp_words.append(f"{exp_w:04x}")
            lines.append(f"{bits_str} {win_digit} {win_score} " + " ".join(exp_words))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} hybrid MNIST+EML vectors to {args.output}")


if __name__ == "__main__":
    main()
