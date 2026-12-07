"""Compile a 4-lane, 64-thread EML-SIMT transformer nonlinear block into hex for Verilator RTL sim.

Generates `build/lane/mp_program.txt` containing:
  - Encoded 81-bit instruction bundles (4 lanes x 20-bit op + 1 halt bit)
  - Per-thread preloaded input & constant register words
  - Expected bit-exact complex e11m23 output words from `eml_compiler.run()`
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import complex_eml_model as model
import eml_compiler as compiler

LANES = 4
WARP_THREADS = 64
LANE_LATENCY = 49
OP_BITS = 20


def encode_op(valid: int, dst: int, a_uni: int, a_idx: int, b_uni: int, b_idx: int) -> int:
    return ((valid & 1) << 19) | ((dst & 0x1F) << 14) | ((a_uni & 1) << 13) | ((a_idx & 0x1F) << 8) | ((b_uni & 1) << 7) | ((b_idx & 0x1F) << 2)


def encode_bundle(ops: list[int], halt: int = 0) -> int:
    word = (halt & 1) << (LANES * OP_BITS)
    for i, op in enumerate(ops):
        word |= (op & ((1 << OP_BITS) - 1)) << (i * OP_BITS)
    return word


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Build a full mini transformer nonlinear block: RMSNorm(4) -> Softmax(4) -> FastGELU(4)
    ec = compiler.ExprCompiler(assume_bounded_real=True)
    xs = [ec.var(i + 1) for i in range(4)]
    normed = ec.rmsnorm(xs)
    probs = ec.softmax(normed)
    activated = [ec.fast_gelu(p) for p in probs]

    prog = ec.compile(activated, lanes=LANES, latency=LANE_LATENCY, batch=WARP_THREADS)
    assert prog.slot_count <= 32, f"program needs {prog.slot_count} slots > 32"
    assert len(prog.bundles) < 255, f"program needs {len(prog.bundles)} bundles >= 255"

    rng = random.Random(2026)
    batch_inputs = [{i + 1: rng.uniform(-1.5, 1.5) for i in range(4)} for _ in range(WARP_THREADS)]
    expected_outputs = compiler.run(prog, batch_inputs)

    lines = [f"META {WARP_THREADS} {len(prog.bundles) + 1} {len(prog.output_slots)}"]
    for pc, bundle in enumerate(prog.bundles):
        ops = []
        for ins in bundle:
            ops.append(encode_op(1, ins.destination, 0, ins.first_operand, 0, ins.second_operand))
        while len(ops) < LANES:
            ops.append(0)
        bword = encode_bundle(ops, halt=0)
        # Split 81-bit bundle into 3 x 32-bit hex words (w0=bits[31:0], w1=bits[63:32], w2=bits[80:64])
        lines.append(f"IMEM {pc} {bword & 0xFFFFFFFF:x} {(bword >> 32) & 0xFFFFFFFF:x} {(bword >> 64) & 0x1FFFF:x}")
    # Final HALT bundle
    halt_word = encode_bundle([0] * LANES, halt=1)
    lines.append(f"IMEM {len(prog.bundles)} {halt_word & 0xFFFFFFFF:x} {(halt_word >> 32) & 0xFFFFFFFF:x} {(halt_word >> 64) & 0x1FFFF:x}")

    # Preload thread inputs and constants
    for t, inp in enumerate(batch_inputs):
        for sym, slot in sorted(prog.input_slots.items()):
            re_w, im_w = model.complex_to_words(inp[sym])
            lines.append(f"RF {t} {slot} {re_w:x} {im_w:x}")
        for slot, (re_w, im_w) in sorted(prog.constant_slots.items()):
            lines.append(f"RF {t} {slot} {re_w:x} {im_w:x}")

    # Expected outputs
    for t, out_list in enumerate(expected_outputs):
        for out_i, (slot, (re_w, im_w)) in enumerate(zip(prog.output_slots, out_list)):
            lines.append(f"EXPECT {t} {slot} {re_w:x} {im_w:x}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output}: {len(prog.bundles)} bundles, {prog.gate_count} gates/thread, "
          f"{prog.slot_count} slots, {WARP_THREADS} threads")


if __name__ == "__main__":
    main()
