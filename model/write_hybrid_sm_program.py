"""Generate an end-to-end Hybrid SM test: 64x32 Ternary+INT4 Linear Layer -> int24->e11m23 -> FastGELU.

Runs 4 tiles of 16 rows (2 tiles in Ternary mode, 2 tiles in INT4 mode) on `hybrid_mac_tile`,
transfers all 64 scaled dot products into `eml_multiprocessor`'s warp register file via
`int24_to_e11m23`, and runs `@emlc.kernel fast_gelu` across all 64 threads on 4 EML lanes.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import complex_eml_model as model
import eml_compiler as compiler
import emlc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    @emlc.kernel
    def fast_gelu_kernel(ctx, x):
        return ctx.fast_gelu(x)

    compiled = fast_gelu_kernel.compile(num_inputs=1, target=emlc.TARGET_ARTY_4L)
    prog = compiled.program
    in_slot = prog.input_slots[1]
    out_slot = prog.output_slots[0]
    exp_shift = -8  # scale = 2^-8 = 1/256
    scale = 2.0 ** exp_shift

    rng = random.Random(4090)
    cols = 32
    tile_rows = 16
    num_tiles = 4  # 64 total output neurons = 1 full warp!
    acts = [rng.randint(-32, 32) for _ in range(cols)]

    lines = [f"META {num_tiles} {tile_rows} {cols} {in_slot} {out_slot} {exp_shift}"]

    # Emit 81-bit EML bundles
    for pc, bword in enumerate(compiled.emit_bundles()):
        lines.append(f"IMEM {pc} {bword & 0xFFFFFFFF:x} {(bword >> 32) & 0xFFFFFFFF:x} {(bword >> 64) & 0x1FFFF:x}")

    # Preload constant slots for all 64 threads
    for t in range(num_tiles * tile_rows):
        for slot, (re_w, im_w) in sorted(prog.constant_slots.items()):
            lines.append(f"CONST {t} {slot} {re_w:x} {im_w:x}")

    # Build 4 tiles: tiles 0,1 = Ternary mode (mode_int4=0), tiles 2,3 = INT4 mode (mode_int4=1)
    linear_outputs = []
    for tile in range(num_tiles):
        mode_int4 = 1 if tile >= 2 else 0
        # Generate weights[row][col]
        if mode_int4:
            W = [[rng.randint(-8, 7) for _ in range(cols)] for _ in range(tile_rows)]
        else:
            W = [[rng.choice((-1, 0, 1)) for _ in range(cols)] for _ in range(tile_rows)]
        lines.append(f"TILE {tile} {mode_int4}")
        for c in range(cols):
            # Pack 16 x 4-bit signed weights into 64-bit hex word
            packed = 0
            for r in range(tile_rows):
                w = W[r][c]
                nibble = (w & 0xF) if mode_int4 else ({0: 0, 1: 1, -1: 3}[w])
                packed |= nibble << (r * 4)
            lines.append(f"MAC {acts[c]} {packed:016x}")
        for r in range(tile_rows):
            acc = sum(W[r][c] * acts[c] for c in range(cols))
            linear_outputs.append(acc * scale)

    # Run bit-exact EML FastGELU on the 64 linear outputs
    expected_raw = compiler.run(prog, [{1: val} for val in linear_outputs])
    max_float_err = 0.0
    for t, (lin_v, out_words) in enumerate(zip(linear_outputs, expected_raw)):
        re_w, im_w = out_words[0]
        lines.append(f"EXPECT {t} {out_slot} {re_w:x} {im_w:x}")
        got = model.words_to_complex(out_words[0])
        want = lin_v / (1.0 + math.exp(-1.702 * lin_v))
        max_float_err = max(max_float_err, abs(got - want) / max(1.0, abs(want)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output}: 64x32 Ternary+INT4 MACs (2048 MACs) -> FastGELU ({prog.gate_count} EML gates/thread, max_err={max_float_err:.2e})")


if __name__ == "__main__":
    main()
