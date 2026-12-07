"""Generate compressed 11.04 kbit bipartite LNS16 ROMs and bit-exact RTL test vectors."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eml_model
import lns_model


def _write_hex(path: Path, values, bits: int, depth: int, signed: bool = False):
    mask = (1 << bits) - 1
    width_hex = (bits + 3) // 4
    lines = []
    for i in range(depth):
        v = values[i] if i < len(values) else 0
        if signed and v < 0:
            v = v & mask
        lines.append(f"{v & mask:0{width_hex}x}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--count", type=int, default=20000)
    args = parser.parse_args()

    out_dir = args.build_dir / "lns"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write the 7 tiny bipartite ROMs (total active bits = 11.03 kbit, down 23.7x from 262 kbit!)
    _write_hex(out_dir / "add_t0.hex", lns_model.ADD_T0, bits=10, depth=256, signed=False)
    _write_hex(out_dir / "add_t1.hex", lns_model.ADD_T1, bits=5, depth=512, signed=True)
    _write_hex(out_dir / "sub_z0.hex", lns_model.SUB_Z0, bits=13, depth=256, signed=False)
    _write_hex(out_dir / "sub_z1_t0.hex", lns_model.SUB_Z1_T0, bits=11, depth=128, signed=False)
    _write_hex(out_dir / "sub_z1_t1.hex", lns_model.SUB_Z1_T1, bits=5, depth=128, signed=True)
    _write_hex(out_dir / "sub_z2_t0.hex", lns_model.SUB_Z2_T0, bits=9, depth=256, signed=False)
    _write_hex(out_dir / "sub_z2_t1.hex", lns_model.SUB_Z2_T1, bits=5, depth=512, signed=True)

    # Write bf16 <-> LNS16 converter ROMs (5.125 kbit total) + exhaustive 65,536 golden tables
    _write_hex(out_dir / "bf16_to_lns.hex", lns_model.BF16_TO_LNS_LUT, bits=9, depth=128, signed=False)
    _write_hex(out_dir / "lns_to_bf16.hex", lns_model.LNS_TO_BF16_LUT, bits=8, depth=512, signed=False)
    (out_dir / "b2l_all65536.hex").write_text(
        "\n".join(f"{lns_model.bf16_to_lns16_hw(w):04x}" for w in range(65536)) + "\n", encoding="utf-8"
    )
    (out_dir / "l2b_all65536.hex").write_text(
        "\n".join(f"{lns_model.lns16_to_bf16_hw(w):04x}" for w in range(65536)) + "\n", encoding="utf-8"
    )

    rng = random.Random(2026)
    vec_lines = []

    # 1. Exhaustive edge cases: zero, +/-1, cancellation (a + -a), near-cancellation (delta=1..10),
    #    zone boundaries (delta=255, 256, 1023, 1024, 5631, 5632, 5633), overflow, underflow!
    edge_vals = [
        0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.125, -0.125,
        16.0, -16.0, 1e-4, -1e-4, 2.0**30, -2.0**30, 2.0**-30, -2.0**-30,
    ]
    edge_lns = [lns_model.float_to_lns(v) for v in edge_vals]
    for a in edge_lns:
        for b in edge_lns:
            vec_lines.append(f"1 {a:04x} {b:04x} 4000 {lns_model.lns_mul(a, b):04x}")
            vec_lines.append(f"2 {a:04x} {b:04x} 4000 {lns_model.lns_add(a, b):04x}")
            vec_lines.append(f"3 {a:04x} {b:04x} 4000 {lns_model.lns_sub(a, b):04x}")
            vec_lines.append(f"4 {a:04x} {b:04x} {a:04x} {lns_model.lns_fmac(a, a, b):04x}")

    # 2. Exact zone-boundary delta sweep for ADD & SUB
    base_u = 2000
    a_pos = lns_model.pack_lns(0, base_u)
    for d in list(range(0, 270)) + list(range(1015, 1035)) + list(range(5625, 5640)):
        b_pos = lns_model.pack_lns(0, base_u - d)
        b_neg = lns_model.pack_lns(1, base_u - d)
        vec_lines.append(f"2 {a_pos:04x} {b_pos:04x} 4000 {lns_model.lns_add(a_pos, b_pos):04x}")
        vec_lines.append(f"2 {a_pos:04x} {b_neg:04x} 4000 {lns_model.lns_add(a_pos, b_neg):04x}")

    # 3. Random vectors across ALL 5 modes: 0=EML, 1=LNS_MUL, 2=LNS_ADD, 3=LNS_SUB, 4=LNS_FMAC
    for _ in range(args.count):
        mode = rng.randint(0, 4)
        if mode == 0:
            ax = eml_model.to_bfloat16(rng.uniform(-6.0, 6.0))
            by = eml_model.to_bfloat16(rng.uniform(0.05, 50.0))
            exp_out = eml_model.eml(ax, by)
            vec_lines.append(f"0 {ax:04x} {by:04x} 4000 {exp_out:04x}")
        else:
            wa = lns_model.float_to_lns(rng.gauss(0.0, 4.0))
            wb = lns_model.float_to_lns(rng.gauss(0.0, 4.0))
            wc = lns_model.float_to_lns(rng.gauss(0.0, 4.0))
            if mode == 1:
                exp_out = lns_model.lns_mul(wa, wb)
            elif mode == 2:
                exp_out = lns_model.lns_add(wa, wb)
            elif mode == 3:
                exp_out = lns_model.lns_sub(wa, wb)
            else:
                exp_out = lns_model.lns_fmac(wc, wa, wb)
            vec_lines.append(f"{mode} {wa:04x} {wb:04x} {wc:04x} {exp_out:04x}")

    (out_dir / "lns_unit_vectors.txt").write_text("\n".join(vec_lines) + "\n", encoding="utf-8")

    # 4. Generate 4-way interleaved + final-tree scheduled FMAC dot-product vectors (K=64 and K=256)
    dot_lines = []
    for K in (64, 256):
        xs = [lns_model.float_to_lns(rng.gauss(0.0, 1.0 / (K ** 0.5))) for _ in range(K)]
        ws = [lns_model.float_to_lns(rng.gauss(0.0, 1.0)) for _ in range(K)]
        accs = [lns_model.ZERO_WORD] * 4
        for idx in range(K):
            s = idx & 3
            accs[s] = lns_model.lns_fmac(accs[s], xs[idx], ws[idx])
        p01 = lns_model.lns_add(accs[0], accs[1])
        p23 = lns_model.lns_add(accs[2], accs[3])
        want = lns_model.lns_add(p01, p23)
        dot_lines.append(f"DOT {K} {want:04x}")
        for idx in range(K):
            dot_lines.append(f"{xs[idx]:04x} {ws[idx]:04x}")
    (out_dir / "dot_demo_vectors.txt").write_text("\n".join(dot_lines) + "\n", encoding="utf-8")

    print(
        f"Generated bias-optimized bipartite LNS16 ROMs ({lns_model.LUT_TOTAL_KBIT:.2f} kbit) + "
        f"converter ROMs ({lns_model.CONV_LUT_KBIT:.3f} kbit) + {len(vec_lines):,} unit vectors + "
        f"131,072 exhaustive conv vectors + K=64/256 dot-demo vectors in {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
