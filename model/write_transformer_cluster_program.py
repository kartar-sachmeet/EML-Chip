"""Generate an autonomous 4-layer Transformer Cluster verification program for
`rtl/lane/hybrid_transformer_cluster.v` (4 SMs x 64 MACs/cyc = 256 MACs/cyc,
double-buffered ping-pong SRAM, full AXI4 R/W DMA, mixed 2-complex + 2-real EML lanes).

Layers executed back-to-back from a single `cluster_start` pulse:
  - Cmd 0: 256x64 2-bit Packed Ternary (16,384 MACs in 8 beats/tile) -> Real-Lane `exp(x)` (Lane 2 `eml_real_lane`!) -> AXI4 DRAM[0..255]
  - Cmd 1: 256x32 4-bit Signed INT4    ( 8,192 MACs in 8 beats/tile) -> Complex-Lane `sigmoid(x)`  -> AXI4 DRAM[256..511]
  - Cmd 2: 256x32 4-bit Signed INT4    ( 8,192 MACs in 8 beats/tile) -> Complex-Lane `fast_gelu(x)` -> AXI4 DRAM[512..767]
  - Cmd 3: 256x64 2-bit Packed Ternary (16,384 MACs in 8 beats/tile) -> Complex-Lane `exp(i*x)` (RoPE) -> AXI4 DRAM[768..1023]
"""
from __future__ import annotations

import argparse
import cmath
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import complex_eml_model as model
import eml_compiler as compiler
import emlc

SM_COUNT = 4
TILE_ROWS = 16
TILE_COLS = 4
LANES = 4
COMPLEX_LANES = 2
WARP_THREADS = 64
LANE_LATENCY = 49


def pack_descriptor(
    src_addr: int,
    dst_addr: int,
    num_tiles: int,
    beats_per_tile: int,
    mode_int4: int,
    run_eml: int,
    exp_shift: int,
    in_slot: int,
    out_slot: int,
    eml_start_pc: int,
) -> int:
    return (
        (src_addr & 0xFFFFFFFF)
        | ((dst_addr & 0xFFFFFFFF) << 32)
        | ((num_tiles & 0xF) << 64)
        | ((beats_per_tile & 0x3F) << 68)
        | ((mode_int4 & 1) << 74)
        | ((run_eml & 1) << 75)
        | ((exp_shift & 0xFF) << 76)
        | ((in_slot & 0x1F) << 84)
        | ((out_slot & 0x1F) << 89)
        | ((eml_start_pc & 0xFF) << 94)
    )


def pack_int4_sm_weights(W_sm: list[list[int]], col_offset: int) -> int:
    """Pack TILE_ROWS x TILE_COLS signed 4-bit weights into 256-bit integer."""
    word = 0
    for r in range(TILE_ROWS):
        for c in range(TILE_COLS):
            nib = W_sm[r][col_offset + c] & 0xF
            word |= nib << ((r * TILE_COLS + c) * 4)
    return word


def pack_tern2_sm_weights(W_sm: list[list[int]], col_offset: int) -> int:
    """Pack TWO consecutive TILE_COLS slices (2 x 64 = 128 ternary weights) into one 256-bit beat."""
    enc = {0: 0, 1: 1, -1: 3}
    half_bits = TILE_ROWS * TILE_COLS * 2  # 128 bits per half
    word = 0
    for half in range(2):
        base_c = col_offset + half * TILE_COLS
        for r in range(TILE_ROWS):
            for c in range(TILE_COLS):
                code = enc[W_sm[r][base_c + c]]
                word |= code << (half * half_bits + (r * TILE_COLS + c) * 2)
    return word


def pack_act_quad(acts: list[int], offset: int) -> int:
    word = 0
    for c in range(TILE_COLS):
        word |= (acts[offset + c] & 0xFF) << (c * 8)
    return word


def emit_program_with_uniforms(
    prog: compiler.Program,
    uni_map: dict[tuple[int, int], int],
    *,
    force_real_lane: bool = False,
) -> list[int]:
    """Encode a compiled program's bundles, mapping constant slots into shared Uniforms."""
    slot_to_uni: dict[int, int] = {}
    for slot, words in sorted(prog.constant_slots.items()):
        if words not in uni_map:
            uni_map[words] = len(uni_map)
            assert len(uni_map) <= 16, "Exceeded 16 uniform constant slots"
        slot_to_uni[slot] = uni_map[words]

    live_const_slots = set(slot_to_uni.keys())
    bundle_words: list[int] = []
    for bundle in prog.bundles:
        ops = [0] * LANES
        for i, ins in enumerate(bundle):
            a_uni = 1 if ins.first_operand in live_const_slots else 0
            a_idx = slot_to_uni[ins.first_operand] if a_uni else ins.first_operand
            b_uni = 1 if ins.second_operand in live_const_slots else 0
            b_idx = slot_to_uni[ins.second_operand] if b_uni else ins.second_operand
            encoded = emlc.encode_op(1, ins.destination, a_uni, a_idx, b_uni, b_idx)
            lane_slot = (COMPLEX_LANES + i) if force_real_lane else i
            assert lane_slot < LANES
            ops[lane_slot] = encoded
        # Register allocator may recycle a dead constant slot as a destination; stop redirecting once written.
        for ins in bundle:
            live_const_slots.discard(ins.destination)
        bundle_words.append(emlc.encode_bundle(ops, lanes=LANES, halt=0))
    bundle_words.append(emlc.encode_bundle([0] * LANES, lanes=LANES, halt=1))
    return bundle_words


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ec = compiler.ExprCompiler(assume_bounded_real=True)
    x = ec.var(1)

    # Compile 4 distinct Transformer kernels into one shared 256-entry IMEM:
    #   0: exp(x)       -> explicitly mapped onto lean real-only `eml_real_lane` (Lane 2)!
    #   1: sigmoid(x)   -> complex lanes 0..1
    #   2: fast_gelu(x) -> complex lanes 0..1
    #   3: exp(i * x)   -> native complex RoPE phase rotation on complex lanes 0..1
    k_specs = [
        ("real_exp",   ec.exp(x),             True,  0, 8, -7, lambda v: math.exp(v)),
        ("sigmoid",    ec.sigmoid(x),         False, 1, 8, -8, lambda v: 1.0 / (1.0 + math.exp(-v))),
        ("fast_gelu",  ec.fast_gelu(x),       False, 1, 8, -8, lambda v: v / (1.0 + math.exp(-1.702 * v))),
        ("rope_phase", ec.exp(ec.mul(1j, x)), False, 0, 8, -7, lambda v: cmath.exp(1j * v)),
    ]

    uni_map: dict[tuple[int, int], int] = {}
    imem_words: list[int] = []
    compiled_progs: list[tuple[str, compiler.Program, int, int, int, int, object]] = []

    for name, expr, is_real, mode_int4, beats_tile, exp_shift, ref_fn in k_specs:
        lanes_for_sched = (LANES - COMPLEX_LANES) if is_real else COMPLEX_LANES
        prog = ec.compile([expr], lanes=lanes_for_sched, latency=LANE_LATENCY, batch=WARP_THREADS)
        start_pc = len(imem_words)
        imem_words.extend(emit_program_with_uniforms(prog, uni_map, force_real_lane=is_real))
        compiled_progs.append((name, prog, start_pc, mode_int4, beats_tile, exp_shift, ref_fn))

    assert len(imem_words) <= 256, f"IMEM overflow: {len(imem_words)}"

    rng = random.Random(40901)
    lines: list[str] = [f"META {len(compiled_progs)} {len(imem_words)} {len(uni_map)}"]

    for pc, bword in enumerate(imem_words):
        lines.append(
            f"IMEM {pc} {bword & 0xFFFFFFFF:x} {(bword >> 32) & 0xFFFFFFFF:x} {(bword >> 64) & 0x1FFFF:x}"
        )

    for (re_w, im_w), uidx in sorted(uni_map.items(), key=lambda kv: kv[1]):
        lines.append(f"UNI {uidx} {re_w:x} {im_w:x}")

    dram_rd_addr = 0
    dram_wr_addr = 0
    total_macs = 0
    worst_rel_err = 0.0

    for cmd_i, (name, prog, start_pc, mode_int4, beats_tile, exp_shift, ref_fn) in enumerate(compiled_progs):
        num_tiles = 4  # 4 x 16 = 64 threads/SM x 4 SMs = 256 outputs per layer
        cols = beats_tile * TILE_COLS * (1 if mode_int4 else 2)
        in_slot = prog.input_slots[1]
        out_slot = prog.output_slots[0]
        scale = 2.0 ** exp_shift

        desc = pack_descriptor(
            src_addr=dram_rd_addr,
            dst_addr=dram_wr_addr,
            num_tiles=num_tiles,
            beats_per_tile=beats_tile,
            mode_int4=mode_int4,
            run_eml=1,
            exp_shift=exp_shift,
            in_slot=in_slot,
            out_slot=out_slot,
            eml_start_pc=start_pc,
        )
        lines.append(
            f"CMD {cmd_i} {desc & 0xFFFFFFFF:x} {(desc >> 32) & 0xFFFFFFFF:x} "
            f"{(desc >> 64) & 0xFFFFFFFF:x} {(desc >> 96) & 0xFFFFFFFF:x}"
        )

        # Generate per-SM linear outputs (SM_COUNT x 64) and pack AXI read beats
        sm_lin: list[list[float]] = [[] for _ in range(SM_COUNT)]
        for tile in range(num_tiles):
            acts = [rng.randint(-16, 16) for _ in range(cols)]
            W_all = []
            for sm in range(SM_COUNT):
                if mode_int4:
                    W_sm = [[rng.randint(-8, 7) for _ in range(cols)] for _ in range(TILE_ROWS)]
                else:
                    W_sm = [[rng.choice((-1, 0, 1)) for _ in range(cols)] for _ in range(TILE_ROWS)]
                W_all.append(W_sm)
                for r in range(TILE_ROWS):
                    acc = sum(W_sm[r][c] * acts[c] for c in range(cols))
                    sm_lin[sm].append(acc * scale)

            for b in range(beats_tile):
                sm_words = []
                if mode_int4:
                    col_off = b * TILE_COLS
                    for sm in range(SM_COUNT):
                        sm_words.append(pack_int4_sm_weights(W_all[sm], col_off))
                    act_lo = pack_act_quad(acts, col_off)
                    act_hi = 0
                else:
                    col_off = b * TILE_COLS * 2
                    for sm in range(SM_COUNT):
                        sm_words.append(pack_tern2_sm_weights(W_all[sm], col_off))
                    act_lo = pack_act_quad(acts, col_off)
                    act_hi = pack_act_quad(acts, col_off + TILE_COLS)
                hex_sm = " ".join(f"{w:064x}" for w in sm_words)
                lines.append(f"BEAT {dram_rd_addr} {hex_sm} {act_lo:08x} {act_hi:08x}")
                dram_rd_addr += 1
            total_macs += SM_COUNT * TILE_ROWS * cols

        # Compute bit-exact golden EML outputs per SM -> expected DRAM writeback addresses
        for sm in range(SM_COUNT):
            out_raw = compiler.run(prog, [{1: val} for val in sm_lin[sm]])
            for t, (lin_v, words_list) in enumerate(zip(sm_lin[sm], out_raw)):
                re_w, im_w = words_list[0]
                addr = dram_wr_addr + sm * WARP_THREADS + t
                lines.append(f"EXPECT {addr} {re_w:x} {im_w:x}")
                got = model.words_to_complex(words_list[0])
                want = ref_fn(lin_v)
                worst_rel_err = max(worst_rel_err, abs(got - want) / max(1.0, abs(want)))

        dram_wr_addr += SM_COUNT * WARP_THREADS

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(
        f"Wrote {args.output}: 4 autonomous layers, {total_macs:,d} MACs (2b-Ternary + INT4), "
        f"{len(imem_words)} IMEM bundles, {len(uni_map)} uniforms, {dram_wr_addr} AXI writebacks "
        f"(max_rel_err={worst_rel_err:.2e})"
    )


if __name__ == "__main__":
    main()
