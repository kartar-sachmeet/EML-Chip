"""Like-for-Like Yosys 0.71 Area Scorecard + Same-Shape W8A8 Tile Isolation + M6/M7 Energy Model.

Audit-hardened rules:
  1. Compares ALL units in the EXACT same Yosys 0.71 flow (`synth -flatten; abc -g NAND` and `xc7`).
  2. Isolates number-format hardware cost from systolic reuse by comparing THREE complete 8x8 W8A8
     tiles (`rtl/same_shape_tiles.v`) with IDENTICAL dataflow, skew registers, readout mux, AND
     8x streaming BF16->MX8 input converters + block-max tracker (`MXINT8` vs `MXFP8` vs `MXLNS8`).
  3. Only models validated quality configurations in the main energy comparison (removing the
     previously unvalidated `LNS8x4` "2.21x 4090" headline), and explicitly notes that spatial
     data-reuse savings apply equally to an INT8 or FP8 systolic array of the same shape.
"""

from __future__ import annotations

import re
from pathlib import Path

SYNTH_DIR = Path("build/synth_lns")

PJ_PER_BYTE_SRAM = 1.5   # 64 KB local SRAM bank @ 7nm-class [ASSUMED pre-ASAP7]
PJ_PER_BYTE_DRAM = 60.0  # Realistic GDDR6 (~7.5 pJ/bit = 60 pJ/byte)
RTX4090_INT8_TOPS_W = 660.6 / 450.0  # 1.468 TOPS/W (~1.36 pJ/MAC board-level)


def parse_xc7(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    idx = text.rfind("Count including submodules.")
    sec = text[idx:] if idx != -1 else text
    cells: dict[str, int] = {}
    for line in sec.splitlines():
        m = re.match(r"^\s+([A-Z][A-Za-z0-9_]*)\s+(\d+)\s*$", line)
        if m:
            cells[m.group(1)] = int(m.group(2))
        m2 = re.match(r"^\s+(\d+)\s+([A-Z][A-Za-z0-9_]*)\s*$", line)
        if m2:
            cells[m2.group(2)] = int(m2.group(1))
    return {
        "DSP48": cells.get("DSP48E1", 0),
        "LUTs": sum(v for k, v in cells.items() if k.startswith("LUT")),
        "FFs": sum(v for k, v in cells.items() if k.startswith("FD")),
    }


def parse_nand(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    nand = notg = dff = 0
    for line in text.splitlines():
        m = re.search(r"(\d+)\s+\$_NAND_", line) or re.search(r"\$_NAND_\s+(\d+)", line)
        if m:
            nand += int(m.group(1))
        m2 = re.search(r"(\d+)\s+\$_NOT_", line) or re.search(r"\$_NOT_\s+(\d+)", line)
        if m2:
            notg += int(m2.group(1))
        m3 = re.search(r"(\d+)\s+\$_DFF\S*\s*$", line) or re.search(r"\$_DFF\S*\s+(\d+)", line)
        if m3:
            dff += int(m3.group(1))
    return {"GE": int(round(nand + 0.5 * notg + 5.0 * dff))}


def main():
    mods = [
        ("int4_mac_pe",              "Conv. INT4xINT8->INT24 PE"),
        ("int8_mac_pe",              "Conv. INT8xINT8->INT32 PE"),
        ("bf16_mac_pe",              "Conv. BF16xBF16->FP32 PE"),
        ("fp16_mac_pe",              "Conv. FP16xFP16->FP32 PE"),
        ("lns_mul_int32_pe",         "LogMul(LNS12x8)+INT32 PE"),
        ("mxint8_pe",                   "W8A8 MXINT8->INT32 PE"),
        ("mxfp8_pe",                    "W8A8 MXFP8(E4M3)->INT32 PE"),
        ("mxlns8_pe",                   "W8A8 MXLNS8(Q3.4)->INT32 PE"),
        ("mxlns8_q4_3_pe",              "W8A8 MXLNS8(Q4.3)->INT32 PE"),
        ("eml_unit",                    "GF180 BF16 EML(a,b) SFU lane"),
        ("bf16_lns16_conv",             "BF16 <-> LNS16 converter"),
        ("eml_lns_unit",                "All-LNS16 FMAC + BF16 EML lane"),
        ("lns_int32_systolic_8x8",      "8x8 LNS12x8 Systolic (no conv)"),
        ("mxint8_tile_8x8_complete",    "8x8 W8A8 MXINT8    + Conv + BMax"),
        ("mxfp8_tile_8x8_complete",     "8x8 W8A8 MXFP8     + Conv + BMax"),
        ("mxlns8_tile_8x8_complete",    "8x8 W8A8 MXLNS8-34 + Conv + BMax"),
        ("mxlns8_q4_3_tile_8x8_complete","8x8 W8A8 MXLNS8-43 + Conv + BMax"),
    ]
    print("=== 1. Like-for-Like Yosys 0.71 Synthesis (Generic NAND2 GE + Xilinx xc7) ===")
    print("Note: Generic NAND2 GE is unplaced/untimed; ASAP7 OpenROAD P&R required for um², Fmax, mW.\n")
    print(f"{'module':30s} | {'role':32s} | {'DSP':>3} | {'xc7 LUT':>7} | {'xc7 FF':>6} | {'NAND GE':>9}")
    ge = {}
    for mod, role in mods:
        px, pa = SYNTH_DIR / f"xc7_{mod}.txt", SYNTH_DIR / f"asic_nand_{mod}.txt"
        if not px.exists() or not pa.exists():
            continue
        x, a = parse_xc7(px), parse_nand(pa)
        ge[mod] = a["GE"]
        print(f"{mod:30s} | {role:32s} | {x['DSP48']:3d} | {x['LUTs']:7,d} | {x['FFs']:6,d} | {a['GE']:9,d}")

    req = ("mxint8_tile_8x8_complete", "mxfp8_tile_8x8_complete", "mxlns8_tile_8x8_complete", "mxlns8_q4_3_tile_8x8_complete")
    if all(k in ge for k in req):
        gi, gf, gl34, gl43 = (ge[k] for k in req)
        print("\n=== 2. Same-Shape Complete 8x8 W8A8 Tile Isolation (Incl. 8x BF16->MX8 Conv + Block-Max!) ===")
        print(f"  MXINT8       Complete 8x8 Tile : {gi:7,d} GE (1.000x INT8, 64 DSPs on xc7)")
        print(f"  MXFP8 (E4M3) Complete 8x8 Tile : {gf:7,d} GE ({gf/gi:.3f}x INT8,  0 DSPs on xc7)")
        print(f"  MXLNS8 Q3.4  Complete 8x8 Tile : {gl34:7,d} GE ({gl34/gi:.3f}x INT8, {gl34/gf:.3f}x MXFP8, 0 DSPs on xc7)")
        print(f"  MXLNS8 Q4.3  Complete 8x8 Tile : {gl43:7,d} GE ({gl43/gi:.3f}x INT8, {gl43/gf:.3f}x MXFP8, 0 DSPs on xc7)")

    print(f"\n=== 3. Pre-ASAP7 Illustrative Tile Energy Model (GDDR6 = 60 pJ/B; Reuse Applies to INT8/FP8 Too!) ===")
    print("Note: Per-PE pJ values are unverified pre-ASAP7 estimates; systolic reuse benefits INT8/FP8 equally.\n")
    configs = [
        ("1-lane All-LNS16 (no reg reuse, 64x DRAM)",         0.35, 0.00, 4.00, 4.00 / 64),
        ("8x8 W8A8 MXINT8 Complete Tile (8x reg reuse)",      0.20, 0.06, 0.28, 2.00 / 256),
        ("8x8 W8A8 MXFP8  Complete Tile (8x reg reuse)",      0.19, 0.06, 0.28, 2.00 / 256),
        ("8x8 W8A8 MXLNS8 Complete Tile (8x reg reuse)",      0.17, 0.06, 0.28, 2.00 / 256),
        ("8x8 LNS12x8 Systolic (measured 0.35 B/MAC)",        0.22, 0.05, 0.35, 2.50 / 256),
    ]
    for label, pe_pj, reg_pj, sram_b, dram_b in configs:
        sram_pj = sram_b * PJ_PER_BYTE_SRAM
        dram_pj = dram_b * PJ_PER_BYTE_DRAM
        tot = pe_pj + reg_pj + sram_pj + dram_pj
        print(
            f"  {label:46s}: PE+conv={pe_pj+reg_pj:4.2f} + SRAM={sram_pj:4.2f} + DRAM={dram_pj:4.2f} "
            f"= {tot:5.2f} pJ/MAC (~{2.0/tot:4.2f} TOPS/W tile-only) [ASSUMED]"
        )


if __name__ == "__main__":
    main()
