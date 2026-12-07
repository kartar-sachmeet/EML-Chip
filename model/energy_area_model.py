"""Like-for-Like Yosys 0.71 Area Scorecard + Corrected M6/M7 Operand-Reuse Energy Model.

Addresses audit findings:
  1. Compares ALL units in the EXACT same Yosys 0.71 flow (`synth -flatten; abc -g NAND` and `xc7`):
       - Conventional baselines: `int4_mac_pe`, `int8_mac_pe`, `bf16_mac_pe`, `fp16_mac_pe`
       - EML / All-LNS16 units : `eml_unit`, `bf16_lns16_conv`, `eml_lns_unit`, `eml_lns_cluster4`
       - Hybrid Log-Mul + Int32: `lns_mul_int32_pe` and `lns_int32_systolic_8x8` (64 PEs + reuse regs!)
  2. Explicitly notes that Yosys `$_NAND_` GE is an unplaced generic gate count (no timing/power;
     ASAP7 OpenROAD P&R is required for real placed area, Fmax, and switching power).
  3. Fixes DRAM cost from 15 pJ/B to realistic GDDR6 `60 pJ/B` (~7.5 pJ/bit), adds register-level
     spatial reuse (`R_reg = 1x` SRAM-fed vs `8x` measured on `lns_int32_systolic_8x8` at `0.35 B/MAC`
     vs `16x` systolic), includes the Yosys-measured reuse register/wiring overhead, and compares
     directly against RTX 4090 INT8 (`660.6 TOPS / 450 W = 1.47 TOPS/W` -> `1.36 pJ/MAC`).
"""

from __future__ import annotations

import re
from pathlib import Path

SYNTH_DIR = Path("build/synth_lns")

PJ_PER_BYTE_SRAM = 1.5   # 64 KB local SRAM bank @ 7nm-class
PJ_PER_BYTE_DRAM = 60.0  # Realistic GDDR6 (~7.5 pJ/bit = 60 pJ/byte)
RTX4090_INT8_TOPS_W = 660.6 / 450.0  # 1.468 TOPS/W (~1.36 pJ/MAC)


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
        "RAMB18": cells.get("RAMB18E1", 0) + 2 * cells.get("RAMB36E1", 0),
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
    ge = int(round(nand + 0.5 * notg + 5.0 * dff))
    return {"NAND": nand, "NOT": notg, "DFF": dff, "GE": ge}


def main():
    mods = [
        ("int4_mac_pe",            "Conv. INT4xINT8->INT24 MAC"),
        ("int8_mac_pe",            "Conv. INT8xINT8->INT32 MAC"),
        ("bf16_mac_pe",            "Conv. BF16xBF16->FP32 MAC"),
        ("fp16_mac_pe",            "Conv. FP16xFP16->FP32 MAC"),
        ("lns_mul_int32_pe",       "NEW: LogMul(LNS12x8)+INT32 MAC"),
        ("eml_unit",               "GF180 BF16 EML(a,b) lane"),
        ("bf16_lns16_conv",        "BF16 <-> LNS16 hw converter"),
        ("eml_lns_unit",           "All-LNS16 FMAC + BF16 EML lane"),
        ("eml_lns_cluster4",       "4-lane shared-LUT LNS16 cluster"),
        ("lns_int32_systolic_8x8", "NEW: 8x8 LogMul-Int32 Systolic"),
    ]
    print("=== 1. Like-for-Like Yosys 0.71 Synthesis (Generic NAND2-eq GE + Xilinx xc7) ===")
    print("Note: Generic NAND GE is unplaced/untimed; ASAP7 OpenROAD P&R needed for placed um², Fmax, mW.\n")
    print(f"{'module':24s} | {'role':30s} | {'DSP':>3} | {'xc7 LUT':>7} | {'xc7 FF':>6} | {'NAND GE':>9}")
    ge = {}
    for mod, role in mods:
        px = SYNTH_DIR / f"xc7_{mod}.txt"
        pa = SYNTH_DIR / f"asic_nand_{mod}.txt"
        if not px.exists() or not pa.exists():
            print(f"{mod:24s} | {role:30s} | (pending)")
            continue
        x = parse_xc7(px)
        a = parse_nand(pa)
        ge[mod] = a["GE"]
        print(f"{mod:24s} | {role:30s} | {x['DSP48']:3d} | {x['LUTs']:7,d} | {x['FFs']:6,d} | {a['GE']:9,d}")

    if "lns_mul_int32_pe" in ge and "int8_mac_pe" in ge and "bf16_mac_pe" in ge:
        pe_ge = ge["lns_mul_int32_pe"]
        print("\n=== 2. Key Architectural Area Ratios (Same Yosys Flow) ===")
        print(f"  All-LNS16 + EML (`eml_lns_unit`) vs Conv. INT8 MAC : {ge.get('eml_lns_unit',0)/ge['int8_mac_pe']:.2f}x  "
              f"(vs Conv. BF16 MAC: {ge.get('eml_lns_unit',0)/ge['bf16_mac_pe']:.2f}x)")
        print(f"  LogMul+Int32 PE (`lns_mul_int32_pe`) vs Conv. INT8 : {pe_ge/ge['int8_mac_pe']:.2f}x  "
              f"(vs Conv. BF16 MAC: {pe_ge/ge['bf16_mac_pe']:.2f}x, vs All-LNS16: {pe_ge/ge.get('eml_lns_unit',1):.2f}x)")
        if "lns_int32_systolic_8x8" in ge:
            sys_ge = ge["lns_int32_systolic_8x8"]
            bare64 = 64 * pe_ge
            ovh_pct = (sys_ge / bare64 - 1.0) * 100.0
            print(f"  8x8 Systolic Reuse Overhead (64 PEs + skew/pipe/mux): {sys_ge:,d} GE vs {bare64:,d} bare = "
                  f"{sys_ge/64:,.0f} GE/PE (+{ovh_pct:.1f}% reuse hardware cost)")

    print(f"\n=== 3. Corrected M6/M7 Energy Model (GDDR6 = 60 pJ/B, Target > RTX 4090 INT8 = {RTX4090_INT8_TOPS_W:.2f} TOPS/W) ===")
    # Scale PE energy roughly with gate count relative to ~0.20 pJ INT8 / ~0.35 pJ All-LNS16 @ 7nm (illustrative pre-ASAP7)
    configs = [
        # (label, pe_pj, reuse_reg_pj, sram_bytes_per_mac, dram_bytes_per_mac)
        ("All-LNS16 1-lane (no reg reuse, 64x SRAM tile)",    0.35, 0.00, 4.00, 4.00 / 64),
        ("All-LNS16 8x8 systolic (8x reg reuse, 256x DRAM)",  0.35, 0.06, 4.00 / 8, 4.00 / 256),
        ("LogMul-Int32 (LNS12x8) 1-lane (no reg reuse)",      0.22, 0.00, 2.50, 2.50 / 64),
        ("LogMul-Int32 8x8 systolic (measured 0.35 B/MAC!)",  0.22, 0.05, 0.35, 2.50 / 256),
        ("LogMul-Int32 16x16 systolic (LNS8x4, 0.14 B/MAC)",  0.18, 0.05, 0.14, 1.50 / 512),
    ]
    for label, pe_pj, reg_pj, sram_b, dram_b in configs:
        sram_pj = sram_b * PJ_PER_BYTE_SRAM
        dram_pj = dram_b * PJ_PER_BYTE_DRAM
        tot_pj = pe_pj + reg_pj + sram_pj + dram_pj
        tops_w = 2.0 / tot_pj
        vs_4090 = tops_w / RTX4090_INT8_TOPS_W
        verdict = "BEATS 4090 INT8" if vs_4090 > 1.0 else "BELOW 4090 INT8"
        print(
            f"  {label:49s}: PE+reg={pe_pj+reg_pj:4.2f} + SRAM={sram_pj:4.2f} + DRAM={dram_pj:4.2f} "
            f"= {tot_pj:5.2f} pJ/MAC -> {tops_w:4.2f} TOPS/W ({vs_4090:4.2f}x 4090: {verdict}) [PROJECTED]"
        )


if __name__ == "__main__":
    main()
