"""M2/M6 Measured Yosys Synthesis Scorecard + Lane / Cluster / System Energy & Area Model.

Parses live Yosys 0.71 synthesis reports (`build/synth_lns/`) for:
  1. `eml_unit`         (baseline multiplierless bf16 EML lane)
  2. `bf16_lns16_conv`  (multiplierless 5.125-kbit bf16 <-> LNS16 converter)
  3. `eml_lns_unit`     (private 11.03-kbit bipartite EML + LNS16 FMAC lane)
  4. `eml_lns_cluster4` (4 lanes sharing 1x 11.03-kbit LUT + 1x converter)

Separates Lane, Cluster, and Full-System (SRAM + DRAM operand movement) energy & area budgets
as requested by the GPT & Claude M2/M6 audits.
"""

from __future__ import annotations

import re
from pathlib import Path

SYNTH_DIR = Path("build/synth_lns")

# Reference physical anchor: `eml_unit` synthesized on GF180MCU (`build/area_eml_unit.txt`) = 7.75 kGE
# In 7nm-class (ASAP7 / N7) standard cells:
#   - ~0.25 um^2 / NAND2-eq placed logic (conservative, includes routing/util ~65%)
#   - ~0.12 pJ per active 16b datapath op (logic switching)
#   - ~1.5 pJ / byte local SRAM read (64 KB bank @ 7nm)
#   - ~15 pJ / byte GDDR6/7 DRAM access (off-chip)
N7_UM2_PER_NAND2 = 0.25
PJ_PER_BYTE_SRAM = 1.5
PJ_PER_BYTE_DRAM = 15.0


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
    luts = sum(v for k, v in cells.items() if k.startswith("LUT"))
    ffs = sum(v for k, v in cells.items() if k.startswith("FD"))
    bram = cells.get("RAMB18E1", 0) + 2 * cells.get("RAMB36E1", 0)
    mux = sum(v for k, v in cells.items() if k.startswith("MUXF"))
    return {"DSP48E1": cells.get("DSP48E1", 0), "LUTs": luts, "FFs": ffs, "MUXF": mux, "RAMB18": bram}


def parse_nand(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    nand = 0
    dff = 0
    notg = 0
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
    # Approximate NAND2 gate equivalents: NAND=1.0, NOT=0.5, DFF=5.0
    ge = int(round(nand + 0.5 * notg + 5.0 * dff))
    return {"NAND": nand, "NOT": notg, "DFF": dff, "GE": ge}


def main():
    mods = ["eml_unit", "bf16_lns16_conv", "eml_lns_unit", "eml_lns_cluster4"]
    print("=== 1. LIVE Yosys 0.71 Synthesis Scorecard (Measured on macOS) ===")
    print(f"{'module':20s} | {'DSP48':>5} | {'xc7 LUTs':>8} | {'xc7 FFs':>7} | {'RAMB18':>6} | {'ASIC GE':>9} | {'est N7 um2':>10}")
    ge_map = {}
    for mod in mods:
        p_xc7 = SYNTH_DIR / f"xc7_{mod}.txt"
        p_asic = SYNTH_DIR / f"asic_nand_{mod}.txt"
        if not p_xc7.exists() or not p_asic.exists():
            print(f"{mod:20s} | (synthesis pending)")
            continue
        x = parse_xc7(p_xc7)
        a = parse_nand(p_asic)
        ge_map[mod] = a["GE"]
        est_n7_um2 = a["GE"] * N7_UM2_PER_NAND2
        print(
            f"{mod:20s} | {x['DSP48E1']:5d} | {x['LUTs']:8,d} | {x['FFs']:7,d} | {x['RAMB18']:6d} | "
            f"{a['GE']:9,d} | {est_n7_um2:10,.0f}"
        )

    if "eml_lns_unit" in ge_map and "eml_lns_cluster4" in ge_map:
        priv4_ge = 4 * ge_map["eml_lns_unit"]
        sh4_ge = ge_map["eml_lns_cluster4"]
        print("\n=== 2. M2 Tradeoff: 4 Private Lanes vs 4-Lane Shared-LUT Cluster (Measured Yosys GE) ===")
        print(f"  4x private `eml_lns_unit`:   {priv4_ge:9,d} GE | 4.0 FMAC/cyc | {priv4_ge/4:,.0f} GE per FMAC/cyc")
        print(f"  1x shared `eml_lns_cluster4`:{sh4_ge:9,d} GE | 1.0 FMAC/cyc | {sh4_ge:,.0f} GE per FMAC/cyc (area saves {(1-sh4_ge/priv4_ge)*100:.1f}%, but 4x contention!)")

    print("\n=== 3. M6 Three-Level Energy Breakdown (Lane vs Cluster vs System Data Movement) ===")
    # 16b weight + 16b activation = 4 B/FMAC (LNS16) vs 1 B weight + 2 B act = 3 B/FMAC (LNS8) vs 0.5 B wt (LNS4)
    lane_pj = 0.35  # ~0.35 pJ/FMAC logic + local bipartite ROM @ 7nm (rough illustrative pre-ASAP7 estimate)
    for label, bytes_sram, dram_reuse in [
        ("LNS16 uncached (DRAM every op)",     4.0, 1),
        ("LNS16 SRAM-tiled (reuse=64x)",       4.0, 64),
        ("LNS8  weights SRAM-tiled (reuse=64x)", 3.0, 64),
        ("LNS4  weights SRAM-tiled (reuse=64x)", 2.5, 64),
    ]:
        sram_pj = bytes_sram * PJ_PER_BYTE_SRAM
        dram_pj = (bytes_sram / dram_reuse) * PJ_PER_BYTE_DRAM
        tot_pj = lane_pj + sram_pj + dram_pj
        tops_per_w = 2.0 / tot_pj  # 2 ops per MAC / pJ = TOPS/W
        print(
            f"  {label:38s}: lane={lane_pj:4.2f} pJ + SRAM={sram_pj:4.2f} pJ + DRAM={dram_pj:5.2f} pJ "
            f"= {tot_pj:5.2f} pJ/MAC -> {tops_per_w:5.2f} TOPS-eq/W [PROJECTED]"
        )


if __name__ == "__main__":
    main()
