"""Parse live GF180MCU stdcell area reports, Yosys xc7 FPGA stats, and LibreLane PnR metrics."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

# Exact GF180MCU 7-track 5V NAND2_1 area from gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib = 10.976 um^2.
# Conservative GF180 5V 7T -> TSMC N5 FinFET logic density scaling factor (~160x).
GF180_NAND2_UM2 = 10.976
GF180_TO_N5_AREA_SCALE = 160.0


def parse_gf180_stat(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    cells = 0
    area_um2 = 0.0
    m_cells = (
        re.search(r"Number of cells:\s+(\d+)", text)
        or re.search(r"^\s+(\d+)\s+\S+\s+cells\s*$", text, re.M)
        or re.search(r"^\s+(\d+)\s+cells\s*$", text, re.M)
    )
    if m_cells:
        cells = int(m_cells.group(1))
    m_area = re.search(r"Chip area for (?:top )?module [^:]+:\s+([0-9.]+)", text)
    if m_area:
        area_um2 = float(m_area.group(1))
    return {
        "cells": cells,
        "area_um2": area_um2,
        "area_mm2": area_um2 / 1e6,
        "kge": (area_um2 / GF180_NAND2_UM2) / 1e3,
        "est_n5_mm2": (area_um2 / 1e6) / GF180_TO_N5_AREA_SCALE,
    }


def parse_xc7_stat(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    # If hierarchical stat has "Count including submodules", parse only that final section.
    idx = text.rfind("Count including submodules.")
    section = text[idx:] if idx != -1 else text
    cells: dict[str, int] = {}
    total = 0
    for line in section.splitlines():
        m_total = re.search(r"Number of cells:\s+(\d+)", line) or re.match(r"^\s+(\d+)\s+cells\s*$", line)
        if m_total:
            total = int(m_total.group(1))
            continue
        m_new = re.match(r"^\s+(\d+)\s+([A-Z][A-Za-z0-9_]*)\s*$", line)
        if m_new:
            cells[m_new.group(2)] = int(m_new.group(1))
            continue
        m_old = re.match(r"^\s+([A-Z][A-Za-z0-9_]*)\s+(\d+)\s*$", line)
        if m_old:
            cells[m_old.group(1)] = int(m_old.group(2))
    luts = sum(v for k, v in cells.items() if k.startswith("LUT"))
    ffs = sum(v for k, v in cells.items() if k.startswith("FD"))
    brams = cells.get("RAMB18E1", 0) + 2 * cells.get("RAMB36E1", 0)
    return {
        "DSP48E1": cells.get("DSP48E1", 0),
        "LUTs": luts,
        "FFs": ffs,
        "RAMB18E1": brams,
        "total": total,
    }


def main() -> int:
    synth_dir = Path("build/synth_numbers")
    lane_dir = Path("build/lane")

    print("=== 1. GF180MCU 5V 7T Standard-Cell ASIC Synthesis (Measured µm² / mm²) ===")
    print(f"{'module':24s} | {'cells':>8} | {'GF180 um2':>11} | {'GF180 mm2':>9} | {'kGE':>7} | {'est N5 mm2':>10}")
    for p in sorted(synth_dir.glob("gf180_*.txt")):
        name = p.stem.removeprefix("gf180_")
        r = parse_gf180_stat(p)
        print(
            f"{name:24s} | {int(r['cells']):8,d} | {r['area_um2']:11,.1f} | "
            f"{r['area_mm2']:9.4f} | {r['kge']:7.2f} | {r['est_n5_mm2']:10.5f}"
        )

    print("\n=== 2. Xilinx 7-Series (`xc7`) Post-Synthesis Resources ===")
    print(f"{'module':28s} | {'DSP48E1':>7} | {'LUTs':>8} | {'FFs':>8} | {'RAMB18':>6} | {'total':>8}")
    xc7_files = [
        ("eml_lane (1x complex)",        lane_dir / "synth_lane_stat.txt"),
        ("eml_real_lane (1x real)",      lane_dir / "synth_real_lane_stat.txt"),
        ("eml_mp (4x complex, R=0)",     lane_dir / "synth_mp_all_complex_stat.txt"),
        ("eml_mp (2c+2r mixed, R=2)",    lane_dir / "synth_mp_mixed_stat.txt"),
        ("hybrid_mac_array (16x4=64/c)", synth_dir / "xc7_hybrid_mac_array.txt"),
        ("int24_to_e11m23 bridge",       synth_dir / "xc7_int24_to_e11m23.txt"),
    ]
    for label, p in xc7_files:
        if not p.exists():
            print(f"{label:28s} | (pending)")
            continue
        r = parse_xc7_stat(p)
        print(
            f"{label:28s} | {r['DSP48E1']:7d} | {r['LUTs']:8,d} | "
            f"{r['FFs']:8,d} | {r['RAMB18E1']:6d} | {r['total']:8,d}"
        )

    pnr_metrics = Path("rtl/hybrid/runs/hybrid_pnr/final/metrics.json")
    if pnr_metrics.exists():
        m = json.loads(pnr_metrics.read_text(encoding="utf-8"))
        print("\n=== 3. GF180MCU LibreLane Post-PnR Signoff (`hybrid_ternary_eml_top`) ===")
        tt_ws = m.get("timing__setup__ws__corner:nom_tt_025C_5v00", 0.0)
        ss_ws = m.get("timing__setup__ws__corner:nom_ss_125C_4v50", 0.0)
        period = 66.67
        fmax_tt = 1000.0 / (period - tt_ws)
        fmax_ss = 1000.0 / (period - ss_ws)
        print(
            f"  Instances: {m.get('design__instance__count'):,d} | "
            f"Stdcell area: {m.get('design__instance__area', 0)/1e6:.3f} mm2 | "
            f"Power (tt): {m.get('power__total', 0)*1e3:.1f} mW"
        )
        print(
            f"  Fmax: {fmax_tt:.1f} MHz (tt 25C 5V) / {fmax_ss:.1f} MHz (ss 125C 4.5V) | "
            f"Setup/Hold vios: {m.get('timing__setup_vio__count__corner:nom_ss_125C_4v50')}/"
            f"{m.get('timing__hold_vio__count__corner:nom_ss_125C_4v50')} | "
            f"Magic DRC: {m.get('magic__drc_error__count')} | LVS errors: {m.get('design__lvs_error__count')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
