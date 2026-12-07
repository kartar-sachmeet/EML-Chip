"""Parse Yosys `synth_xilinx -family xc7` stats for imported `rtl/bilinear/` tiles vs naive references."""
from __future__ import annotations

from pathlib import Path
import re
import sys

PAIRS = [
    ("winograd_f23_4mult", "winograd_f23_ref"),
    ("quat_8mult",         "quat_ref"),
    ("cmat2_21mult",       "cmat2_ref"),
    ("cl30_21mult",        "cl30_ref"),
]


def parse_stat(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    cells: dict[str, int] = {}
    total = 0
    for line in text.splitlines():
        # Yosys <=0.4x: "Number of cells: 1440" | Yosys 0.6x+: "     1440 cells"
        m_total = re.search(r"Number of cells:\s+(\d+)", line) or re.match(r"^\s+(\d+)\s+cells\s*$", line)
        if m_total:
            total = int(m_total.group(1))
            continue
        # Yosys 0.6x+: "       18   DSP48E1"
        m_new = re.match(r"^\s+(\d+)\s+([A-Z][A-Za-z0-9_]*)\s*$", line)
        if m_new:
            cells[m_new.group(2)] = int(m_new.group(1))
            continue
        # Yosys <=0.4x: "     DSP48E1                       18"
        m_old = re.match(r"^\s+([A-Z][A-Za-z0-9_]*)\s+(\d+)\s*$", line)
        if m_old:
            cells[m_old.group(1)] = int(m_old.group(2))
    luts = sum(v for k, v in cells.items() if k.startswith("LUT"))
    return {
        "DSP48E1": cells.get("DSP48E1", 0),
        "LUTs": luts,
        "CARRY4": cells.get("CARRY4", 0),
        "total": total,
    }


def main(stat_dir: Path) -> int:
    print("=== Yosys Xilinx 7-Series Post-Synthesis Gate (`rtl/bilinear/`) ===")
    print(f"{'kernel':20s} | {'DSP48E1 (ref->fast)':>20s} | {'LUTs (ref->fast)':>18s} | {'Cells (ref->fast)':>19s} | verdict")
    for fast_name, ref_name in PAIRS:
        f_path = stat_dir / f"stat_{fast_name}.txt"
        r_path = stat_dir / f"stat_{ref_name}.txt"
        if not (f_path.exists() and r_path.exists()):
            print(f"{fast_name:20s} | (missing stat files)")
            continue
        f = parse_stat(f_path)
        r = parse_stat(r_path)
        dsp_delta = f["DSP48E1"] - r["DSP48E1"]
        pct = (100.0 * dsp_delta / r["DSP48E1"]) if r["DSP48E1"] else 0.0
        verdict = f"DSP WIN ({pct:+.1f}%)" if dsp_delta < 0 else (
            "DSP TIE (check LUTs)" if dsp_delta == 0 else f"DSP REGRESSION ({pct:+.1f}%)"
        )
        print(
            f"{fast_name:20s} | {r['DSP48E1']:7d} -> {f['DSP48E1']:<9d} | "
            f"{r['LUTs']:6d} -> {f['LUTs']:<8d} | {r['total']:7d} -> {f['total']:<8d} | {verdict}"
        )
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/bilinear")
    raise SystemExit(main(target))
